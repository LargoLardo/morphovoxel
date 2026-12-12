"""Three-dimensional neural cellular automaton."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import metal_fused as _metal_fused  # metal_fused: opt-in kernels, see that module
from .config import resolve_hidden_layers
from .perception_3d import _mps_stencil, compiled, mps_training, perceive_3d


def _relu_offset(value: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    return F.relu(value + offset)


def _relu_offset_scale(value: torch.Tensor, offset: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return F.relu((value + offset) * scale)


def _max_pool(values: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(values, 3, stride=1, padding=1)


def _shifted_max(values: torch.Tensor) -> torch.Tensor:
    """``_max_pool`` as the maximum of shifted copies along each axis in turn.

    A maximum rounds nothing, so the values are identical. Compiled for Metal this
    fuses into the living update; the generated max_pool3d kernel alone took longer
    than the rest of the step's elementwise work.
    """
    values = F.pad(values, (1, 1, 1, 1, 1, 1), value=float("-inf"))
    for axis in (-1, -2, -3):
        length = values.shape[axis] - 2
        values = torch.maximum(torch.maximum(values.narrow(axis, 0, length), values.narrow(axis, 1, length)),
                               values.narrow(axis, 2, length))
    return values


def _living_update(state: torch.Tensor, delta: torch.Tensor, fire: torch.Tensor, neighbourhood_max=_max_pool) -> torch.Tensor:
    before = neighbourhood_max(state[:, :1]) > 0.1
    updated = state + delta * fire * before
    alive = before & (neighbourhood_max(updated[:, :1]) > 0.1)
    return updated * alive


def _metal_living_update(state: torch.Tensor, delta: torch.Tensor, fire: torch.Tensor) -> torch.Tensor:
    """The living update as written for compilation: the same values as ``_living_update``."""
    return _living_update(state, delta, fire, _shifted_max)


def _steer(features: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """Rotate every channel's x/y gradient features into the tree's own frame.

    A style's phase turns the whole branch layout about the trunk (the target uses it
    as the family angle), so a rule that reads gradients in this frame grows every
    orientation the same way; for quarter turns this is exact on the grid. ``style`` is
    the genome's (sin, cos) pair; a zero pair leaves the features unrotated.
    """
    sine, cosine = style[:, 0], style[:, 1]
    norm = torch.sqrt(sine.square() + cosine.square())
    valid = norm > 1e-6
    sine = torch.where(valid, sine / norm.clamp_min(1e-6), torch.zeros_like(sine))[:, None, None, None, None]
    cosine = torch.where(valid, cosine / norm.clamp_min(1e-6), torch.ones_like(cosine))[:, None, None, None, None]
    grouped = features.unflatten(1, (-1, 5))
    x, y = grouped[:, :, 1], grouped[:, :, 2]
    return torch.stack((grouped[:, :, 0], cosine * x + sine * y, cosine * y - sine * x, grouped[:, :, 3], grouped[:, :, 4]), 2).flatten(1, 2)


def _steered_stencil(state: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    return _steer(_mps_stencil(state), style)


def _perceive(state: torch.Tensor, style: torch.Tensor | None) -> torch.Tensor:
    """Perception, turned into the tree's frame when ``style`` is given.

    Training on Metal computes the stencil and the turn in one compiled kernel
    instead of writing and rereading every feature in between; values are unchanged.
    """
    if style is None:
        return perceive_3d(state)
    if mps_training(state):
        return compiled(_steered_stencil)(state, style)
    return _steer(perceive_3d(state), style)


def _blockify(x: torch.Tensor, block: int) -> torch.Tensor:
    """[B, F, D, H, W] -> [B * blocks, F, block^3], blocks in (d, h, w) order per organism."""
    batch, features, depth, height, width = x.shape
    return (x.view(batch, features, depth // block, block, height // block, block, width // block, block)
            .permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, features, block ** 3))


def _unblockify(x: torch.Tensor, shape: torch.Size, block: int) -> torch.Tensor:
    batch, features, depth, height, width = shape
    return (x.view(batch, depth // block, height // block, width // block, features, block, block, block)
            .permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(shape))


def _block_features(state: torch.Tensor, index: torch.Tensor, block: int, style: torch.Tensor | None) -> torch.Tensor:
    # Compiled on Metal, the stencil is computed only for the gathered blocks.
    features = perceive_3d(state)
    if style is not None:
        features = _steer(features, style)
    return _blockify(features, block).index_select(0, index)


def _block_update(state: torch.Tensor, hidden: torch.Tensor, index: torch.Tensor, fire: torch.Tensor,
                  block: int) -> torch.Tensor:
    delta = hidden.new_zeros(state[:, :1].numel() // block ** 3, state.shape[1], block ** 3)
    return _metal_living_update(state, _unblockify(delta.index_copy(0, index, hidden), state.shape, block), fire)


def _clamp_state(state: torch.Tensor, limit: float) -> torch.Tensor:
    """Occupancy in [0, 1] and every other channel within +-limit."""
    return torch.cat((state[:, :1].clamp(0, 1), state[:, 1:].clamp(-limit, limit)), 1)


def _modulate(hidden, gamma, beta):
    return F.relu(hidden * (1 + gamma[..., None, None, None]) + beta[..., None, None, None])


def model_options(config: dict) -> dict:
    """Opt-in architecture settings for genome-conditioned models, from a run config.

    ``state_clamp: true`` clamps at the run's ``state_limit`` (4 by default)."""
    clamp = config.get("state_clamp", False)
    if clamp is True:
        clamp = float(config.get("state_limit", 4.0))
    return {
        "gene_modulation": bool(config.get("gene_modulation", False)),
        "steer_style": bool(config.get("steer_style", False)),
        "state_clamp": float(clamp) if clamp else None,
        "active_blocks": int(config.get("active_blocks") or 0) or None,
    }


class _PointwiseConv3d(nn.Conv3d):
    """A voxel-wise affine layer with the same checkpoint format as Conv3d."""

    def __init__(self, incoming: int, outgoing: int):
        super().__init__(incoming, outgoing, 1)

    def prepare_conditioning(self, fixed_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split fixed input channels' affine contribution out of a rollout."""
        split = self.in_channels - fixed_inputs.shape[1]
        return self.weight[:, :split].contiguous(), self._affine(
            fixed_inputs.to(self.weight), self.weight[:, split:].contiguous(), self.bias,
        )

    @staticmethod
    def _affine(state: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if state.device.type == "mps" and torch.is_grad_enabled():
            # Metal's 3D convolution backward is costly even for a 1x1x1
            # kernel. Flattening two spatial axes lets its 2D kernel perform
            # exactly the same independent affine transform at each voxel.
            # Without backward, native Conv3d is already as fast or faster.
            return F.conv2d(state.flatten(3), weight.squeeze(-1), bias).reshape(
                state.shape[0], weight.shape[0], *state.shape[2:],
            )
        return F.conv3d(state, weight, bias)

    def forward(self, state: torch.Tensor, *, prepared_conditioning=None) -> torch.Tensor:
        if prepared_conditioning is not None:
            weight, offset = prepared_conditioning
            return self._affine(state, weight, None) + offset
        return self._affine(state, self.weight, self.bias)


class NeuralCA3D(nn.Module):
    """Shared local 3x3x3 update rule for a semantic voxel state."""

    def __init__(
        self,
        channels: int,
        hidden: int = 64,
        genome_size: int = 0,
        fire_rate: float = 0.5,
        context_channels: int = 0,
        *,
        hidden_layers: list[int] | tuple[int, ...] | None = None,
        gene_modulation: bool = False,
        steer_style: bool = False,
        state_clamp: float | None = None,
        active_blocks: int | None = None,
    ):
        super().__init__()
        if not 0 < fire_rate <= 1:
            raise ValueError("fire_rate must be in (0, 1]")
        if active_blocks is not None and not 2 <= active_blocks <= 16:
            raise ValueError("active_blocks is a block edge length from 2 to 16")
        if context_channels < 0:
            raise ValueError("context_channels must be non-negative")
        if (gene_modulation or steer_style) and not genome_size:
            raise ValueError("gene_modulation and steer_style need genome inputs")
        if state_clamp is not None and not state_clamp > 0:
            raise ValueError("state_clamp must be a positive limit")
        if steer_style and context_channels:
            # Environment inputs include sideways gravity and wind arrows in grid
            # directions; steering would read them in the wrong frame. See
            # reports/architecture.md, "Limits of steering".
            raise ValueError("steer_style does not yet turn the environment's horizontal gravity and wind inputs; "
                             "use it without environment context")
        # steer_style reads gradients in the frame its style turns the tree to;
        # state_clamp bounds every step's state (see _steer and _clamp_state).
        self.steer_style, self.state_clamp = steer_style, state_clamp
        # With gradients on, run the per-cell network only on blocks of this edge that
        # hold living cells (see _block_forward); the result equals the dense step.
        self.active_blocks = active_blocks
        self.channels, self.genome_size, self.context_channels, self.fire_rate = channels, genome_size, context_channels, fire_rate
        self.hidden_layers = resolve_hidden_layers(hidden, hidden_layers)
        widths = (channels * 5 + genome_size + context_channels, *self.hidden_layers)
        layers = []
        for incoming, outgoing in zip(widths, widths[1:]):
            layers.extend((_PointwiseConv3d(incoming, outgoing), nn.ReLU()))
        self.update = nn.Sequential(*layers, _PointwiseConv3d(widths[-1], channels))
        nn.init.normal_(self.update[-1].weight, std=1e-3)
        nn.init.zeros_(self.update[-1].bias)
        # Genome inputs alone only shift each first-layer unit. With gene_modulation they
        # also scale it: h = ReLU(pre-activation * (1 + gene_scale(genome))), so a gene can
        # change how strongly a unit responds to what the cell sees. Zero-initialized, it
        # starts as exactly the unmodulated rule.
        self.gene_scale = nn.Linear(genome_size, self.hidden_layers[0]) if gene_modulation else None
        if self.gene_scale is not None:
            nn.init.zeros_(self.gene_scale.weight)
            nn.init.zeros_(self.gene_scale.bias)

    @property
    def gene_modulation(self) -> bool:
        return self.gene_scale is not None

    def living_mask(self, state: torch.Tensor) -> torch.Tensor:
        return F.max_pool3d(state[:, :1], 3, stride=1, padding=1) > 0.1

    def prepare_conditioning(self, genome: torch.Tensor | None, context: torch.Tensor):
        context = context.to(self.update[0].weight)
        if self.genome_size:
            if genome is None or genome.shape != (context.shape[0], self.genome_size):
                raise ValueError("genome must have shape [B, genome_size]")
            inherited = genome.to(context)[:, :, None, None, None].expand(-1, -1, *context.shape[2:])
            context = torch.cat((inherited, context), 1)
        prepared = self.update[0].prepare_conditioning(context)
        if self.gene_scale is not None:
            # Genes are fixed for the rollout, so the gene scale is too: once, not per step.
            prepared = (*prepared, self._gene_scale(genome.to(context)))
        return prepared

    def _gene_scale(self, genome: torch.Tensor) -> torch.Tensor:
        return (1 + self.gene_scale(genome))[..., None, None, None]

    def forward(
        self,
        state: torch.Tensor,
        genome: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        fire_mask: torch.Tensor | None = None,
        *,
        prepared_conditioning: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if state.ndim != 5 or state.shape[1] != self.channels:
            raise ValueError("state must have shape [B,C,D,H,W]")
        if (self.active_blocks and torch.is_grad_enabled()
                and all(length % self.active_blocks == 0 for length in state.shape[2:])):
            return self._block_forward(state, genome, context, fire_mask, prepared_conditioning)
        if self.genome_size and (genome is None or genome.shape != (state.shape[0], self.genome_size)):
            raise ValueError("genome must have shape [B, genome_size]")
        features = _perceive(state, genome[:, -2:].to(state) if self.steer_style else None)
        if self.genome_size and prepared_conditioning is None:
            features = torch.cat((features, genome[:, :, None, None, None].expand(-1, -1, *state.shape[2:])), 1)
        if self.context_channels:
            expected = (state.shape[0], self.context_channels, *state.shape[2:])
            if context is None or context.shape != expected:
                raise ValueError("context must have shape [B, context_channels, D, H, W]")
            if prepared_conditioning is None:
                features = torch.cat((features, context.to(features)), 1)
        elif context is not None:
            raise ValueError("this model was created without environment context channels")
        if _metal_fused.applies(self, state, prepared_conditioning):  # metal_fused
            fire = torch.rand_like(state[:, :1]) <= self.fire_rate if fire_mask is None else fire_mask  # metal_fused
            fused = _metal_fused.delta(self, state, features, fire, prepared_conditioning)  # metal_fused
            if fused is not None:  # metal_fused
                updated = compiled(_metal_living_update)(state, fused, fire)  # metal_fused
                return updated if self.state_clamp is None else _clamp_state(updated, self.state_clamp)  # metal_fused
            fire_mask = fire  # metal_fused: after a failure, the standard path reuses the drawn mask
        mps = mps_training(state)
        scale = None
        if prepared_conditioning is not None and len(prepared_conditioning) == 3:
            *prepared_conditioning, scale = prepared_conditioning
        elif self.gene_scale is not None:
            scale = self._gene_scale(genome.to(features))
        if prepared_conditioning is None and scale is None:
            delta = self.update(features)
        else:
            layers = iter(self.update)
            first = next(layers)
            if prepared_conditioning is not None and mps and isinstance(self.update[1], nn.ReLU):
                weight, offset = prepared_conditioning
                value = first._affine(features, weight, None)
                delta = compiled(_relu_offset)(value, offset) if scale is None else compiled(_relu_offset_scale)(value, offset, scale)
                next(layers)  # the ReLU just applied
            else:
                delta = first(features) if prepared_conditioning is None else first(features, prepared_conditioning=prepared_conditioning)
                if scale is not None:
                    delta = delta * scale  # scales the pre-activation; the ReLU comes next
            for layer in layers:
                delta = layer(delta)
        fire = torch.rand_like(state[:, :1]) <= self.fire_rate if fire_mask is None else fire_mask
        if fire.shape != state[:, :1].shape:
            raise ValueError("fire_mask must have shape [B,1,D,H,W]")
        updated = (compiled(_metal_living_update) if mps else _living_update)(state, delta, fire)
        return updated if self.state_clamp is None else _clamp_state(updated, self.state_clamp)

    def _block_forward(self, state, genome, context, fire_mask, prepared_conditioning) -> torch.Tensor:
        """The same step, with the network run only on blocks that hold living cells.

        A cell outside the living region has its update multiplied by zero, so skipping
        it changes nothing. Each step counts the active blocks (one GPU-to-CPU read) and
        lists them in a buffer rounded up to a sixteenth of all blocks, so the compiled
        kernels see few distinct sizes. Pays off on grids above 16^3, where trees fill
        a small share of the blocks (reports/architecture.md, "Scaling to 32^3").
        """
        block = self.active_blocks
        if self.genome_size and (genome is None or genome.shape != (state.shape[0], self.genome_size)):
            raise ValueError("genome must have shape [B, genome_size]")
        if self.context_channels:
            if context is None or context.shape != (state.shape[0], self.context_channels, *state.shape[2:]):
                raise ValueError("context must have shape [B, context_channels, D, H, W]")
        elif context is not None:
            raise ValueError("this model was created without environment context channels")
        mps = mps_training(state)
        active = _blockify(self.living_mask(state), block).any(2).flatten()
        total = active.numel()
        bucket = max(1, total // 16)
        capacity = min(total, max(1, -(-int(active.sum()) // bucket)) * bucket)
        # Active blocks first; the rest of the buffer holds idle blocks, masked below.
        index = torch.topk(active.to(state.dtype), capacity, sorted=False).indices
        organism = index // (total // state.shape[0])
        style = genome[:, -2:].to(state) if self.steer_style else None
        hidden = (compiled(_block_features) if mps else _block_features)(state, index, block, style)
        first, perceived = self.update[0], self.channels * 5
        scale = None
        if prepared_conditioning is not None:
            weight, offset, *scale = prepared_conditioning
            scale = scale[0].flatten(1) if scale else None
            offset = (offset.flatten(2)[organism] if offset.shape[2:] == (1, 1, 1)
                      else _blockify(offset, block).index_select(0, index))
        else:
            weight = first.weight[:, :perceived]
            offset = first.bias[None, :, None]
            if self.genome_size:
                genes = first.weight[:, perceived:perceived + self.genome_size, 0, 0, 0]
                offset = offset + (genome.to(state) @ genes.T)[organism][..., None]
            if self.context_channels:
                surroundings = _blockify(context.to(state), block).index_select(0, index)
                offset = offset + F.conv1d(surroundings, first.weight[:, perceived + self.genome_size:].flatten(2))
        hidden = F.conv1d(hidden, weight.flatten(2)) + offset
        if self.gene_scale is not None:
            hidden = hidden * (1 + self.gene_scale(genome.to(state)) if scale is None else scale)[organism][..., None]
        for layer in self.update[1:]:
            hidden = F.relu(hidden) if isinstance(layer, nn.ReLU) else F.conv1d(hidden, layer.weight.flatten(2), layer.bias)
        fire = torch.rand_like(state[:, :1]) <= self.fire_rate if fire_mask is None else fire_mask
        if fire.shape != state[:, :1].shape:
            raise ValueError("fire_mask must have shape [B,1,D,H,W]")
        updated = (compiled(_block_update) if mps else _block_update)(state, hidden, index, fire, block)
        return updated if self.state_clamp is None else _clamp_state(updated, self.state_clamp)


class TreeFamilyNCA3D(nn.Module):
    """Tree-family NCA with shared perception and explicit genome modulation."""

    def __init__(
        self,
        channels: int,
        hidden: int = 64,
        genome_size: int = 15,
        fire_rate: float = 0.5,
        context_channels: int = 0,
        family_count: int = 4,
        *,
        hidden_layers: list[int] | tuple[int, ...] | None = None,
        steer_style: bool = False,
        state_clamp: float | None = None,
        active_blocks: int | None = None,
    ):
        super().__init__()
        if not 0 < fire_rate <= 1:
            raise ValueError("fire_rate must be in (0, 1]")
        if active_blocks:
            raise ValueError("active_blocks runs specialist and gene models (NeuralCA3D), not tree_family models")
        if family_count < 2 or genome_size <= family_count or context_channels < 0:
            raise ValueError("tree family dimensions are invalid")
        if state_clamp is not None and not state_clamp > 0:
            raise ValueError("state_clamp must be a positive limit")
        if steer_style and context_channels:
            # Environment inputs include sideways gravity and wind arrows in grid
            # directions; steering would read them in the wrong frame. See
            # reports/architecture.md, "Limits of steering".
            raise ValueError("steer_style does not yet turn the environment's horizontal gravity and wind inputs; "
                             "use it without environment context")
        self.steer_style, self.state_clamp = steer_style, state_clamp
        self.channels = channels
        self.genome_size = genome_size
        self.context_channels = context_channels
        self.fire_rate = fire_rate
        self.family_count = family_count
        self.continuous_size = genome_size - family_count
        self.hidden_layers = resolve_hidden_layers(hidden, hidden_layers)
        self.shared = _PointwiseConv3d(channels * 5 + context_channels, self.hidden_layers[0])
        layers = []
        for incoming, outgoing in zip(self.hidden_layers, self.hidden_layers[1:]):
            layers.extend((_PointwiseConv3d(incoming, outgoing), nn.ReLU()))
        self.hidden_update = nn.Sequential(*layers)
        hidden = self.hidden_layers[-1]
        self.film = nn.ModuleList(nn.Linear(self.continuous_size, hidden * 2) for _ in range(family_count))
        self.heads = nn.ModuleList(_PointwiseConv3d(hidden, channels) for _ in range(family_count))
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for head in self.heads:
            nn.init.normal_(head.weight, std=1e-3)
            nn.init.zeros_(head.bias)

    def living_mask(self, state: torch.Tensor) -> torch.Tensor:
        return F.max_pool3d(state[:, :1], 3, stride=1, padding=1) > 0.1

    def prepare_conditioning(self, genome: torch.Tensor | None, context: torch.Tensor):
        return self.shared.prepare_conditioning(context)

    def prepare_genome(self, genome: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Prepare fixed conditioning for one rollout, retaining its autograd graph.

        The caller must discard this after changing weights or genomes. Keeping
        it local to a rollout avoids stale weights and freed backward graphs.
        """
        if genome is None or genome.ndim != 2 or genome.shape[1] != self.genome_size:
            raise ValueError("genome must have shape [B, genome_size]")
        family_ids = genome[:, :self.family_count].argmax(1)
        continuous = genome[:, self.family_count:].to(self.shared.weight)
        film_weight = torch.stack([film.weight for film in self.film])[family_ids]
        film_bias = torch.stack([film.bias for film in self.film])[family_ids]
        modulation = torch.bmm(film_weight, continuous.unsqueeze(2)).squeeze(2) + film_bias
        gamma, beta = modulation.chunk(2, 1)
        head_weight = torch.stack([head.weight[:, :, 0, 0, 0] for head in self.heads])[family_ids]
        head_bias = torch.stack([head.bias for head in self.heads])[family_ids]
        return gamma, beta, head_weight, head_bias

    def forward(
        self,
        state: torch.Tensor,
        genome: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        fire_mask: torch.Tensor | None = None,
        *,
        prepared_genome: tuple[torch.Tensor, ...] | None = None,
        prepared_conditioning: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if state.ndim != 5 or state.shape[1] != self.channels:
            raise ValueError("state must have shape [B,C,D,H,W]")
        if genome is None or genome.shape != (state.shape[0], self.genome_size):
            raise ValueError("genome must have shape [B, genome_size]")
        features = _perceive(state, genome[:, -2:].to(state) if self.steer_style else None)
        if self.context_channels:
            expected = (state.shape[0], self.context_channels, *state.shape[2:])
            if context is None or context.shape != expected:
                raise ValueError("context must have shape [B, context_channels, D, H, W]")
            if prepared_conditioning is None:
                features = torch.cat((features, context.to(features)), 1)
        elif context is not None:
            raise ValueError("this model was created without environment context channels")
        mps = mps_training(state)
        if prepared_conditioning is not None and mps:
            weight, offset = prepared_conditioning
            hidden = compiled(_relu_offset)(self.shared._affine(features, weight, None), offset)
        else:
            hidden = F.relu(self.shared(features) if prepared_conditioning is None else
                            self.shared(features, prepared_conditioning=prepared_conditioning))
        hidden = self.hidden_update(hidden)
        gamma, beta, head_weight, head_bias = self.prepare_genome(genome) if prepared_genome is None else prepared_genome
        modulated = (compiled(_modulate) if mps else _modulate)(hidden, gamma, beta)
        delta = torch.bmm(head_weight, modulated.flatten(2)).reshape_as(state) + head_bias[..., None, None, None]
        fire = torch.rand_like(state[:, :1]) <= self.fire_rate if fire_mask is None else fire_mask
        if fire.shape != state[:, :1].shape:
            raise ValueError("fire_mask must have shape [B,1,D,H,W]")
        updated = (compiled(_metal_living_update) if mps else _living_update)(state, delta, fire)
        return updated if self.state_clamp is None else _clamp_state(updated, self.state_clamp)

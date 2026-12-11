"""Differentiable morphology losses."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..perception_3d import compiled, mps_training
from ..state import StateLayout
from ..rollout import rollout


def seed_stability_loss(model, state: torch.Tensor, steps: int, layout: StateLayout,
                        genome=None, context=None, *, state_limit: float = 4., shared_fire_pairs: bool = False):
    """Penalize transient seed-growth spikes without asking a seed to be a tree."""
    if steps < 1:
        raise ValueError("seed stability requires positive steps")
    penalties = []
    def measure(step, current):
        if not step:
            return
        excess = F.relu(current.abs() - state_limit).square().flatten(1)
        occupancy = current[:, layout.occupancy]
        outside = (F.relu(-occupancy).square() + F.relu(occupancy - 1).square()).flatten(1)
        penalties.append(excess.mean() + excess.amax(1).mean() + outside.mean() + outside.amax(1).mean())
    rollout(model, state, steps, genome, context=context, shared_fire_pairs=shared_fire_pairs, on_step=measure)
    return torch.stack(penalties).mean()


def _trajectory_term(state: torch.Tensor, state_limit: float) -> torch.Tensor:
    excess = F.relu(state.abs() - state_limit).square().flatten(1)
    return excess.mean() + excess.amax(1).mean()


# Metal runs every eager op as its own kernel, so these many small reductions cost
# more than the network. Fusion is capped: larger generated kernels exceed Metal's
# 31-buffer argument limit and fail to compile. Training only (see perception_3d).
_MPS_OPTIONS = {"max_fusion_size": 4}


def _mps_compiled(function):
    return compiled(function, options=_MPS_OPTIONS)


class StateTrajectoryPenalty:
    """Bounded-state penalty for every step of a rollout, not only its last state.

    Pass an instance as ``rollout(..., observe=penalty)``. Each new state adds the
    same squared excess over ``state_limit`` as the ``magnitude`` loss (mean plus
    each organism's peak); ``value()`` is the mean over observed steps. It keeps a
    running sum, not a list of states.
    """

    def __init__(self, state_limit: float = 4.):
        if state_limit <= 0:
            raise ValueError("state_limit must be positive")
        self.state_limit = state_limit
        self.total: torch.Tensor | None = None
        self.steps = 0

    def __call__(self, step: int, state: torch.Tensor) -> None:
        term = _mps_compiled(_trajectory_term) if mps_training(state) else _trajectory_term
        value = term(state, self.state_limit)
        self.total = value if self.total is None else self.total + value
        self.steps += 1

    def value(self) -> torch.Tensor:
        if self.total is None:
            raise ValueError("no rollout steps were observed")
        return self.total / self.steps


def _soft_overlap(
    prediction: torch.Tensor, target: torch.Tensor, *, empty_normalizer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction, target = prediction.flatten(1), target.flatten(1)
    intersection = (prediction * target).sum(1)
    prediction_mass, target_mass = prediction.sum(1), target.sum(1)
    epsilon = 1e-6
    dice = (2 * intersection + epsilon) / (prediction_mass + target_mass + epsilon)
    iou = (intersection + epsilon) / (prediction_mass + target_mass - intersection + epsilon)
    # Empty masks have no overlap to learn: ordinary Dice stays near one even
    # for tiny false positives. Penalize their fraction directly instead.
    empty_loss = prediction_mass / (prediction.shape[1] if empty_normalizer is None else empty_normalizer.clamp_min(1))
    present = target_mass > 0
    return torch.where(present, 1 - dice, empty_loss).mean(), torch.where(present, 1 - iou, empty_loss).mean()


def _soft_erode(values: torch.Tensor) -> torch.Tensor:
    # Minimum over the 6-neighbour cross; borders do not erode (padding is -inf).
    return -torch.stack([F.max_pool3d(-values, kernel, 1, padding) for kernel, padding in (
        ((3, 1, 1), (1, 0, 0)), ((1, 3, 1), (0, 1, 0)), ((1, 1, 3), (0, 0, 1)))]).amax(0)


def soft_skeleton(values: torch.Tensor, iterations: int) -> torch.Tensor:
    """Differentiable centreline of [B, D, H, W] values in [0, 1] (clDice, Shit et al. 2021).

    Each round erodes once and keeps what an opening (erode, then dilate) removes:
    the ridge at that depth. ``iterations`` should reach the thickest part's radius.
    """
    current = values[:, None]
    opened = lambda x: F.max_pool3d(_soft_erode(x), 3, 1, 1)
    skeleton = F.relu(current - opened(current))
    for _ in range(iterations):
        current = _soft_erode(current)
        ridge = F.relu(current - opened(current))
        skeleton = skeleton + F.relu(ridge - skeleton * ridge)
    return skeleton[:, 0]


def _cldice(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - clDice: how much of each shape's centreline lies inside the other.

    Soft Dice weighs every voxel alike, so a one-voxel branch costs a few voxels'
    worth; here it costs its share of the target's centreline, which is far larger.
    Erosion depth grows with the grid (3 rounds at 16^3, 6 at 32^3).
    """
    iterations = max(3, round(3 * target.shape[-1] / 16))
    epsilon = 1.0
    predicted_skeleton = soft_skeleton(prediction, iterations).flatten(1)
    target_skeleton = soft_skeleton(target, iterations).flatten(1)
    precision = ((predicted_skeleton * target.flatten(1)).sum(1) + epsilon) / (predicted_skeleton.sum(1) + epsilon)
    sensitivity = ((target_skeleton * prediction.flatten(1)).sum(1) + epsilon) / (target_skeleton.sum(1) + epsilon)
    return (1 - 2 * precision * sensitivity / (precision + sensitivity)).mean()


def _distance_field(target: torch.Tensor) -> torch.Tensor:
    """Normalized Chebyshev distance to a target, using only torch pooling."""
    spatial = target.ndim - 1
    pool = F.max_pool3d if spatial == 3 else F.max_pool2d
    reached = target[:, None] > 0.5
    distance = torch.zeros_like(target[:, None])
    remaining = ~reached
    maximum = max(target.shape[1:])
    with torch.no_grad():
        for step in range(1, maximum + 1):
            expanded = pool(reached.float(), 3, stride=1, padding=1) > 0
            shell = expanded & remaining
            # Fixed-shape masking avoids nonzero() and a GPU-to-CPU wait on MPS.
            distance.masked_fill_(shell, step / maximum)
            reached |= shell
            remaining &= ~shell
    return distance[:, 0]


def _shape_descriptors(values: torch.Tensor, coordinates: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    spatial = values.ndim - 1
    mass = values.flatten(1).sum(1).clamp_min(1e-6)
    centroid = torch.stack([(values * coordinate).flatten(1).sum(1) / mass for coordinate in coordinates], 1)
    variance = torch.stack([
        (values * (coordinate - centroid[:, index].view(-1, *([1] * spatial))).square()).flatten(1).sum(1) / mass
        for index, coordinate in enumerate(coordinates)
    ], 1)
    return mass / values[0].numel(), variance[:, 0].clamp_min(1e-8).sqrt(), variance[:, 1:].sum(1).clamp_min(1e-8).sqrt(), centroid


@dataclass
class MorphologyTargets:
    occupancy: torch.Tensor
    foreground: torch.Tensor
    foreground_count: torch.Tensor
    background_count: torch.Tensor
    material_labels: torch.Tensor
    material_masks: tuple[torch.Tensor, ...]
    coordinates: tuple[torch.Tensor, ...]
    descriptors: tuple[torch.Tensor, ...]
    distance: torch.Tensor


@torch.no_grad()
def prepare_morphology_targets(
    target: torch.Tensor, material: torch.Tensor, *, distance: torch.Tensor | None = None,
) -> MorphologyTargets:
    """Compute constants once for a batch's growth and persistence losses.

    Targets must already use the state's device and floating-point dtype.
    Rebuild after replacing targets; this contains no model-dependent values.
    A cached distance field must belong to this exact target batch.
    """
    if distance is not None and distance.shape != target.shape:
        raise ValueError("cached distance shape must match the target")
    foreground = target > 0.5
    material = material.to(device=target.device, dtype=torch.long)
    coordinates = torch.meshgrid(
        *(torch.linspace(-1, 1, length, device=target.device, dtype=target.dtype) for length in target.shape[1:]),
        indexing="ij",
    )
    return MorphologyTargets(
        target, foreground,
        foreground.flatten(1).sum(1), (~foreground).flatten(1).sum(1),
        material.masked_fill(~foreground, -100),
        tuple(((material == index) & foreground).to(target) for index in (1, 2, 3)),
        coordinates, _shape_descriptors(target, coordinates),
        _distance_field(target) if distance is None else distance.to(target),
    )


def _shape_components(
    occupancy: torch.Tensor,
    material_logits: torch.Tensor,
    targets: MorphologyTargets,
) -> dict[str, torch.Tensor]:
    predicted = _shape_descriptors(occupancy, targets.coordinates)
    wanted = targets.descriptors
    material_probabilities = material_logits.softmax(1) * occupancy[:, None]
    body_mass = occupancy.flatten(1).sum(1)
    semantic_dice = {}
    for name, index in (("trunk_dice", 1), ("branch_dice", 2), ("leaf_dice", 3)):
        if index < material_probabilities.shape[1]:
            semantic_dice[name], _ = _soft_overlap(
                material_probabilities[:, index], targets.material_masks[index - 1],
                empty_normalizer=body_mass,
            )
    branch_loss = semantic_dice.get("branch_dice", occupancy.sum() * 0)
    return {
        "volume": (predicted[0] - wanted[0]).square().mean(),
        "height": (predicted[1] - wanted[1]).square().mean(),
        "width": (predicted[2] - wanted[2]).square().mean(),
        "centroid": (predicted[3] - wanted[3]).square().mean(),
        **semantic_dice,
        # Retain the old metric name for existing logs/configurations.
        "branch_distribution": branch_loss,
    }


def morphology_loss(
    state: torch.Tensor,
    occupancy_target: torch.Tensor,
    material_target: torch.Tensor,
    layout: StateLayout,
    weights: dict[str, float] | None = None,
    state_limit: float = 4.0,
    *,
    prepared_targets: MorphologyTargets | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute target, range, leakage, and bounded-state losses."""
    function = _mps_compiled(_morphology_loss) if mps_training(state) and prepared_targets is not None else _morphology_loss
    return function(state, occupancy_target, material_target, layout, weights, state_limit, prepared_targets=prepared_targets)


def _morphology_loss(
    state: torch.Tensor,
    occupancy_target: torch.Tensor,
    material_target: torch.Tensor,
    layout: StateLayout,
    weights: dict[str, float] | None = None,
    state_limit: float = 4.0,
    *,
    prepared_targets: MorphologyTargets | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute target, range, leakage, and bounded-state losses."""
    if state_limit <= 0:
        raise ValueError("state_limit must be positive")
    weights = weights or {}
    occupancy = state[:, layout.occupancy]
    targets = prepared_targets or prepare_morphology_targets(occupancy_target.to(occupancy), material_target)
    target = targets.occupancy
    squared_error = (occupancy - target).square().flatten(1)
    foreground = targets.foreground.flatten(1)
    background = ~foreground
    foreground_error = (squared_error * foreground).sum(1) / targets.foreground_count.clamp_min(1)
    background_error = (squared_error * background).sum(1) / targets.background_count.clamp_min(1)
    prediction = occupancy.clamp(0, 1)
    soft_dice, soft_iou = _soft_overlap(prediction, target)
    state_excess = F.relu(state.abs() - state_limit).square().flatten(1)
    occupancy_excess = F.relu(-occupancy).square() + F.relu(occupancy - 1).square()
    components = {
        # Equal foreground/background weighting prevents sparse 3D trees from
        # making an empty or averaged organism look deceptively inexpensive.
        "occupancy": ((foreground_error + background_error) * 0.5).mean(),
        "leakage": (occupancy * (1 - target)).square().mean(),
        "occupancy_range": occupancy_excess.mean(),
        # Keep pressure on widespread violations and each organism's worst
        # spike: averaging alone hides isolated unstable voxels/channels.
        "magnitude": state_excess.mean() + state_excess.amax(1).mean(),
        "soft_dice": soft_dice,
        "soft_iou": soft_iou,
        "distance": (prediction * (1 - target) * targets.distance).mean(),
    }
    # Opt in independently of the mean penalty for controlled fine-tuning.
    if weights.get("occupancy_range_peak", 0.0):
        components["occupancy_range_peak"] = occupancy_excess.flatten(1).amax(1).mean()
    if weights.get("relative_volume", 0.0):
        # "volume" divides by the whole grid, so a tree 50% too large costs about
        # (75 / 4096)^2. Relative to the target's own mass the same tree costs .25,
        # which makes overgrowth as visible as a missing branch.
        target_mass = target.flatten(1).sum(1).clamp_min(1)
        components["relative_volume"] = ((prediction.flatten(1).sum(1) - target_mass) / target_mass).square().mean()
    if weights.get("cldice", 0.0):
        # Thin branches: losing one costs its share of the centreline, not of the volume.
        components["cldice"] = _cldice(prediction, target)
    # Ignore background in a fixed-shape loss instead of gathering occupied
    # voxels, which requires nonzero() and a GPU-to-CPU synchronization.
    components["material"] = F.cross_entropy(
        state[:, layout.material_slice], targets.material_labels, reduction="sum", ignore_index=-100,
    ) / targets.foreground_count.sum().clamp_min(1)
    components.update(_shape_components(prediction, state[:, layout.material_slice], targets))
    structural = {
        "soft_dice", "soft_iou", "distance", "height", "width", "volume", "relative_volume", "centroid",
        "trunk_dice", "branch_dice", "leaf_dice", "branch_distribution", "cldice",
    }
    total = sum(weights.get(name, 0.0 if name in structural else 1.0) * value for name, value in components.items())
    return total, components


def _pair_mean(per_pair: torch.Tensor, informative: torch.Tensor, informative_only: bool) -> torch.Tensor:
    """Average per-pair losses. With ``informative_only``, pairs whose targets do not
    differ (neutral pairs) are left out instead of diluting the mean with zeros."""
    if not informative_only:
        return per_pair.mean()
    return per_pair.sum() / informative.sum().clamp_min(1)


def counterfactual_loss(
    state: torch.Tensor, occupancy_target: torch.Tensor, layout: StateLayout,
    material_target: torch.Tensor | None = None, *, informative_only: bool = False,
) -> torch.Tensor:
    """Match signed occupancy changes and material swaps on affected voxels."""
    function = _mps_compiled(_counterfactual_loss) if mps_training(state) else _counterfactual_loss
    return function(state, occupancy_target, layout, material_target, informative_only=informative_only)


def _counterfactual_loss(
    state: torch.Tensor, occupancy_target: torch.Tensor, layout: StateLayout,
    material_target: torch.Tensor | None = None, *, informative_only: bool = False,
) -> torch.Tensor:
    """Match signed occupancy changes and material swaps on affected voxels."""
    if len(state) < 2 or len(state) % 2 or len(occupancy_target) != len(state):
        raise ValueError("counterfactual loss requires adjacent even-sized pairs")
    # Raw values preserve gradients outside [0, 1]. Individual occupancy and
    # range losses still anchor both members rather than just their difference.
    occupancy = state[:, layout.occupancy]
    target = occupancy_target.to(occupancy)
    predicted_change = occupancy[1::2] - occupancy[0::2]
    target_change = target[1::2] - target[0::2]
    changed = target_change.abs() > 1e-6
    errors = (predicted_change - target_change).abs().flatten(1)
    changed = changed.flatten(1)
    loss = _pair_mean((errors * changed).sum(1) / changed.sum(1).clamp_min(1), changed.any(1), informative_only)
    if material_target is not None:
        if material_target.shape != occupancy_target.shape:
            raise ValueError("counterfactual material targets must match occupancy targets")
        labels = material_target.to(device=state.device, dtype=torch.long)
        # Occupancy changes are covered above; this term teaches semantic swaps
        # within shared foreground, even when the silhouettes are identical.
        swapped = ((target[::2] > .5) & (target[1::2] > .5) & (labels[::2] != labels[1::2])).flatten(1)
        probabilities = state[:, layout.material_slice].softmax(1)
        change = probabilities[1::2] - probabilities[::2]
        source_change = change.gather(1, labels[::2, None]).squeeze(1)
        destination_change = change.gather(1, labels[1::2, None]).squeeze(1)
        errors = .5 * ((source_change + 1).abs() + (destination_change - 1).abs()).flatten(1)
        loss = loss + _pair_mean((errors * swapped).sum(1) / swapped.sum(1).clamp_min(1), swapped.any(1), informative_only)
    return loss




def changed_voxel_loss(
    state: torch.Tensor, occupancy_target: torch.Tensor, layout: StateLayout,
    material_target: torch.Tensor | None = None, *, informative_only: bool = False,
) -> torch.Tensor:
    """Ablation of counterfactual_loss: same voxels, normalization and scale, scored per example.

    Each pair member is compared with its own target on the voxels where the pair's
    targets differ; the two outputs are never compared with each other.
    """
    if len(state) < 2 or len(state) % 2 or len(occupancy_target) != len(state):
        raise ValueError("changed-voxel loss requires adjacent even-sized pairs")
    occupancy = state[:, layout.occupancy]
    target = occupancy_target.to(occupancy)
    changed = ((target[1::2] - target[0::2]).abs() > 1e-6).repeat_interleave(2, 0).flatten(1)
    errors = (occupancy - target).abs().flatten(1)
    # Summing both members gives each voxel the same gradient scale as the difference loss.
    loss = _pair_mean(((errors * changed).sum(1) / changed.sum(1).clamp_min(1)).view(-1, 2).sum(1),
                      changed[::2].any(1), informative_only)
    if material_target is not None:
        if material_target.shape != occupancy_target.shape:
            raise ValueError("changed-voxel material targets must match occupancy targets")
        labels = material_target.to(device=state.device, dtype=torch.long)
        swapped = ((target[::2] > .5) & (target[1::2] > .5) & (labels[::2] != labels[1::2]))
        swapped = swapped.repeat_interleave(2, 0).flatten(1)
        own = state[:, layout.material_slice].softmax(1).gather(1, labels[:, None]).squeeze(1)
        errors = (own - 1).abs().flatten(1)
        loss = loss + .5 * _pair_mean(((errors * swapped).sum(1) / swapped.sum(1).clamp_min(1)).view(-1, 2).sum(1),
                                      swapped[::2].any(1), informative_only)
    return loss


def stability_loss(state: torch.Tensor, continued_state: torch.Tensor) -> torch.Tensor:
    return (state[:, :1] - continued_state[:, :1]).square().mean()

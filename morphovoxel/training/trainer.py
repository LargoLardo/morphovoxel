"""Shared trainer for tree specialists, single-tree gene models, and tree families."""
from __future__ import annotations

import dataclasses
import functools
import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..checkpointing import CHECKPOINT_FORMAT_VERSION, convert_specialist_to_family, initialize_tree_family, load_checkpoint, save_checkpoint
from ..config import save_config
from ..environment import ENVIRONMENT_CHANNELS, ENVIRONMENT_SCHEMA_VERSION, EnvironmentSpec, environment_context_batch
from ..genomes import FAMILY_GENE_NAMES, ENVIRONMENT_GENE_NAMES, TREE_FAMILIES, TREE_GENE_SPECS, TREE_GENOME_VERSION, TreeGenome, tree_genome_tensor
from ..metrics import morphology_metrics
from ..model_3d import NeuralCA3D, TreeFamilyNCA3D, model_options
from ..random_utils import resolve_device, seed_everything
from ..rollout import rollout
from ..seeding import seed_state
from ..state import StateLayout
from ..targets import make_tree_target
from ..targets.targets_3d import TREE_TARGET_VERSION
from ..utils import create_run_directory, metadata, steps_per_second, write_json, write_live_preview
from ..validation import VALIDATION_SCHEMA_VERSION, ValidationCase, ValidationCriteria, build_candidate_panel, build_gene_response_panel, build_gene_transition_panel, build_transition_panel, build_validation_panel, validate_panel, validate_gene_transition_sessions
from .losses import StateTrajectoryPenalty, _distance_field, changed_voxel_loss, counterfactual_loss, morphology_loss, prepare_morphology_targets, seed_stability_loss
from .family import curriculum_sampling_options, curriculum_values, family_style_seeds, gene_focus_weights, gene_condition_schedule, sample_counterfactual_family_data, sample_transition_destinations, validate_family_styles
from .state_pool import PoolBatch, StatePool
from .transition import base_reference, family_pool, fit_reference, replay_recipe, replay_sampling_options, retention_panel, retention_metrics, retention_failures, inherit_retention, survival_metrics, survival_settings, transition_rank

LOGGER = logging.getLogger(__name__)


def _write_metrics(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(path)


def _rng_byte_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.as_tensor(value, dtype=torch.uint8, device="cpu").contiguous()


def _restore_rng_state(payload: dict | None) -> None:
    """Continue the exact stochastic streams stored by a true resume."""
    if not isinstance(payload, dict):
        return
    if payload.get("python") is not None:
        random.setstate(payload["python"])
    if payload.get("numpy") is not None:
        np.random.set_state(payload["numpy"])
    if payload.get("torch") is not None:
        torch.set_rng_state(_rng_byte_tensor(payload["torch"]))
    cuda_states = payload.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG state count does not match available CUDA devices")
        torch.cuda.set_rng_state_all([_rng_byte_tensor(state) for state in cuda_states])
    if payload.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(_rng_byte_tensor(payload["mps"]))


def _step_range(value, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    if isinstance(value, int):
        if value < 0:
            raise ValueError("step ranges must be non-negative and ordered")
        return value, value
    minimum, maximum = map(int, value)
    if minimum < 0 or maximum < minimum:
        raise ValueError("step ranges must be non-negative and ordered")
    return minimum, maximum


TRANSITION_MIX_DEFAULT = {"neutral": .25, "variation": .25, "hold": .25, "edit": .25}


def _transition_mix(config: dict) -> tuple[float, float, float]:
    """Cumulative thresholds (neutral, +variation, +hold) for gene-transition batches.

    A batch whose draw reaches the last threshold is a live edit. The default is a
    quarter each, the original split, and draws the same batches."""
    mix = config.get("transition_batch_mix")
    if mix is None:
        mix = TRANSITION_MIX_DEFAULT
    if not isinstance(mix, dict) or set(mix) - set(TRANSITION_MIX_DEFAULT):
        raise ValueError("transition_batch_mix maps neutral, variation, hold and edit to fractions")
    values = {name: float(mix.get(name, 0.)) for name in TRANSITION_MIX_DEFAULT}
    if any(not 0 <= value <= 1 for value in values.values()) or abs(sum(values.values()) - 1) > 1e-6 or not values["edit"]:
        raise ValueError("transition_batch_mix fractions must be within [0, 1], sum to 1, and include edits")
    neutral = values["neutral"]
    return neutral, neutral + values["variation"], neutral + values["variation"] + values["hold"]


def _gradient_accumulation_steps(config: dict) -> int:
    enabled = config.get("gradient_accumulation", False)
    value = config.get("gradient_accumulation_steps", 1)
    if not isinstance(enabled, bool):
        raise ValueError("gradient_accumulation must be true or false")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    return value if enabled else 1


@torch.no_grad()
def _mature_transition_sources(model, state, genomes, context, ages, minimum_age, *, shared_fire_pairs=False):
    """Warm only young sources, preserving pair randomness and exact pool ages."""
    remaining = (minimum_age - ages.detach().cpu()).clamp_min(0)
    if shared_fire_pairs and (len(remaining) % 2 or not torch.equal(remaining[::2], remaining[1::2])):
        raise ValueError("paired transition sources must have matching ages")
    mature = state.detach().clone() if bool(remaining.any()) else state.detach()
    for steps in remaining.unique(sorted=True).tolist():
        if not steps:
            continue
        indices = torch.nonzero(remaining == steps, as_tuple=False).flatten().to(state.device)
        mature[indices], _ = rollout(
            model, state[indices], steps, genomes[indices],
            context=context[indices] if context is not None else None,
            shared_fire_pairs=shared_fire_pairs,
        )
    return mature, ages + remaining.to(ages.device)


def _training_horizons(
    rollout_range: tuple[int, int],
    persistence_range: tuple[int, int],
    differentiable_step_limit: int | None = None,
) -> tuple[int, int]:
    """Sample a growth/recheck horizon that fits in the retained autograd graph."""
    minimum, maximum = rollout_range
    persistence_minimum, persistence_maximum = persistence_range
    if differentiable_step_limit is None:
        return random.randint(minimum, maximum), random.randint(persistence_minimum, persistence_maximum)
    if isinstance(differentiable_step_limit, bool) or differentiable_step_limit <= 0:
        raise ValueError("differentiable_step_limit must be a positive integer")
    growth_maximum = min(maximum, differentiable_step_limit - persistence_minimum)
    if growth_maximum < minimum:
        raise ValueError(
            "differentiable_step_limit is smaller than the minimum rollout_steps plus persistence_steps"
        )
    steps = random.randint(minimum, growth_maximum)
    return steps, random.randint(persistence_minimum, min(persistence_maximum, differentiable_step_limit - steps))


def _guard_tree_family_cuda_memory(
    *,
    device: torch.device,
    world_size: int,
    batch_size: int,
    rollout_maximum: int,
    persistence_maximum: int,
    differentiable_step_limit: int | None,
) -> None:
    """Reject a known-unworkable 32³ family setup before CUDA runs out of memory."""
    if device.type != "cuda":
        return
    total_memory = torch.cuda.get_device_properties(device).total_memory
    if total_memory > 8 * 1024**3:
        return
    horizon = rollout_maximum + persistence_maximum
    if differentiable_step_limit is not None:
        horizon = min(horizon, differentiable_step_limit)
    workload = batch_size * world_size**3 * horizon
    if workload > 3_250_000:
        raise ValueError(
            "CUDA memory guard: this tree-family workload is too large for an 8 GB-or-smaller GPU. "
            "For world_size: 32 use batch_size: 2, rollout_steps: [24, 32], "
            "persistence_steps: [16, 16], and differentiable_step_limit: 48; "
            "use world_size: 16 for the standard batch_size: 8 preset."
        )


def _tree_settings(config: dict) -> tuple[TreeGenome, EnvironmentSpec]:
    genome_value = config.get("tree_genome", {})
    environment_value = config.get("environment", {})
    if not isinstance(genome_value, dict) or not isinstance(environment_value, dict):
        raise ValueError("tree_genome and environment must be mappings")
    return TreeGenome.from_dict(genome_value), EnvironmentSpec.from_dict(environment_value)


def _restore_pool(saved: dict) -> StatePool:
    optional = {
        name: saved.get(name)
        for name in (
            "target_occupancy", "target_materials", "environments",
            "environment_specs", "style_seeds", "condition_ids", "pair_ids", "target_distances", "refresh_visits",
        )
    }
    if optional["target_occupancy"] is not None and optional["target_distances"] is None:
        # Older checkpoints predate the derived distance cache.
        optional["target_distances"] = _distance_field(optional["target_occupancy"])
    return StatePool(saved["states"], saved["genomes"], saved.get("ages"), **optional)


def _pool_actions(
    state: torch.Tensor,
    target: torch.Tensor,
    ages: torch.Tensor,
    fresh_count: int,
    damage_fraction: float,
    mature_age: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose the worst samples to reseed and the best mature samples to damage."""
    living = state[:, 0].flatten(1).amax(1) > 0.1
    valid_target = target.flatten(1).amax(1) > 0.5
    errors = torch.nan_to_num(
        (state[:, 0] - target).square().flatten(1).mean(1),
        nan=float("inf"), posinf=float("inf"), neginf=float("inf"),
    )
    invalid = ~living | ~valid_target
    errors = errors.masked_fill(invalid, float("inf"))
    # A dead NCA has no living cells from which to regrow and receives no
    # useful gradient through the living mask, so it must be reseeded even if
    # the configured routine fresh fraction would choose fewer samples.
    fresh_count = min(len(state), max(0, fresh_count, int(invalid.sum())))
    reseed = torch.topk(errors, fresh_count).indices if fresh_count else torch.empty(0, dtype=torch.long, device=state.device)
    if damage_fraction <= 0:
        return reseed, reseed.new_empty(0)
    eligible = (ages.to(state.device) >= mature_age) & living & valid_target
    if len(reseed):
        eligible[reseed] = False
    candidates = torch.nonzero(eligible, as_tuple=False).flatten()
    damage_count = min(len(candidates), round(len(candidates) * max(0.0, min(1.0, damage_fraction))))
    if damage_fraction > 0 and len(candidates) and not damage_count:
        damage_count = 1
    damage = candidates[torch.argsort(errors[candidates])[:damage_count]] if damage_count else torch.empty(0, dtype=torch.long, device=state.device)
    return reseed, damage


def _paired_pool_actions(
    state: torch.Tensor,
    target: torch.Tensor,
    ages: torch.Tensor,
    fresh_pair_count: int,
    damage_fraction: float,
    mature_age: int,
    *, refresh_visits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cycle reseeding by pair; never let an easy condition evict a hard one."""
    if len(state) % 2:
        raise ValueError("counterfactual batches must contain adjacent pairs")
    living = state[:, 0].flatten(1).amax(1) > 0.1
    valid_target = target.flatten(1).amax(1) > 0.5
    invalid = (~living | ~valid_target).view(-1, 2).any(1)
    pair_count = len(state) // 2
    # Transition sources can all have the same biological age. Prefer visits
    # since replacement; keep ages solely for damage/maturation eligibility.
    pair_ages = (ages if refresh_visits is None else refresh_visits).view(-1, 2).amin(1)
    oldest = torch.argsort(pair_ages, descending=True, stable=True)
    reseed_pairs = set(oldest[:min(pair_count, max(0, fresh_pair_count))].tolist())
    reseed_pairs.update(torch.nonzero(invalid, as_tuple=False).flatten().tolist())
    reseed = torch.tensor(
        [item for pair in sorted(reseed_pairs) for item in (pair * 2, pair * 2 + 1)],
        dtype=torch.long, device=state.device,
    )
    if damage_fraction <= 0:
        return reseed, reseed.new_empty(0)
    return reseed, _paired_damage(state, target, ages, reseed_pairs, damage_fraction, mature_age)


def _paired_damage(
    state: torch.Tensor, target: torch.Tensor, ages: torch.Tensor, reseed_pairs: set[int],
    damage_fraction: float, mature_age: int,
) -> torch.Tensor:
    """The best mature living pairs, excluding ``reseed_pairs``, as adjacent indices."""
    living = state[:, 0].flatten(1).amax(1) > 0.1
    valid_target = target.flatten(1).amax(1) > 0.5
    entry_error = torch.nan_to_num(
        (state[:, 0] - target).square().flatten(1).mean(1),
        nan=float("inf"), posinf=float("inf"), neginf=float("inf"),
    )
    pair_error = entry_error.view(-1, 2).amax(1)
    eligible = (ages.to(state.device).view(-1, 2).amin(1) >= mature_age) & living.view(-1, 2).all(1) & valid_target.view(-1, 2).all(1)
    if reseed_pairs:
        eligible[list(reseed_pairs)] = False
    candidates = torch.nonzero(eligible, as_tuple=False).flatten()
    damage_count = min(len(candidates), round(len(candidates) * max(0.0, min(1.0, damage_fraction))))
    if damage_fraction > 0 and len(candidates) and not damage_count:
        damage_count = 1
    chosen = candidates[torch.argsort(pair_error[candidates])[:damage_count]] if damage_count else candidates[:0]
    return torch.tensor(
        [item for pair in chosen.tolist() for item in (pair * 2, pair * 2 + 1)],
        dtype=torch.long, device=state.device,
    )


_DEVICE_FIELDS = ("states", "target_occupancy", "target_distances", "environments", "genomes", "target_materials")


def _batch_to_device(batch: PoolBatch, device: torch.device) -> PoolBatch:
    """Copy the tensors a rollout and its losses read to ``device``, one copy per dtype.

    Each host-to-Metal copy waits for the GPU to finish all queued work, so one copy
    per field was one full synchronization each. Indices, ages and identities stay on
    the CPU with the pool they index.
    """
    if device.type == "cpu":
        return batch
    fields = {name: getattr(batch, name) for name in _DEVICE_FIELDS if getattr(batch, name) is not None}
    moved = {}
    for dtype in dict.fromkeys(value.dtype for value in fields.values()):
        group = [name for name, value in fields.items() if value.dtype == dtype]
        packed = torch.cat([fields[name].reshape(-1) for name in group]).to(device)
        for name, part in zip(group, packed.split([fields[name].numel() for name in group])):
            moved[name] = part.view(fields[name].shape)
    return dataclasses.replace(batch, **moved)


class _ReplacementPrefetch:
    """Runs sample_counterfactual_family_data for a predicted request on a worker thread.

    The function is deterministic in its arguments, so a result whose request equals
    the actual one is exactly what calling it then would return; any other request is
    computed on the spot. Target rasterization is CPU work that otherwise left the GPU
    idle at the start of every update.
    """

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="targets")
        self._pending = None
        self.used = 0  # requests answered by a prefetched result

    def submit(self, request: dict | None) -> None:
        self._pending = None if not request else (request, self._executor.submit(sample_counterfactual_family_data, **request))

    def take(self, request: dict):
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] == request:
            self.used += 1
            return pending[1].result()
        if pending is not None:
            pending[1].cancel()
        return sample_counterfactual_family_data(**request)


def _stream_seed(seed: int, purpose: int, step: int, *extra: int) -> int:
    """A seed for one purpose at one step, independent across training seeds.

    ``seed + offset + step`` would hand seed s+1 at step m the stream seed s used
    at step m+1, so repeated seeds would share samples and look more alike.
    """
    return int(np.random.SeedSequence((seed % 2**63, purpose, step, *extra)).generate_state(1)[0] & 0x7FFFFFFF)


def _keep_viable_damage(original: torch.Tensor, damaged: torch.Tensor, *, paired: bool = False) -> torch.Tensor:
    """Reject lethal damage, keeping counterfactual pairs on the same damage mask."""
    if original.shape != damaged.shape:
        raise ValueError("original and damaged states must have the same shape")
    living = damaged[:, 0].flatten(1).amax(1) > 0.1
    if paired:
        if len(original) % 2:
            raise ValueError("paired damage requires adjacent even-sized pairs")
        living = living.view(-1, 2).all(1).repeat_interleave(2)
    return torch.where(living.view(-1, *([1] * (damaged.ndim - 1))), damaged, original)


def _make_scheduler(optimizer, settings):
    """StepLR keyword arguments, {"kind": "cosine", "total": N, "min_factor": f, "start": S},
    or {"kind": "warmup", "steps": N}.

    The cosine schedule holds the base learning rate until update ``start`` (default 0),
    then falls to ``min_factor`` of it by update ``total``, counted from the start of
    training (not of a resumed segment, whose scheduler state comes back from the
    checkpoint), then stays there. Holding, then decaying over the last quarter, keeps a
    constant rate's learning speed without its late loss spikes.
    The warmup schedule rises linearly to the base rate over its first ``steps`` updates,
    then stays there: a fine-tune starts with a fresh Adam state, whose first updates
    are otherwise full-size on every weight.
    """
    if not settings:
        return None
    settings = dict(settings)
    kind = settings.pop("kind", "step")
    if kind == "warmup":
        steps = int(settings.pop("steps"))
        if settings or steps < 1:
            raise ValueError("a warmup scheduler takes steps >= 1 only")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, functools.partial(_warmup_factor, steps=steps))
    if kind != "cosine":
        return torch.optim.lr_scheduler.StepLR(optimizer, **settings)
    total, floor = int(settings.pop("total")), float(settings.pop("min_factor", 0.1))
    start = int(settings.pop("start", 0))
    if settings or total < 1 or not 0 <= floor <= 1 or not 0 <= start < total:
        raise ValueError("a cosine scheduler takes total >= 1, min_factor in [0, 1] and 0 <= start < total only")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, functools.partial(_cosine_factor, total=total, floor=floor, start=start))


def _cosine_factor(step: int, *, total: int, floor: float, start: int = 0) -> float:
    progress = min(max(step - start, 0), total - start) / (total - start)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def _warmup_factor(step: int, *, steps: int) -> float:
    return min(1.0, (step + 1) / steps)


def _inherit_rule_options(config: dict, source_config: dict) -> None:
    """A genome-conditioned checkpoint keeps its steering and clamp.

    Neither has weights, so a strict load cannot catch a mismatch: the weights would
    silently run in another frame or without their clamp. The clamp is copied as the
    source's number, so the run's own ``state_limit`` (losses, validation) stays its own.
    """
    # Only differences are written: an unchanged config keeps a resumed run's best checkpoint comparable.
    steer = bool(source_config.get("steer_style", False))
    if bool(config.get("steer_style", False)) != steer:
        config["steer_style"] = steer
    clamp = model_options(source_config)["state_clamp"]
    if model_options(config)["state_clamp"] != clamp:
        config["state_clamp"] = clamp or False


def train(config: dict) -> Path:
    """Train an NCA and persist a reproducible, visualizable run."""
    config = dict(config)
    seed = int(config.get("seed", 0))
    device = resolve_device(config.get("device", "auto"))
    seed_everything(seed, deterministic=device.type != "mps")
    if device.type == "mps":
        LOGGER.info("Using Apple Metal (MPS): training is seeded, but GPU operations are not guaranteed deterministic.")
    model_kind = str(config.get("model_kind", ""))
    if model_kind not in {"tree_specialist", "tree_family", "tree_gene"}:
        raise ValueError("model_kind must be tree_specialist, tree_family, or tree_gene")
    if model_kind == "tree_gene":
        config.setdefault("family_curriculum", "variation")
    source_path = config.get("resume") or config.get("initialize_from_checkpoint") or config.get("initialize_from_specialist")
    source_payload = None
    gene_curriculum = config.get("family_curriculum") in {"variation", "gene_transition"}
    if model_kind in {"tree_family", "tree_gene"} and gene_curriculum and source_path:
        source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
        if not isinstance(source_payload, dict):
            raise ValueError("initialization checkpoint payload must be a mapping")
        source_config = source_payload.get("config") or {}
        source_metadata = source_payload.get("metadata") or source_config
        if not isinstance(source_config, dict) or not isinstance(source_metadata, dict):
            raise ValueError("initialization checkpoint config and metadata must be mappings")
        source_kind = source_metadata.get("model_kind")
        if source_kind not in {"tree_specialist", "tree_gene", "tree_family"}:
            raise ValueError("gene curricula require a tree specialist or genome-conditioned tree checkpoint")
        # The curriculum follows the input checkpoint, not a separate preset.
        model_kind = "tree_family" if source_kind == "tree_family" else "tree_gene"
        if model_kind == "tree_gene":
            source_genome = TreeGenome.from_dict(source_config.get("tree_genome", {}))
            requested = TreeGenome.from_dict(config.get("tree_genome", source_genome.to_dict()))
            if requested.family != source_genome.family:
                raise ValueError(f"checkpoint specializes in {source_genome.family}; cannot train it as {requested.family}")
            config.setdefault("tree_genome", source_genome.to_dict())
        # Continuing trained weights requires the checkpoint's architecture.
        # Preset defaults must not silently add context or resize its channels.
        # deepen_initialization is the one exception: it asks for extra hidden layers
        # on top of a specialist's or gene model's, inserted as the identity.
        deepen = bool(config.get("deepen_initialization")) and source_kind in {"tree_specialist", "tree_gene"} and not config.get("resume")
        inherited = ("hidden_layers", "model_width", "hidden_channels", "materials", "fire_rate")
        if source_kind != "tree_specialist":  # a specialist has none of these; the new model may add them
            inherited += ("gene_modulation",)
            _inherit_rule_options(config, source_config)
        for key in inherited:
            if key in source_config and not (deepen and key == "hidden_layers"):
                config[key] = source_config[key]
        config["environment_conditioning"] = bool(source_metadata.get("context_channels", 0))
    elif model_kind in {"tree_family", "tree_gene"} and source_path:
        source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
        source_checkpoint = source_checkpoint if isinstance(source_checkpoint, dict) else {}
        source_config = source_checkpoint.get("config") or {}
        if (source_checkpoint.get("metadata") or source_config).get("model_kind") in {"tree_family", "tree_gene"}:
            _inherit_rule_options(config, source_config)
        del source_checkpoint
    tree_gene = model_kind == "tree_gene"
    tree_conditioned = model_kind in {"tree_family", "tree_gene"}
    if tree_gene:
        if not gene_curriculum:
            raise ValueError("single-tree gene training supports variation or gene_transition only")
    tree_specialist = model_kind == "tree_specialist"
    phase_two = config.get("family_curriculum") is not None
    focus_weights = gene_focus_weights(config)
    iterations = int(config.get("iterations", 10))
    if phase_two:
        if not tree_conditioned:
            raise ValueError("family_curriculum is only valid for genome-conditioned tree training")
        family_style_seeds(config)
        config["train_light_tropism"] = False
    train_light_tropism = bool(config.get("train_light_tropism", False)) if tree_conditioned else False
    config["model_kind"] = model_kind
    config.setdefault("genome_schema_version", TREE_GENOME_VERSION)
    config.setdefault("environment_schema_version", ENVIRONMENT_SCHEMA_VERSION)
    config["target_generator"] = {"name": "procedural_tree", "version": TREE_TARGET_VERSION}
    config["target_generator_version"] = TREE_TARGET_VERSION
    config["tree_validation_version"] = VALIDATION_SCHEMA_VERSION
    if tree_conditioned:
        config.setdefault(
            "training_genome_ranges",
            {
                spec.name: [spec.minimum, spec.maximum]
                if config.get("family_curriculum") not in {"basics", "transition"} and (spec.name != "light_tropism" or train_light_tropism) else [0.0, 0.0]
                for spec in TREE_GENE_SPECS
            },
        )
        config.setdefault("validation_panel", {
            "categories": ([config["family_curriculum"]] if config.get("family_curriculum") in {"transition", "gene_transition"}
                           else ["default", "boundary", "random", "interpolation", "mutation", "archive"]),
            "fire_seeds": config.get("validation_fire_seeds", [seed + 100_000, seed + 100_001]),
            "steps": int(config.get("validation_steps", 256)),
        })
    tree_default, environment_default = _tree_settings(config)
    trained_families = (tree_default.family,) if tree_gene else TREE_FAMILIES
    if tree_gene:
        config["tree_genome"] = tree_default.to_dict()
    if tree_specialist:
        config.setdefault(
            "training_genome_ranges",
            {spec.name: [tree_default.value(spec.name), tree_default.value(spec.name)] for spec in TREE_GENE_SPECS},
        )
    size, batch = int(config.get("world_size", 16)), int(config.get("batch_size", 1))
    layout = StateLayout(materials=int(config.get("materials", 4)), hidden=int(config.get("hidden_channels", 8)))
    genome_size = TreeGenome.model_size() if tree_conditioned else 0
    context_channels = len(ENVIRONMENT_CHANNELS) if bool(config.get("environment_conditioning", tree_conditioned)) else 0
    architecture = model_options(config)
    if not tree_conditioned and any(architecture[key] for key in ("gene_modulation", "steer_style", "state_clamp")):
        raise ValueError("specialists run without gene_modulation, steer_style or state_clamp; add them to the gene model")
    if model_kind == "tree_family":
        model = TreeFamilyNCA3D(
            layout.channels, int(config.get("model_width", 32)), genome_size,
            float(config.get("fire_rate", 0.5)), context_channels, len(TREE_FAMILIES),
            hidden_layers=config.get("hidden_layers"),
            **{key: value for key, value in architecture.items() if key != "gene_modulation"},
        ).to(device)
    else:
        model = NeuralCA3D(
            layout.channels, int(config.get("model_width", 32)), genome_size,
            float(config.get("fire_rate", 0.5)), context_channels,
            hidden_layers=config.get("hidden_layers"),
            **(architecture if tree_conditioned else {"active_blocks": architecture["active_blocks"]}),
        ).to(device)
    config["hidden_layers"] = list(model.hidden_layers)
    config["model_width"] = model.hidden_layers[0]
    initialize_from = config.get("initialize_from_specialist")
    weight_source = config.get("initialize_from_checkpoint")
    if sum(bool(config.get(key)) for key in ("resume", "initialize_from_specialist", "initialize_from_checkpoint")) > 1:
        raise ValueError("choose only one of resume, initialize_from_specialist, or initialize_from_checkpoint")
    if weight_source and not tree_conditioned:
        # A specialist's rule does not depend on the grid size, so a larger-grid
        # specialist can start from a smaller one's weights: same architecture,
        # fresh pool, optimizer and schedule.
        load_checkpoint(weight_source, model, map_location=device, expected_model_kind="tree_specialist")
        LOGGER.info("Initialized specialist weights from %s; starting a fresh pool and optimizer", weight_source)
    elif weight_source:
        initialize_tree_family(weight_source, model, deepen=bool(config.get("deepen_initialization", False)))
        LOGGER.info("Initialized family weights from %s; starting a fresh curriculum and optimizer", weight_source)
    if initialize_from:
        if not tree_conditioned:
            raise ValueError("initialize_from_specialist is only valid for tree-family training")
        source_context_channels = int(config.get("specialist_context_channels", context_channels if tree_gene else 0))
        source_model = NeuralCA3D(
            layout.channels,
            int(config.get("model_width", 32)),
            0,
            float(config.get("fire_rate", 0.5)),
            source_context_channels,
            hidden_layers=model.hidden_layers,
        ).to(device)
        load_checkpoint(
            initialize_from,
            source_model,
            map_location=device,
            expected_model_kind="tree_specialist",
        )
        convert_specialist_to_family(source_model, model)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}.get(str(config.get("optimizer", "adam")).lower())
    if optimizer_class is None:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    optimizer = optimizer_class(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    scheduler = _make_scheduler(optimizer, config.get("scheduler"))
    start, restored = 0, None
    targets_changed = validation_changed = False
    if config.get("resume"):
        restored = load_checkpoint(
            config["resume"],
            model,
            optimizer,
            scheduler,
            map_location=device,
            expected_model_kind=model_kind,
        )
        start = int(restored["step"])
        if focus_weights != (restored.get("config") or {}).get("gene_focus_weights", {}):
            raise ValueError("gene_focus_weights changed; use initialize_from_checkpoint for a fresh pool and optimizer")
        _restore_rng_state(restored.get("rng"))
        validation_changed = (restored.get("config") or {}).get("tree_validation_version") != VALIDATION_SCHEMA_VERSION
        if restored["metadata"]["target_generator_version"] != TREE_TARGET_VERSION:
            targets_changed = True
            config["reset_pool_on_resume"] = True
            LOGGER.info("Rebuilding pools and validation baselines for corrected tree targets; keeping model and optimizer state")
        if phase_two and config.get("family_curriculum") != (restored.get("config") or {}).get("family_curriculum"):
            raise ValueError("use initialize_from_checkpoint to switch Phase 2 curricula instead of resume")
    curriculum_start, curriculum_iterations = start, iterations
    if phase_two:
        if restored:
            saved_config = restored.get("config") or {}
            curriculum_start = int(saved_config.get("family_curriculum_start_step", 0))
            curriculum_iterations = int(saved_config.get("family_curriculum_iterations", saved_config.get("iterations", iterations)))
        config["family_curriculum_start_step"] = curriculum_start
        config["family_curriculum_iterations"] = curriculum_iterations
        curriculum_values(start - curriculum_start, curriculum_iterations, config)
    transition_training = config.get("family_curriculum") in {"transition", "gene_transition"}
    rehearsal_training = transition_training or config.get("family_curriculum") in {"variation", "full"}
    # Dedicated original-base batches (one in four) during variation; off only for ablations.
    base_rehearsal = config.get("base_rehearsal", True)
    if not isinstance(base_rehearsal, bool):
        raise ValueError("base_rehearsal must be true or false")
    if not base_rehearsal and transition_training:
        raise ValueError("base_rehearsal: false is only supported for variation curricula")
    # "changed_voxels" is an ablation: same voxel weighting, no comparison between pair members.
    pair_loss = {"difference": counterfactual_loss, "changed_voxels": changed_voxel_loss}.get(
        config.get("counterfactual_loss_mode", "difference"))
    # "informative" averages the pair loss over pairs whose targets differ; "all" (the
    # published recipe) also counts neutral pairs, which add zeros and dilute it.
    pair_mean = config.get("counterfactual_pair_mean", "all")
    if pair_mean not in {"all", "informative"}:
        raise ValueError("counterfactual_pair_mean must be all or informative")
    if pair_loss is not None and pair_mean == "informative":
        pair_loss = functools.partial(pair_loss, informative_only=True)
    if pair_loss is None:
        raise ValueError("counterfactual_loss_mode must be difference or changed_voxels")
    transition_state = None
    transition_source_steps = config.get("transition_source_steps", 128)
    if rehearsal_training:
        if restored:
            recipe = (restored.get("config") or {}).get("transition_replay")
        else:
            recipe = None
        if recipe is None:
            if source_payload is None and source_path:
                source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
            recipe = replay_recipe(source_payload or {}, config)
            if config.get("family_curriculum") == "full" or (not source_path and not transition_training):
                recipe = replay_recipe({"config": {**config, "family_curriculum": "basics"}}, config)
        config["transition_replay"] = recipe
        tolerance = float(config.setdefault("transition_retention_tolerance", .05))
        if not 0 <= tolerance <= 1:
            raise ValueError("transition_retention_tolerance must be within [0, 1]")
        transition_state = (restored or {}).get("transition_state") or {}
        if targets_changed or validation_changed:
            transition_state.pop("retention", None)
            transition_state.pop("best_rank", None)
            if validation_changed and not targets_changed:
                LOGGER.info("Rebuilding validation baselines for the updated tree validation protocol")
        transition_state.setdefault("cursors", {"transition": 0, "neutral": 0, "variation": 0})
        if transition_training and (isinstance(transition_source_steps, bool) or not isinstance(transition_source_steps, int) or transition_source_steps < 1):
            raise ValueError("transition_source_steps must be a positive integer")
        if transition_training and not 0 <= float(config.get("transition_fresh_fraction", .0625)) <= 1:
            raise ValueError("transition_fresh_fraction must be within [0, 1]")
        if config.get("family_curriculum") == "gene_transition":
            config["gene_transition_validation_version"] = 1
            for key, default in (("transition_validation_steps", 1024), ("transition_validation_source_steps", 512)):
                value = config.setdefault(key, default)
                if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                    raise ValueError(f"{key} must be an integer >= 2")
            live_check_keys = ("gene_transition_validation_version", "transition_validation_steps", "transition_validation_source_steps")
            if restored and any((restored.get("config") or {}).get(key) != config[key] for key in live_check_keys):
                transition_state.pop("best_rank", None)
        if curriculum_values(start - curriculum_start, curriculum_iterations, config)["curriculum_stage"] != "basics":
            if "base_reference" not in transition_state:
                transition_state["base_reference"] = base_reference(restored or source_payload or {}, source_path, model, recipe)
            # A gene checkpoint's snapshot has its own layers; a model deepened from it needs them deepened too.
            transition_state["base_reference"]["model"] = fit_reference(transition_state["base_reference"]["model"], model)
            original_recipe = transition_state["base_reference"]["recipe"]
            for key in ("neutral_genome", "environment"):
                if key in original_recipe:
                    recipe[key] = original_recipe[key]
                else:
                    recipe.pop(key, None)
            recipe["neutral_style_seeds"] = original_recipe.get("neutral_style_seeds", original_recipe["style_seeds"])
    run = create_run_directory(
        str(config.get("run_name", model_kind)), config.get("runs_root", "runs"), resume=config.get("resume"),
    )
    save_config(config, run / "config.yaml")
    run_metadata, started = metadata(seed, model, device), time.perf_counter()
    run_metadata.update({
        "model_kind": model_kind,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "genome_schema_version": TREE_GENOME_VERSION,
        "environment_schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "target_generator_version": TREE_TARGET_VERSION,
        "genome_size": genome_size,
        "context_channels": context_channels,
    })
    write_json(run / "metadata.json", run_metadata)
    records, validation_records, retention_records = [], [], []
    if restored:
        for rows, path in ((records, run / "logs.csv"), (validation_records, run / "metrics" / "persistence_validation.csv"),
                           (retention_records, run / "metrics" / "retention_validation.csv")):
            if path.exists():
                saved = pd.read_csv(path)
                rows.extend(saved[saved["step"] <= start].to_dict("records"))
    accumulation_steps = _gradient_accumulation_steps(config)
    minimum, maximum = _step_range(config.get("rollout_steps"), (8, 16))
    persistence_value = config.get("persistence_steps", config.get("stability_steps", 0))
    persistence_minimum, persistence_maximum = _step_range(persistence_value, (0, 0))
    # Gene-transition options: the batch mix, and growth/persistence horizons after a
    # live edit (by default the ordinary ranges).
    transition_mix = (.25, .5, .5)  # family transitions: every transition batch is a switch
    if config.get("family_curriculum") == "gene_transition":
        transition_mix = _transition_mix(config)
    elif config.get("transition_batch_mix") is not None or config.get("transition_edit_rollout_steps") is not None \
            or config.get("transition_edit_persistence_steps") is not None:
        raise ValueError("transition_batch_mix and transition_edit_* horizons require the gene_transition curriculum")
    # Gene transitions: reseed share of the variation-rehearsal pool (default fresh_fraction).
    variation_fresh_fraction = config.get("transition_variation_fresh_fraction")
    if variation_fresh_fraction is not None:
        if config.get("family_curriculum") != "gene_transition":
            raise ValueError("transition_variation_fresh_fraction requires the gene_transition curriculum")
        variation_fresh_fraction = float(variation_fresh_fraction)
        if not 0 <= variation_fresh_fraction <= 1:
            raise ValueError("transition_variation_fresh_fraction must be within [0, 1]")
    edit_minimum, edit_maximum = _step_range(config.get("transition_edit_rollout_steps"), (minimum, maximum))
    edit_persistence = _step_range(config.get("transition_edit_persistence_steps"), (persistence_minimum, persistence_maximum))
    configured_horizon_limit = config.get("differentiable_step_limit")
    if isinstance(configured_horizon_limit, bool):
        raise ValueError("differentiable_step_limit must be a positive integer")
    differentiable_step_limit = None if configured_horizon_limit is None else int(configured_horizon_limit)
    if tree_conditioned:
        _guard_tree_family_cuda_memory(
            device=device, world_size=size, batch_size=batch,
            rollout_maximum=max(maximum, edit_maximum), persistence_maximum=max(persistence_maximum, edit_persistence[1]),
            differentiable_step_limit=differentiable_step_limit,
        )
    validation_steps = int(config.get("validation_steps", 256 if tree_conditioned else 0))
    validation_every = max(1, int(config.get("validation_every", max(1, iterations))))
    state_limit = float(config.get("state_limit", 4.0))
    seed_stability_weight = float(config.get("seed_stability_weight", 0.))
    seed_stability_steps = config.get("seed_stability_steps", 4)
    if not np.isfinite(seed_stability_weight) or seed_stability_weight < 0:
        raise ValueError("seed_stability_weight must be finite and nonnegative")
    if isinstance(seed_stability_steps, bool) or not isinstance(seed_stability_steps, int) or not 1 <= seed_stability_steps <= 16:
        raise ValueError("seed_stability_steps must be an integer within [1, 16]")
    # The magnitude loss sees only the final growth and persistence states, so a
    # spike in between (or in a fresh seed's first steps) is never penalized.
    state_trajectory_weight = float(config.get("state_trajectory_weight", 0.))
    if not np.isfinite(state_trajectory_weight) or state_trajectory_weight < 0:
        raise ValueError("state_trajectory_weight must be finite and nonnegative")
    # A batch with no living cell gets no gradient through the living mask, and its
    # reseeds die the same way, so a run whose every tree has died never recovers (a
    # specialist once trained 33,000 updates at a frozen loss). Stop it instead.
    dead_batch_patience = config.get("dead_batch_patience", 200)
    if isinstance(dead_batch_patience, bool) or not isinstance(dead_batch_patience, int) or dead_batch_patience < 0:
        raise ValueError("dead_batch_patience must be a nonnegative integer (0 turns the check off)")
    dead_updates = 0
    default_capture_every = max(1, int(maximum) // 12)
    capture_every = max(1, int(config.get("frame_every", default_capture_every)))
    live_preview = bool(config.get("live_preview", False))
    preview_image = None
    if live_preview:
        from ..rendering_3d import projection as preview_image
    pool = None
    configured_pool_size = int(config.get("pool_size", 0))
    if tree_conditioned:
        requested_pool_size = configured_pool_size or max(batch, 2 * len(trained_families) * len(FAMILY_GENE_NAMES))
        pool_size = max(requested_pool_size, batch)
        if phase_two:
            # Keep every family/gene condition represented even with a small batch.
            pool_size = max(pool_size, 2 * len(trained_families) * len(FAMILY_GENE_NAMES))
    else:
        pool_size = max(configured_pool_size, batch) if configured_pool_size else 0
    active_gene_names = FAMILY_GENE_NAMES + ENVIRONMENT_GENE_NAMES if train_light_tropism else FAMILY_GENE_NAMES
    condition_schedule = gene_condition_schedule(trained_families, focus_weights) if focus_weights else None
    if condition_schedule:
        cycle_size = 2 * len(condition_schedule)
        pool_size = ((pool_size + cycle_size - 1) // cycle_size) * cycle_size
    minimum_branch_voxels = int(config.get("minimum_branch_voxels", 1))
    minimum_leaf_voxels = int(config.get("minimum_leaf_voxels", 1))
    if minimum_branch_voxels < 0 or minimum_leaf_voxels < 0:
        raise ValueError("minimum branch and leaf voxel counts must be non-negative")
    if phase_two:
        validate_family_styles(size, config, minimum_branch_voxels, minimum_leaf_voxels, families=trained_families)
    # Base rehearsal replays the input checkpoint's bases: one style for a
    # specialist. Optionally rehearse more fixed styles' bases too. Retention
    # checks keep the original panel, so they stay comparable.
    rehearsal_styles = config.get("base_rehearsal_style_seeds")
    if rehearsal_styles is not None:
        if not rehearsal_training or not base_rehearsal:
            raise ValueError("base_rehearsal_style_seeds requires base rehearsal in a variation or transition curriculum")
        rehearsal_styles = family_style_seeds({"family_style_seeds": rehearsal_styles})
        validate_family_styles(size, {"family_style_seeds": list(rehearsal_styles)}, minimum_branch_voxels,
                               minimum_leaf_voxels, families=trained_families)

    def rehearsal_sampling_options(label: str) -> dict:
        options = replay_sampling_options(recipe, neutral=label == "neutral")
        if label == "neutral" and rehearsal_styles:
            options["style_seeds"] = tuple(dict.fromkeys((*options["style_seeds"], *rehearsal_styles)))
        return options
    if tree_conditioned and (batch % 2 or pool_size % 2):
        raise ValueError("tree-family counterfactual batch_size and pool_size must be even")
    if restored and restored.get("pool") and not bool(config.get("reset_pool_on_resume", False)):
        pool = _restore_pool(restored["pool"])
    # Generate fresh entries only when the saved pool cannot supply this run.
    initialize_pool = pool is None or len(pool.states) < pool_size
    initialized_pool = None
    if tree_conditioned and initialize_pool:
        initial = curriculum_values(start - curriculum_start, curriculum_iterations, config)
        family = sample_counterfactual_family_data(
            pool_size // 2, size, seed,
            genome_span=initial["genome_span"],
            environment_span=initial["environment_span"] if context_channels else 0.0,
            active_gene_names=active_gene_names, families=trained_families,
            condition_ids=([condition_schedule[i % len(condition_schedule)] for i in range(pool_size // 2)]
                           if condition_schedule else None),
            **curriculum_sampling_options(initial, config),
            neutral_genome=TreeGenome.from_dict(recipe.get("neutral_genome", {})) if rehearsal_training else None,
            minimum_branch_voxels=minimum_branch_voxels,
            minimum_leaf_voxels=minimum_leaf_voxels,
        )
        initialized_pool = family_pool(family, size, layout, config, seed)
    elif pool_size and initialize_pool:
        # Specialist pools store a placeholder genome column; the model takes no genome.
        pool_states = seed_state(pool_size, size, layout, dimensions=3, device="cpu")
        initialized_pool = StatePool(pool_states, torch.zeros(pool_size, 1))
    if initialized_pool is not None:
        if pool is None:
            pool = initialized_pool
        else:
            pool.append_from(initialized_pool, len(pool.states))
    if tree_conditioned and any(getattr(pool, name) is None for name in (
        "target_occupancy", "target_materials", "environments",
        "environment_specs", "style_seeds", "condition_ids", "pair_ids",
    )):
        raise ValueError(
            "tree-family checkpoint pool is missing paired target/environment/style data "
            "or counterfactual pair identity data"
        )
    if tree_gene and pool is not None:
        if not bool((pool.genomes[:, :len(TREE_FAMILIES)].argmax(1) == TREE_FAMILIES.index(tree_default.family)).all()):
            raise ValueError("checkpoint pool contains a different tree family; start a fresh gene curriculum")
    replay_pools = {}
    if rehearsal_training:
        # Focus duplicates only main-pool conditions. Original rehearsal stays
        # balanced and retains its own unmodified genes, styles and targets.
        replay_size = max(batch, 2 * len(trained_families) * len(FAMILY_GENE_NAMES)) if focus_weights else pool_size
        for index, label in enumerate(("neutral", "variation") if transition_training else ("neutral",)):
            saved_pool = transition_state.get("pools", {}).get(label)
            if saved_pool and not config.get("reset_pool_on_resume", False):
                replay_pools[label] = _restore_pool(saved_pool)
            if label not in replay_pools or len(replay_pools[label].states) < replay_size:
                data = sample_counterfactual_family_data(
                    replay_size // 2, size, _stream_seed(seed, 7, index),
                    active_gene_names=active_gene_names, families=trained_families,
                    **rehearsal_sampling_options(label),
                    minimum_branch_voxels=minimum_branch_voxels,
                    minimum_leaf_voxels=minimum_leaf_voxels,
                )
                initialized_replay = family_pool(data, size, layout, config, _stream_seed(seed, 8, index))
                if label in replay_pools:
                    replay_pools[label].append_from(initialized_replay, len(replay_pools[label].states))
                else:
                    replay_pools[label] = initialized_replay
        # StatePool updates these tensors in place, including ages and identities.
        transition_state["pools"] = {label: value.state_dict() for label, value in replay_pools.items()}
    specialist_target = specialist_material = specialist_context = specialist_prepared_targets = None
    if tree_specialist:
        occupancy, materials = make_tree_target(tree_default, size, environment_default)
        specialist_target = torch.as_tensor(np.repeat(occupancy[None], batch, 0), device=device)
        specialist_material = torch.as_tensor(np.repeat(materials[None], batch, 0), dtype=torch.long, device=device)
        if context_channels:
            specialist_context = environment_context_batch([environment_default] * batch, size, device=device)
        specialist_prepared_targets = prepare_morphology_targets(specialist_target, specialist_material)
    guard = None
    final_state = final_target = final_materials = None
    best_score, last_validation = float("-inf"), None
    best_rank = (float("-inf"), float("-inf"))
    previous_stage = None
    best_checkpoint = run / "checkpoints" / "best.pt"
    if restored and best_checkpoint.is_file():
        # Read the actual incumbent, which may be newer than the resumed file.
        incumbent = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
        run_options = {
            "run_name", "runs_root", "iterations", "resume", "initialize_from_checkpoint",
            "initialize_from_specialist", "reset_pool_on_resume", "dashboard_run_name",
        }
        old_settings = {key: value for key, value in (incumbent.get("config") or {}).items() if key not in run_options}
        new_settings = {key: value for key, value in config.items() if key not in run_options}
        old_validation = incumbent.get("validation") or {}
        old_targets = incumbent["metadata"]["target_generator_version"] != TREE_TARGET_VERSION
        old_protocol = (incumbent.get("config") or {}).get("tree_validation_version") != VALIDATION_SCHEMA_VERSION
        old_live_checks = config.get("family_curriculum") == "gene_transition" and (
            any((incumbent.get("config") or {}).get(key) != config[key] for key in live_check_keys)
            or not (old_validation.get("live_transition") or {}).get("accepted", False))
        # Scores without the same original-growth baseline are not comparable.
        comparable = not (old_targets or old_protocol or old_live_checks) and (not rehearsal_training or old_validation.get("curriculum_stage") == "basics" or (
            (incumbent.get("transition_state") or {}).get("retention") == transition_state.get("retention")
            and "retention" in old_validation))
        if old_targets or old_protocol or old_live_checks or (rehearsal_training and validation_steps > 0 and "retention" not in old_validation and curriculum_values(
            start - curriculum_start, curriculum_iterations, config,
        )["curriculum_stage"] != "basics"):
            # A legacy best may already have forgotten the base. Preserve it for
            # manual inspection without advertising it as a guarded best.
            reason = "targets" if old_targets else "live_session" if old_live_checks else "retention" if "retention" not in old_validation else "validation"
            backup = best_checkpoint.with_name(f"best_before_{reason}_{incumbent['step']}_{time.time_ns()}.pt")
            best_checkpoint.rename(backup)
            if old_live_checks:
                transition_state.pop("best_rank", None)
            LOGGER.info("Preserved unchecked best checkpoint as %s", backup)
        if old_settings == new_settings and old_validation and comparable:
            last_validation = incumbent["validation"]
            best_score = float(last_validation.get("best_worst_genome_persistence_score", float("-inf")))
            saved_report = last_validation.get("persistence_report")
            best_rank = transition_rank(saved_report) if saved_report else (best_score, 0.)
            previous_stage = last_validation.get("curriculum_stage")
            if rehearsal_training and (incumbent.get("transition_state") or {}).get("best_rank") is not None:
                transition_state["best_rank"] = incumbent["transition_state"]["best_rank"]
        del incumbent
    if rehearsal_training and transition_state.get("best_rank") is not None:
        best_score = transition_state["best_rank"][0]
        previous_stage = curriculum_values(start - curriculum_start, curriculum_iterations, config)["curriculum_stage"]
    pair_cursor = (start * accumulation_steps * max(1, batch // 2)) if tree_conditioned else 0

    def replacement_sampling_options(batch_kind: str, curriculum: dict) -> dict:
        if batch_kind in replay_pools:
            return rehearsal_sampling_options(batch_kind)
        options = {"genome_span": curriculum["genome_span"],
                   "environment_span": curriculum["environment_span"] if context_channels else 0.0,
                   **curriculum_sampling_options(curriculum, config)}
        if rehearsal_training:
            options["neutral_genome"] = TreeGenome.from_dict(recipe.get("neutral_genome", {}))
        return options

    def replacement_request(conditions: list[int], micro_step: int, options: dict) -> dict:
        return dict(
            pair_count=len(conditions), size=size, seed=_stream_seed(seed, 3, micro_step),
            active_gene_names=active_gene_names, families=trained_families, **options,
            condition_ids=conditions, minimum_branch_voxels=minimum_branch_voxels,
            minimum_leaf_voxels=minimum_leaf_voxels, device="cpu",
        )

    def predicted_replacement(micro_step: int, current_pool, current_indices) -> dict | None:
        """The replacement request update ``micro_step`` will make if no pair has died.

        Mirrors the batch choice and _paired_pool_actions without drawing random
        numbers; the update compares its actual request before using the result.
        """
        if transition_training or micro_step >= (start + iterations) * accumulation_steps:
            return None
        expected = batch * max(0.0, min(1.0, float(config.get("fresh_fraction", 0.25)))) / 2
        if expected % 1 or not expected:
            return None  # the fresh pair count would depend on a random draw
        curriculum = curriculum_values(micro_step // accumulation_steps - curriculum_start, curriculum_iterations, config)
        rehearsal = rehearsal_training and curriculum.get("curriculum_stage") != "basics"
        batch_kind = "neutral" if rehearsal and base_rehearsal and micro_step % 4 == 0 else "transition"
        next_pool = replay_pools.get(batch_kind, pool)
        if next_pool is None:
            return None
        cursor = transition_state["cursors"][batch_kind] if rehearsal_training else pair_cursor
        indices = next_pool.stratified_pair_indices(batch, cursor)
        visits = next_pool.refresh_visits[indices]
        if next_pool is current_pool and current_indices is not None:
            visits = visits + torch.isin(indices, current_indices)  # this update's commit
        oldest = torch.argsort(visits.view(-1, 2).amin(1), descending=True, stable=True)[:min(batch // 2, int(expected))]
        conditions = next_pool.condition_ids[indices][::2][oldest.sort().values].tolist()
        return replacement_request(conditions, micro_step, replacement_sampling_options(batch_kind, curriculum))

    prefetch = _ReplacementPrefetch() if tree_conditioned else None
    for micro_step in range(start * accumulation_steps, (start + iterations) * accumulation_steps):
        step = micro_step // accumulation_steps
        accumulation_index = micro_step % accumulation_steps
        optimizer_update = accumulation_index == accumulation_steps - 1
        if accumulation_index == 0:
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            accumulated_components: dict[str, torch.Tensor] = {}
        curriculum = curriculum_values(step - curriculum_start, curriculum_iterations, config) if tree_conditioned else {}
        current_stage = curriculum.get("curriculum_stage")
        if current_stage != previous_stage:
            LOGGER.info("Phase 2 curriculum: %s", current_stage)
            # Scores on neutral families and on varied genomes are not comparable.
            best_score, last_validation = float("-inf"), None
            best_rank = (float("-inf"), float("-inf"))
            previous_stage = current_stage
        rehearsal_active = rehearsal_training and current_stage != "basics"
        if rehearsal_active and "base_reference" not in transition_state:
            # Full curriculum: protect the basics just learned, before any
            # variation update. The snapshot travels with later checkpoints.
            transition_state["base_reference"] = base_reference({}, None, model, recipe)
            transition_state["base_reference"].update(checkpoint=str(run / "checkpoints/basic_families.pt"), step=step)
        if rehearsal_active and validation_steps > 0 and guard is None:
            retention_cases = retention_panel(recipe if transition_training else {**recipe, "genome_span": 0.}, trained_families, config)
            retention_options = dict(
                layout=layout, world_size=size, steps=validation_steps,
                recovery_steps=int(config.get("validation_recovery_steps", 64)),
                seed_size=int(config.get("seed_size", 1)), device=device,
                criteria=ValidationCriteria(
                    min_steps=int(config.get("validation_min_steps", 256)),
                    min_recovery_steps=int(config.get("validation_min_recovery_steps", 64)), state_limit=state_limit,
                ),
            )
            retention_settings = {
                "target_generator_version": TREE_TARGET_VERSION,
                "panel": [case.to_dict() for case in retention_cases],
                **{key: value for key, value in retention_options.items() if key not in {"layout", "device", "criteria"}},
                "criteria": retention_options["criteria"].to_dict(), "tolerance": tolerance,
                "survival": survival_settings(validation_steps),
            }
            if config.get("retain_initialized_base", False):
                retention_settings["retain_initialized_base"] = True
            guard = transition_state.get("retention")
            if guard is not None and "survival" not in guard["settings"]:
                retention_settings.pop("survival")  # Saved before seed survival was measured.
            if guard is not None and guard["settings"] != retention_settings:
                raise ValueError("retention validation settings changed; use initialize_from_checkpoint for a new baseline")
            survival_options = dict(layout=layout, world_size=size, seed_size=int(config.get("seed_size", 1)), device=device)

            def measure_retention(cases, **kwargs):
                metrics = retention_metrics(validate_panel(model, cases, **retention_options, **kwargs))
                # Seed death follows the fire sequence more than the genome, so the
                # base trees detect it; gene variants would multiply the cost.
                bases = [case for case in cases if case.category == "neutral"]
                if "survival" in retention_settings and bases:
                    for group, value in survival_metrics(model, bases, **survival_options, **retention_settings["survival"]).items():
                        metrics[group]["survival"] = value
                return metrics
            if guard is None:
                LOGGER.info("Measuring original growth before variation/edit training (%d retention cases)", len(retention_cases))
                baseline = {}
                initialized_baseline = {}
                neutral_cases = tuple(case for case in retention_cases if case.category == "neutral")
                if config.get("retain_initialized_base", False):
                    LOGGER.info("Measuring base shape at initialization to protect fine-tuning gains")
                    initialized_baseline = measure_retention(neutral_cases)
                varied_cases = tuple(case for case in retention_cases if case.category == "variation")
                if varied_cases:
                    baseline.update(measure_retention(varied_cases))
                current_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
                try:
                    model.load_state_dict(transition_state["base_reference"]["model"])
                    baseline.update(measure_retention(
                        neutral_cases,
                        on_trial=lambda completed, total, trial: LOGGER.info("retention baseline case=%d/%d", completed, total),
                    ))
                finally:
                    model.load_state_dict(current_weights)
                guard = {"settings": retention_settings, "baseline": baseline,
                         "base_checkpoint": transition_state["base_reference"]["checkpoint"],
                         "base_step": transition_state["base_reference"]["step"]}
                if initialized_baseline:
                    guard["initialized_baseline"] = initialized_baseline
                    for group, metrics in initialized_baseline.items():
                        for metric in ("target_iou", "material_accuracy", "late_drift", "survival"):
                            if metric not in metrics:
                                continue
                            stricter = min if metric == "late_drift" else max
                            baseline[group][metric] = stricter(baseline[group][metric], metrics[metric])
                if not restored and source_payload:
                    inherit_retention(guard, source_payload, source_path)
                transition_state["retention"] = guard
            write_json(run / "metrics" / "retention_baseline.json", guard)
        context = None
        batch_kind = "transition"
        neutral_cut, variation_cut, hold_cut = transition_mix
        if transition_training:
            choice = random.random()
            batch_kind = "neutral" if choice < neutral_cut else "variation" if choice < variation_cut else "transition"
        elif rehearsal_active and base_rehearsal and micro_step % 4 == 0:
            batch_kind = "neutral"
        transition_batch = transition_training and batch_kind == "transition"
        # Gene edits share a pool with holds: continue the edited state before
        # asking it to switch again. Base/ordinary variation pools stay separate.
        transition_edit = transition_batch and (current_stage != "gene_transition" or choice >= hold_cut)
        active_pool = replay_pools.get(batch_kind, pool)
        sampling_options = replacement_sampling_options(batch_kind, curriculum) if tree_conditioned else {}
        # The pool, its bookkeeping and new targets live on the CPU: sample, reseed and
        # replace there, then copy what the rollout reads to the device in one copy per
        # dtype (_batch_to_device). Every host-device copy waits for the GPU.
        if active_pool and tree_conditioned:
            cursor = transition_state["cursors"][batch_kind] if rehearsal_training else pair_cursor
            pool_batch = active_pool.sample_stratified_pairs(batch, cursor, "cpu", include_environments=bool(context_channels))
            if rehearsal_training:
                transition_state["cursors"][batch_kind] += batch // 2
            else:
                pair_cursor += batch // 2
        else:
            pool_batch = active_pool.sample(batch, torch.Generator().manual_seed(_stream_seed(seed, 1, micro_step)), "cpu") if active_pool else None
            if pool_batch:
                pool_batch = _batch_to_device(pool_batch, device)
        if pool_batch:
            state = pool_batch.states
            if tree_conditioned:
                if any(value is None for value in (
                    pool_batch.target_occupancy, pool_batch.target_materials,
                    pool_batch.style_seeds,
                )) or (context_channels and pool_batch.environments is None):
                    raise ValueError("tree-family pool batch lost its paired identity")
                genomes = pool_batch.genomes
                target = pool_batch.target_occupancy
                material = pool_batch.target_materials
                context = pool_batch.environments if context_channels else None
            else:
                genomes = None
                target, material, context = specialist_target, specialist_material, specialist_context
            fresh_fraction = max(0.0, min(1.0, float(config.get("fresh_fraction", 0.25))))
            if transition_batch and current_stage == "gene_transition":
                fresh_fraction = float(config.get("transition_fresh_fraction", .0625))
            elif batch_kind == "variation" and current_stage == "gene_transition" and variation_fresh_fraction is not None:
                # Older varied trees: practise holding a grown shape, not only growing it.
                fresh_fraction = variation_fresh_fraction
            damage_fraction, damage_age = float(config.get("damage_probability", 0)), int(config.get("damage_min_age", maximum))
            seed_noise = float(config.get("seed_noise", 0))
            if tree_conditioned:
                expected_fresh_pairs = batch * fresh_fraction / 2
                fresh_pairs = int(expected_fresh_pairs) + int(random.random() < expected_fresh_pairs % 1)
                # Exact on the CPU (maxima, integer ages); damage ranks float errors on the
                # device below, as before.
                reseed, _ = _paired_pool_actions(
                    state, target, pool_batch.ages, fresh_pairs, 0.0, damage_age,
                    refresh_visits=pool_batch.refresh_visits,
                )
                reseed_pairs = set((reseed[::2] // 2).tolist())
                if transition_batch and current_stage == "gene_transition":
                    # Upgrade legacy neutral pairs on their next visit, keeping
                    # correctly labeled evolved states in every other slot.
                    identical = (genomes[::2] == genomes[1::2]).all(1)
                    noops = torch.nonzero(identical.repeat_interleave(2), as_tuple=False).flatten()
                    reseed = torch.unique(torch.cat((reseed, noops)))
            else:
                expected_fresh = batch * fresh_fraction
                fresh = int(expected_fresh) + int(random.random() < expected_fresh % 1)
                reseed, damage = _pool_actions(state, target, pool_batch.ages, fresh, damage_fraction, damage_age)
            if len(reseed):
                fresh_count = len(reseed) // 2 if tree_conditioned else len(reseed)
                fresh_states = seed_state(
                    fresh_count, size, layout, dimensions=3,
                    seed_size=int(config.get("seed_size", 1)), noise=seed_noise,
                    random_seed=_stream_seed(seed, 2, micro_step),
                    # Seed noise comes from the device's generator; a plain seed is the same anywhere.
                    device=device if seed_noise or not tree_conditioned else "cpu",
                )
                if tree_conditioned:
                    fresh_states = fresh_states.repeat_interleave(2, 0).to(state.device)
                state[reseed] = fresh_states
                pool_batch.ages[reseed.to(pool_batch.ages.device)] = 0
                if tree_conditioned:
                    if pool_batch.condition_ids is None or pool_batch.pair_ids is None:
                        raise ValueError("tree-family counterfactual metadata is missing")
                    replacement_conditions = pool_batch.condition_ids[reseed][::2].tolist()
                    replacement = prefetch.take(replacement_request(replacement_conditions, micro_step, sampling_options))
                    genomes[reseed] = replacement.model_genomes
                    target[reseed] = replacement.target_occupancy
                    material[reseed] = replacement.target_materials
                    pool_batch.target_distances[reseed] = replacement.target_distances
                    if context is not None:
                        context[reseed] = replacement.environments
                    pool_batch.style_seeds[reseed] = replacement.style_seeds
                    if pool_batch.environment_specs is not None:
                        pool_batch.environment_specs[reseed] = replacement.environment_vectors
                    active_pool.replace_entries(
                        pool_batch.indices[reseed], states=fresh_states, genomes=replacement.model_genomes,
                        target_occupancy=replacement.target_occupancy,
                        target_materials=replacement.target_materials,
                        environments=replacement.environments,
                        environment_specs=replacement.environment_vectors,
                        style_seeds=replacement.style_seeds,
                        condition_ids=pool_batch.condition_ids[reseed],
                        pair_ids=pool_batch.pair_ids[reseed],
                        target_distances=replacement.target_distances,
                    )
            if tree_conditioned:
                pool_batch = _batch_to_device(pool_batch, device)
                state, genomes = pool_batch.states, pool_batch.genomes
                target, material = pool_batch.target_occupancy, pool_batch.target_materials
                context = pool_batch.environments if context_channels else None
                damage = state.new_empty(0, dtype=torch.long)
                if damage_fraction > 0:
                    # Reseeded pairs are excluded, so the other entries' errors are as sampled.
                    damage = _paired_damage(state, target, pool_batch.ages, reseed_pairs, damage_fraction, damage_age)
                    damage = damage[~torch.isin(damage, reseed.to(damage.device))]
            if len(damage):
                from ..damage import damage_3d
                groups = damage.view(-1, 2).tolist() if tree_conditioned else [[index] for index in damage.tolist()]
                for indices in groups:
                    original = state[indices]
                    damaged, _ = damage_3d(
                        original,
                        random.choice(config.get("damage_severities", [0.1, 0.25, 0.5])),
                        random.choice(config.get("damage_types", ["sphere", "cuboid", "top"])),
                        _stream_seed(seed, 4, micro_step, indices[0]),
                        # "organism" sizes damage to the tree; "world" (the default) to the grid.
                        scale=config.get("damage_scale", "world"),
                    )
                    state[indices] = _keep_viable_damage(original, damaged, paired=tree_conditioned)
        else:
            state = seed_state(batch, size, layout, dimensions=3, seed_size=int(config.get("seed_size", 1)), noise=float(config.get("seed_noise", 0)), random_seed=_stream_seed(seed, 2, micro_step), device=device)
            if tree_conditioned:
                raise RuntimeError("tree-family training requires its paired state pool")
            genomes = None
            target, material, context = specialist_target, specialist_material, specialist_context
        gene_edit = transition_edit and current_stage == "gene_transition"
        steps, persistence_steps = _training_horizons(
            (edit_minimum, edit_maximum) if gene_edit else (minimum, maximum),
            edit_persistence if gene_edit else (persistence_minimum, persistence_maximum), differentiable_step_limit,
        )
        basic_batch = (current_stage == "basics" or (current_stage == "transition" and transition_batch)
                       or (rehearsal_active and (batch_kind == "neutral" or
                           (batch_kind == "variation" and not recipe["genome_span"]))))
        if basic_batch:
            # Neutral pairs start identically and share fire masks and damage.
            # Grow each once, then restore both pool slots after the update.
            state, genomes = state[::2], genomes[::2]
            target, material = target[::2], material[::2]
            context = context[::2] if context is not None else None
        paired_rollout = tree_conditioned and not basic_batch
        distance = pool_batch.target_distances if tree_conditioned else None
        if basic_batch:
            distance = distance[::2]
        # Gene destinations are the paired neighbors, so edited states can be
        # remapped into matching pool slots without changing any target identity.
        transition_source = None
        neighbor = None
        if transition_batch:
            transition_source, source_ages = _mature_transition_sources(
                model, state, genomes, context,
                pool_batch.ages[::2] if basic_batch else pool_batch.ages, transition_source_steps,
                shared_fire_pairs=paired_rollout,
            )
            pool_batch.ages = source_ages.repeat_interleave(2) if basic_batch else source_ages
            state = transition_source.detach()
            if current_stage == "gene_transition" and transition_edit:
                # A paired neighbor differs in one gene only. Reuse its prepared
                # target to teach both edit directions without rebuilding targets.
                neighbor = torch.arange(len(state), device=device) ^ 1
                genomes, target, material, distance = (
                    value[neighbor] for value in (genomes, target, material, distance)
                )
            elif current_stage == "transition":
                destination = sample_transition_destinations(
                    genomes, pool_batch.style_seeds[::2], size, _stream_seed(seed, 5, micro_step),
                    minimum_branch_voxels=minimum_branch_voxels,
                    minimum_leaf_voxels=minimum_leaf_voxels,
                )
                genomes = destination.model_genomes
                target, material, distance = destination.target_occupancy, destination.target_materials, destination.target_distances
        prepared_targets = specialist_prepared_targets or prepare_morphology_targets(
            target.to(state), material, distance=distance,
        )
        preview_started = time.perf_counter() if preview_image and optimizer_update and (step + 1) % 10 == 0 else None
        trajectory = StateTrajectoryPenalty(state_limit) if state_trajectory_weight else None
        final_state, _ = rollout(
            model, state, steps, genomes, context=context, shared_fire_pairs=paired_rollout, observe=trajectory,
        )
        loss, components = morphology_loss(
            final_state, target, material, layout, config.get("loss_weights"), state_limit=state_limit,
            prepared_targets=prepared_targets,
        )
        if tree_conditioned and not basic_batch:
            components["counterfactual"] = pair_loss(final_state, target, layout, material)
            loss = loss + float(config.get("counterfactual_weight", 1.0)) * components["counterfactual"]
        committed_state = final_state
        if persistence_steps:
            committed_state, _ = rollout(
                model, final_state, persistence_steps, genomes, context=context, shared_fire_pairs=paired_rollout,
                observe=trajectory,
            )
            persistence_loss, persistence_components = morphology_loss(
                committed_state, target, material, layout, config.get("loss_weights"), state_limit=state_limit,
                prepared_targets=prepared_targets,
            )
            components["persistence"] = persistence_loss
            components.update({f"persistence_{name}": value for name, value in persistence_components.items()})
            loss = loss + float(config.get("persistence_weight", 1.0)) * persistence_loss
            if tree_conditioned and not basic_batch:
                persistence_counterfactual = pair_loss(committed_state, target, layout, material)
                components["persistence_counterfactual"] = persistence_counterfactual
                loss = loss + float(config.get("persistence_weight", 1.0)) * float(
                    config.get("counterfactual_weight", 1.0)
                ) * persistence_counterfactual
        if trajectory is not None and trajectory.steps:
            components["state_trajectory"] = trajectory.value()
            loss = loss + state_trajectory_weight * components["state_trajectory"]
        if seed_stability_weight:
            # One current pair (or one neutral/specialist) keeps this independent
            # of pool age and cheap. No early target-shape supervision or pool writes.
            count = 2 if paired_rollout else 1
            fresh = seed_state(
                1, size, layout, dimensions=3, seed_size=int(config.get("seed_size", 1)),
                noise=float(config.get("seed_noise", 0)), random_seed=_stream_seed(seed, 6, micro_step), device=device,
            ).repeat_interleave(count, 0)
            components["seed_stability"] = seed_stability_loss(
                model, fresh, seed_stability_steps, layout,
                genomes[:count] if genomes is not None else None, context[:count] if context is not None else None,
                state_limit=state_limit, shared_fire_pairs=paired_rollout,
            )
            loss = loss + seed_stability_weight * components["seed_stability"]
        if rehearsal_active:
            # new_full fills on the device; new_tensor would copy from the host and wait for the GPU.
            components["transition_fraction"] = loss.new_full((), float(transition_edit))
            components["transition_hold_fraction"] = loss.new_full((), float(transition_batch and not transition_edit))
            components["neutral_rehearsal_fraction"] = loss.new_full((), float(batch_kind == "neutral"))
            components["variation_rehearsal_fraction"] = loss.new_full((), float(batch_kind == "variation"))
        if preview_started is not None:
            total_steps = steps + persistence_steps
            write_live_preview(
                run / "visualizations" / "live.png", preview_image(committed_state[:1]),
                phase="training", iteration=step + 1, step=total_steps, total_steps=total_steps,
                steps_per_second=steps_per_second(total_steps, preview_started),
            )
        (loss / accumulation_steps).backward()
        if prefetch is not None:
            # Build the next update's new targets on the CPU while the GPU runs this one.
            prefetch.submit(predicted_replacement(micro_step + 1, active_pool, pool_batch.indices if pool_batch else None))
        accumulated_loss = accumulated_loss + loss.detach()
        for name, value in components.items():
            accumulated_components[name] = accumulated_components.get(name, 0.0) + value.detach()
        if optimizer_update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("gradient_clip", 1.0)))
        # Checked once the backward is queued, so the GPU never waits for this read;
        # weights and optimizer state are still those before the update.
        if not torch.isfinite(loss):
            save_checkpoint(run / "checkpoints" / "nan.pt", model, optimizer, step=step, config=config)
            raise FloatingPointError(f"non-finite training loss at step {step}")
        if optimizer_update:
            optimizer.step()
            if scheduler:
                scheduler.step()
        if pool and pool_batch:
            preserve_source = transition_batch and current_stage == "transition"
            pool_state = transition_source if preserve_source else committed_state
            if neighbor is not None:
                pool_state = pool_state[neighbor]
                pool_batch.ages = pool_batch.ages[torch.arange(len(pool_batch.ages)) ^ 1]
            pool_state = pool_state.detach().repeat_interleave(2, 0) if basic_batch else pool_state
            active_pool.commit(pool_batch, pool_state, 0 if preserve_source else steps + persistence_steps)
        final_state = committed_state
        final_target, final_materials = target, material
        if not optimizer_update:
            continue
        # One transfer per optimizer update instead of one per loss component (and the
        # dead-batch check rides along).
        values = torch.stack([accumulated_loss, *accumulated_components.values()]) / accumulation_steps
        living = (committed_state[:, layout.occupancy].detach().amax() > 0.1).to(values.dtype)
        *reported, any_alive = torch.cat([values, living[None]]).cpu().tolist()
        dead_updates = 0 if any_alive else dead_updates + 1
        curriculum_record = curriculum
        records.append({
            "step": step + 1,
            "loss": reported[0],
            **curriculum_record,
            **dict(zip(accumulated_components, reported[1:])),
        })
        LOGGER.info("step=%d loss=%.6f", step + 1, reported[0])
        if dead_batch_patience and dead_updates >= dead_batch_patience:
            _write_metrics(run / "logs.csv", records)
            _write_metrics(run / "metrics" / "per_step.csv", records)
            raise RuntimeError(
                f"every tree in the batch has been dead for {dead_updates} updates (step {step + 1}): a dead batch "
                "gets no gradient and its reseeds die the same way, so the run is stopped. Retrain with another "
                "seed, or set dead_batch_patience: 0 to keep going."
            )
        if (step + 1) % validation_every == 0 or step + 1 == start + iterations:
            # Make loss terms available while running, including if validation
            # or a later training update fails. Keep live readers off partial CSVs.
            _write_metrics(run / "logs.csv", records)
            _write_metrics(run / "metrics" / "per_step.csv", records)
        if (step + 1) % validation_every == 0:
            # Recovery must not depend on improving the best validation score
            # or on finishing the run (or its potentially lengthy validation).
            save_checkpoint(
                run / "checkpoints" / "latest.pt", model, optimizer, step=step + 1,
                scheduler=scheduler, config=config, pool=pool, transition_state=transition_state,
                genomes=({"schema_version": TREE_GENOME_VERSION, "default": tree_default.to_dict()} if tree_conditioned else None),
            )
        basics_complete = current_stage == "basics" and (
            step + 1 == start + iterations or curriculum_values(step + 1 - curriculum_start, curriculum_iterations, config)["curriculum_stage"] != "basics"
        )
        should_validate = validation_steps > 0 and ((step + 1) % validation_every == 0 or step + 1 == start + iterations or basics_complete)
        if should_validate:
            fire_seeds = tuple(map(int, config.get("validation_fire_seeds", [seed + 100_000, seed + 100_001])))
            environment_values = config.get("validation_environment_specs")
            environments = (
                tuple(EnvironmentSpec.from_dict(value) for value in environment_values)
                if environment_values is not None else
                ((environment_default,) if tree_specialist else None)
            )
            if not context_channels:
                environments = (environment_default,)
            if phase_two:
                environments = (EnvironmentSpec(),)
            if current_stage in {"transition", "gene_transition"}:
                panel_builder = build_gene_transition_panel if current_stage == "gene_transition" else build_transition_panel
                panel = panel_builder(
                    style_seeds=family_style_seeds(config), fire_seeds=fire_seeds,
                    source_steps=transition_source_steps,
                )
            elif current_stage == "basics":
                panel = tuple(
                    ValidationCase(
                        f"basic-{family}-s{style}-f{fire_seed}", "basic_family",
                        TreeGenome(family=family, style_seed=style), EnvironmentSpec(), fire_seed,
                    )
                    for family in TREE_FAMILIES
                    for style in family_style_seeds(config)
                    for fire_seed in fire_seeds
                )
            elif tree_specialist:
                panel = build_candidate_panel(
                    tree_default, seed=int(config.get("validation_seed", seed + 100_000)),
                    fire_seeds=fire_seeds, environments=environments,
                )
            else:
                archived_values = config.get("validation_archived_genomes", [])
                panel = build_validation_panel(
                    seed=int(config.get("validation_seed", seed + 100_000)),
                    boundary_genes=config.get("validation_boundary_genes", ["height", "canopy_spread"]),
                    random_count=int(config.get("validation_random_count", 2)),
                    interpolation_steps=int(config.get("validation_interpolation_steps", 2)),
                    mutation_count=int(config.get("validation_mutation_count", 2)),
                    mutation_strength=float(config.get("validation_mutation_strength", 0.15)),
                    archived=tuple(TreeGenome.from_dict(value) for value in archived_values),
                    fire_seeds=fire_seeds, environments=environments,
                )
                if phase_two:
                    panel = tuple(
                        ValidationCase(case.case_id, case.category, case.genome.with_values({"light_tropism": 0.0}), case.environment, case.fire_seed)
                        for case in panel
                    )
            if tree_gene:
                panel = tuple(case for case in panel if case.genome.family == tree_default.family)
            if phase_two and current_stage == "variation":
                panel += tuple(case for case in build_gene_response_panel(
                    style_seeds=family_style_seeds(config), fire_seeds=fire_seeds,
                ) if not tree_gene or case.genome.family == tree_default.family)
            criteria = ValidationCriteria(
                min_steps=int(config.get("validation_min_steps", 256)),
                min_recovery_steps=int(config.get("validation_min_recovery_steps", 64)),
                state_limit=state_limit,
            )
            report = validate_panel(
                model, panel, layout=layout, world_size=size, steps=validation_steps,
                recovery_steps=int(config.get("validation_recovery_steps", 64)),
                seed_size=int(config.get("seed_size", 1)), device=device, criteria=criteria,
                aggregation=str(config.get("validation_aggregation", "worst")),
                low_percentile=float(config.get("validation_low_percentile", 0.1)),
                on_trial=lambda completed, total, trial: LOGGER.info(
                    "validation progress step=%d case=%d/%d percent=%.1f latest_score=%.6f",
                    step + 1, completed, total, completed * 100 / total, trial.score,
                ) if completed == 1 or completed == total or completed % max(1, total // 20) == 0 else None,
            )
            worst_score = report.score
            genome_scores = {trial.case.case_id: trial.score for trial in report.trials}
            last_validation = {
                "step": step + 1,
                "curriculum_stage": current_stage,
                "validation_steps": validation_steps,
                "validation_panel": [case.to_dict() for case in panel],
                "persistence_report": report.to_dict(),
                "worst_genome_persistence_score": report.worst_score,
                "low_percentile_persistence_score": report.low_percentile_score,
                "per_genome": genome_scores,
            }
            detailed_validation_rows = [
                {
                    "step": step + 1,
                    "curriculum_stage": current_stage,
                    "case": trial.case.case_id,
                    "target_generator_version": TREE_TARGET_VERSION,
                    "validation_schema_version": VALIDATION_SCHEMA_VERSION,
                    "category": trial.case.category,
                    "family": trial.case.genome.family,
                    "style_seed": trial.case.genome.style_seed,
                    "genome": json.dumps(trial.case.genome.to_dict(), sort_keys=True),
                    **({"source_family": trial.case.source_genome.family,
                        "source_genome": json.dumps(trial.case.source_genome.to_dict(), sort_keys=True),
                        "source_steps": trial.case.source_steps} if trial.case.source_genome is not None else {}),
                    **({"comparison_genome": json.dumps(trial.case.comparison_genome.to_dict(), sort_keys=True)}
                       if trial.case.comparison_genome is not None else {}),
                    "environment": json.dumps(trial.case.environment.to_dict(), sort_keys=True),
                    "fire_seed": trial.case.fire_seed,
                    "validation_steps": trial.steps,
                    "recovery_steps": trial.recovery_steps,
                    "validated": trial.validated,
                    "accepted": trial.accepted,
                    "persistence_score": trial.score,
                    "worst_genome_persistence_score": report.worst_score,
                    "low_percentile_persistence_score": report.low_percentile_score,
                    "failure_reasons": ";".join(trial.failure_reasons),
                    **{f"metric_{name}": value for name, value in trial.metrics.items()},
                    **{f"descriptor_{name}": value for name, value in trial.descriptors.items()},
                }
                for trial in report.trials
            ]
            validation_records.extend(detailed_validation_rows)
            if validation_records:
                _write_metrics(run / "metrics" / "persistence_validation.csv", validation_records)
            rank = transition_rank(report)
            promote = rank > best_rank
            if rehearsal_active:
                LOGGER.info("Checking original growth retention step=%d", step + 1)
                retained = measure_retention(
                    retention_cases,
                    on_trial=lambda completed, total, trial: LOGGER.info(
                        "retention validation step=%d case=%d/%d", step + 1, completed, total,
                    ),
                )
                failures = retention_failures(guard["baseline"], retained, tolerance)
                promote = not failures and rank > tuple(transition_state.get("best_rank", [-1., -1.]))
                last_validation["retention"] = {
                    "eligible": not failures, "failure_reasons": failures,
                    "metrics": retained, "tolerance": tolerance, "transition_rank": list(rank),
                }
                retention_records.extend(
                    {"step": step + 1, "group": group, **metrics,
                     "eligible": not failures, "failure_reasons": ";".join(failures)}
                    for group, metrics in retained.items()
                )
                _write_metrics(run / "metrics" / "retention_validation.csv", retention_records)
                if failures:
                    LOGGER.info("Keeping previous best checkpoint: %s", "; ".join(failures))
            if promote and current_stage == "gene_transition":
                LOGGER.info("Checking long live-edit sessions before checkpoint promotion step=%d", step + 1)
                base_genome = TreeGenome.from_dict(recipe.get("neutral_genome", {}))
                styles = tuple(dict.fromkeys([*recipe.get("neutral_style_seeds", []), family_style_seeds(config)[0]]))
                bases = [TreeGenome(family=family, genes=base_genome.genes, style_seed=style)
                         for family in trained_families for style in styles]
                live_report = validate_gene_transition_sessions(
                    model, bases, layout=layout, world_size=size, fire_seeds=fire_seeds,
                    environment=EnvironmentSpec.from_dict(recipe.get("environment", {})),
                    source_steps=config["transition_validation_source_steps"],
                    steps=config["transition_validation_steps"], seed_size=int(config.get("seed_size", 1)),
                    device=device, criteria=criteria,
                )
                last_validation["live_transition"] = live_report
                write_json(run / "metrics" / f"live_transition_{step + 1}.json", live_report)
                promote = live_report["accepted"]
                LOGGER.info("Long live-edit sessions step=%d accepted=%s", step + 1, promote)
            if promote:
                if rehearsal_active:
                    transition_state["best_rank"] = list(rank)
                best_score = worst_score
                best_rank = rank
                best_validation = {**last_validation, "best_worst_genome_persistence_score": best_score}
                save_checkpoint(
                    run / "checkpoints" / "best.pt", model, optimizer, step=step + 1,
                    scheduler=scheduler, config=config, pool=pool, transition_state=transition_state,
                    genomes=({"schema_version": TREE_GENOME_VERSION, "default": tree_default.to_dict()} if tree_conditioned else None),
                    validation=best_validation,
                )
            LOGGER.info("validation step=%d worst_genome_persistence=%.6f", step + 1, worst_score)
        if basics_complete:
            save_checkpoint(
                run / "checkpoints" / "basic_families.pt", model, optimizer, step=step + 1,
                scheduler=scheduler, config=config, pool=pool, transition_state=transition_state, validation=last_validation,
                genomes={"schema_version": TREE_GENOME_VERSION, "default": tree_default.to_dict()},
            )
    checkpoint = run / "checkpoints" / "latest.pt"
    saved_best_score = best_score if np.isfinite(best_score) else None
    validation_summary = ({**last_validation, "best_worst_genome_persistence_score": saved_best_score} if last_validation else None)
    save_checkpoint(
        checkpoint, model, optimizer, step=start + iterations, scheduler=scheduler, config=config, pool=pool, transition_state=transition_state,
        genomes=({"schema_version": TREE_GENOME_VERSION, "default": tree_default.to_dict()} if tree_conditioned else None),
        validation=validation_summary,
    )
    assert final_state is not None and final_target is not None and final_materials is not None
    final_np = final_state.detach().cpu().numpy()
    np.save(run / "rollouts" / "final_state.npy", final_np)
    (run / "targets").mkdir(parents=True, exist_ok=True)
    np.save(run / "targets" / "occupancy.npy", final_target[0].cpu().numpy())
    np.save(run / "targets" / "materials.npy", final_materials[0].cpu().numpy())
    prediction = final_state[0, 0].clamp(0, 1).detach().cpu().numpy()
    summary = morphology_metrics(prediction, final_target[0].cpu().numpy())
    pd.DataFrame([summary]).to_csv(run / "metrics" / "summary.csv", index=False)
    capture = seed_state(1, size, layout, dimensions=3, device=device)
    if tree_conditioned:
        capture_genome = tree_genome_tensor([tree_default], device=device)
        capture_context = environment_context_batch([environment_default], size, device=device) if context_channels else None
    else:
        capture_genome = None
        capture_context = specialist_context[:1] if specialist_context is not None else None
    with torch.no_grad():
        if config.get("family_curriculum") in {"transition", "gene_transition"}:
            source = TreeGenome(family=tree_default.family if tree_gene else "branching", style_seed=family_style_seeds(config)[0])
            destination = TreeGenome(family="weeping", style_seed=source.style_seed)
            if config["family_curriculum"] == "gene_transition":
                source = source.with_values({"height": -0.75})
                destination = source.with_values({"height": 0.75})
            capture_context = environment_context_batch([EnvironmentSpec()], size, device=device) if context_channels else None
            capture, frames = rollout(
                model, capture, transition_source_steps, tree_genome_tensor([source], device=device),
                capture_every, context=capture_context,
            )
            _, transition_frames = rollout(
                model, capture, max(1, maximum + persistence_maximum), tree_genome_tensor([destination], device=device),
                capture_every, context=capture_context,
            )
            frames.extend(transition_frames[1:])
            write_json(run / "rollouts" / "transition.json", {
                "source_genome": source.to_dict(), "destination_genome": destination.to_dict(),
                "switch_step": transition_source_steps,
            })
        else:
            _, frames = rollout(model, capture, int(maximum), capture_genome, capture_every, context=capture_context)
    np.savez_compressed(run / "rollouts" / "states.npz", states=np.stack([frame.numpy() for frame in frames]))
    from ..rendering_3d import save_comparison, save_gif, save_hidden_channels, save_isometric, save_views
    save_gif(frames, run / "visualizations" / "growth.gif")
    save_comparison(final_target[0].cpu().numpy(), final_state[:1], run / "visualizations" / "target_vs_prediction.png")
    save_hidden_channels(final_state[:1], layout.hidden_slice, run / "visualizations" / "hidden_channels.png")
    save_isometric(final_state[:1], run / "visualizations" / "isometric.png")
    save_views(final_state[:1], run / "visualizations" / "views.png")
    from ..plotting import plot_metrics
    plot_metrics(run / "logs.csv", run / "visualizations" / "metrics.png")
    run_metadata["training_seconds"] = time.perf_counter() - started
    if last_validation:
        run_metadata["best_worst_genome_persistence_score"] = saved_best_score
        run_metadata["last_persistence_validation"] = last_validation
    write_json(run / "metadata.json", run_metadata)
    return run

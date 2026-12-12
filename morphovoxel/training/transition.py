"""Fixed rehearsal coverage and retention checks for variation and live edits."""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import torch

from ..environment import EnvironmentSpec
from ..genomes import TreeGenome
from ..random_utils import fork_rng
from ..seeding import seed_state
from .family import FamilyData, curriculum_values, family_style_seeds
from .state_pool import StatePool


def replay_recipe(payload: dict, fallback: dict, _seen: frozenset = frozenset()) -> dict:
    """Keep the input checkpoint's coverage when the edit schedule starts over."""
    source = payload.get("config") or fallback
    previous = copy.deepcopy(source.get("transition_replay"))
    if previous is None and source.get("family_curriculum") in {"variation", "transition", "gene_transition"}:
        origin = source.get("initialize_from_checkpoint") or source.get("initialize_from_specialist")
        if origin and Path(origin).is_file() and str(Path(origin).resolve()) not in _seen:
            previous = replay_recipe(torch.load(origin, map_location="cpu", weights_only=False), fallback,
                                     _seen | {str(Path(origin).resolve())})
        elif origin:
            logging.getLogger(__name__).warning("Original growth checkpoint %s unavailable; estimating rehearsal coverage from saved curriculum", origin)
    kind = (payload.get("metadata") or source).get("model_kind")
    if kind == "tree_specialist":
        genome = TreeGenome.from_dict(source.get("tree_genome", {}))
        return {
            "genome_span": 0., "background_span": 0., "style_random_fraction": 0.,
            "style_seeds": [genome.style_seed], "neutral_style_seeds": [genome.style_seed],
            "neutral_genome": genome.to_dict(),
            "environment": source.get("environment", {}),
        }
    budget = int(source.get("family_curriculum_iterations", source.get("iterations", 1)))
    step = int(payload.get("step", budget)) - int(source.get("family_curriculum_start_step", 0)) - 1
    values = curriculum_values(max(0, step), budget, source)
    recipe = {
        "genome_span": values["genome_span"],
        "background_span": values.get("background_span", values["genome_span"]),
        "style_random_fraction": values.get("style_random_fraction", 1.),
        "style_seeds": list(family_style_seeds(source)),
        "neutral_style_seeds": list(family_style_seeds(source)),
    }
    if previous:
        # A handoff retains the older base as well as newly learned variation.
        # True resume uses the stored recipe directly in the trainer.
        for name in ("genome_span", "background_span", "style_random_fraction"):
            previous[name] = max(previous[name], recipe[name])
        previous.setdefault("neutral_style_seeds", list(previous["style_seeds"]))
        if recipe["genome_span"]:
            previous["style_seeds"] = sorted(set(previous["style_seeds"] + recipe["style_seeds"]))
        return previous
    return recipe


def replay_sampling_options(recipe: dict, *, neutral: bool) -> dict:
    return {
        "genome_span": 0. if neutral else recipe["genome_span"],
        "background_span": 0. if neutral else recipe["background_span"],
        "style_random_fraction": 0. if neutral else recipe["style_random_fraction"],
        "style_seeds": recipe.get("neutral_style_seeds", recipe["style_seeds"]) if neutral else recipe["style_seeds"],
        "neutral_fraction": 1. if neutral or not recipe["genome_span"] else 0.,
        "random_gene_values": True,
        "neutral_genome": TreeGenome.from_dict(recipe["neutral_genome"]) if recipe.get("neutral_genome") else None,
        "fixed_environment": EnvironmentSpec.from_dict(recipe.get("environment", {})),
    }


def base_reference(payload: dict, path, model, recipe: dict) -> dict:
    """Carry original base weights for validation, without a training teacher.

    Older runs lack this snapshot: follow their initialization chain so resuming
    a degraded variation run does not declare the degraded shape the new base.
    """
    from ..checkpointing import initialize_tree_family

    seen = set()
    while path and str(Path(path).resolve()) not in seen:
        seen.add(str(Path(path).resolve()))
        saved = (payload.get("transition_state") or {}).get("base_reference")
        if saved is not None:
            return copy.deepcopy(saved)
        source = payload.get("config") or {}
        mode = source.get("family_curriculum")
        if mode == "full":
            origin = Path(path).with_name("basic_families.pt")
            if Path(path).resolve() == origin.resolve():
                break
        elif mode in {"variation", "transition", "gene_transition"}:
            origin = (source.get("initialize_from_checkpoint") or source.get("initialize_from_specialist")
                      or source.get("resume"))
        else:
            break
        if not origin or not Path(origin).is_file() or str(Path(origin).resolve()) in seen:
            logging.getLogger(__name__).warning(
                "Original base checkpoint unavailable for %s; using the earliest available weights at %s", origin, path,
            )
            break
        path = origin
        payload = torch.load(path, map_location="cpu", weights_only=False)
    current = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    try:
        if path:
            with fork_rng(next(model.parameters()).device):
                # A deepened model holds its specialist's rule with identity layers added.
                initialize_tree_family(path, model, deepen=True)
            recipe = replay_recipe(payload, recipe)
        return {
            "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            "recipe": copy.deepcopy(recipe), "checkpoint": str(path) if path else None,
            "step": int(payload.get("step", 0)),
        }
    finally:
        model.load_state_dict(current)


def fit_reference(state: dict, model) -> dict:
    """The base snapshot for ``model``: unchanged when it fits, or deepened with the same
    identity layers when the model was deepened from a checkpoint that carried it."""
    current = model.state_dict()
    if state.keys() == current.keys() and all(state[key].shape == current[key].shape for key in state):
        return state
    from ..checkpointing import deepen_specialist
    from ..model_3d import NeuralCA3D

    if type(model) is not NeuralCA3D:
        raise ValueError("the base snapshot does not fit this model and only a gene model can be deepened")
    layers = sorted(int(key.split(".")[1]) for key in state if key.startswith("update.") and key.endswith(".weight"))
    hidden = [int(state[f"update.{index}.weight"].shape[0]) for index in layers[:-1]]
    source = NeuralCA3D(model.channels, hidden[0], model.genome_size, model.fire_rate, model.context_channels,
                        hidden_layers=hidden, gene_modulation=model.gene_modulation, steer_style=model.steer_style,
                        state_clamp=model.state_clamp)
    source.load_state_dict(state)
    return {key: value.detach().cpu().clone() for key, value in deepen_specialist(source, model.hidden_layers).state_dict().items()}


def family_pool(data: FamilyData, size: int, layout, config: dict, seed: int) -> StatePool:
    states = seed_state(
        len(data.genomes) // 2, size, layout, dimensions=3,
        seed_size=int(config.get("seed_size", 1)), noise=float(config.get("seed_noise", 0)),
        random_seed=seed, device="cpu",
    ).repeat_interleave(2, 0)
    return StatePool(
        states, data.model_genomes, target_occupancy=data.target_occupancy,
        target_materials=data.target_materials, environments=data.environments,
        environment_specs=data.environment_vectors, style_seeds=data.style_seeds,
        condition_ids=data.condition_ids, pair_ids=data.pair_ids,
        target_distances=data.target_distances,
    )


def retention_panel(recipe: dict, families, config: dict):
    """Fixed bases plus one varied pair per gene; distribute fire seeds to limit cost."""
    from ..genomes import FAMILY_GENE_NAMES
    from ..validation import ValidationCase
    from .family import sample_counterfactual_family_data

    fire_seeds = tuple(map(int, config.get("validation_fire_seeds", [100_000, 100_001])))
    if not fire_seeds:
        raise ValueError("transition retention requires at least one validation fire seed")
    base = TreeGenome.from_dict(recipe.get("neutral_genome", {}))
    entries = [
        ("neutral", TreeGenome(family=family, genes=base.genes, style_seed=style))
        for family in families for style in recipe.get("neutral_style_seeds", recipe["style_seeds"])
    ]
    if recipe["genome_span"]:
        data = sample_counterfactual_family_data(
            len(families) * len(FAMILY_GENE_NAMES), int(config.get("world_size", 16)),
            int(config.get("seed", 0)) + 40_000, families=families,
            **replay_sampling_options(recipe, neutral=False),
            minimum_branch_voxels=int(config.get("minimum_branch_voxels", 1)),
            minimum_leaf_voxels=int(config.get("minimum_leaf_voxels", 1)),
        )
        entries.extend(("variation", genome) for genome in data.genomes)
    environment = EnvironmentSpec.from_dict(recipe.get("environment", {}))
    return tuple(
        ValidationCase(f"retention-{index}", category, genome, environment, fire_seeds[index % len(fire_seeds)])
        for index, (category, genome) in enumerate(entries)
    )


def retention_metrics(report) -> dict:
    """Separate tree families and bases/variations so gains cannot hide forgetting."""
    groups = {}
    for trial in report.trials:
        key = f"{trial.case.genome.family}/{trial.case.category}"
        groups.setdefault(key, []).append(trial.metrics)
    return {
        key: {**{name: sum(row[name] for row in rows) / len(rows)
                 for name in ("target_iou", "material_accuracy", "late_drift")},
              "finite_state": min(row["finite_state"] for row in rows)}
        for key, rows in groups.items()
    }


# Seed survival settings. Dead seeds cannot regrow, so retention allows no new deaths.
SURVIVAL = {"trials": 64, "steps": 32}


def survival_settings(validation_steps: int) -> dict:
    """Growth past the validation horizon is never checked, so cap survival there."""
    return {**SURVIVAL, "steps": min(SURVIVAL["steps"], validation_steps)}


def survival_metrics(model, cases, **options) -> dict:
    """Per retention group, the mean fraction of fresh seeds that survive early growth."""
    from ..validation import seed_survival

    groups = {}
    for case, value in zip(cases, seed_survival(model, cases, **options)):
        groups.setdefault(f"{case.genome.family}/{case.category}", []).append(value)
    return {group: sum(values) / len(values) for group, values in groups.items()}


def retention_failures(baseline: dict, current: dict, tolerance: float) -> list[str]:
    failures = []
    for group, original in baseline.items():
        candidate = current.get(group)
        if candidate is None or not candidate["finite_state"]:
            failures.append(f"{group}: missing or non-finite state")
            continue
        for metric in ("target_iou", "material_accuracy", "late_drift"):
            regression = ((candidate[metric] - original[metric]) if metric == "late_drift"
                          else (original[metric] - candidate[metric]))
            if regression > tolerance:
                failures.append(f"{group}: {metric} regressed by {regression:.4f}")
        # Older baselines have no survival measurement and keep their earlier checks.
        if "survival" in original and original["survival"] - candidate.get("survival", 0.) > 1e-9:
            failures.append(f"{group}: seed survival fell from {original['survival']:.4f} "
                            f"to {candidate.get('survival', 0.):.4f}")
    return failures


def inherit_retention(guard: dict, payload: dict, path) -> None:
    """Carry comparable earlier limits across handoffs instead of ratcheting down.

    Legacy handoffs saved only the immediate input's varied-growth baseline;
    follow their initialization chain while available. Future checkpoints carry
    the combined baseline, so they no longer depend on those external files.
    """
    def comparable_settings(settings):
        # Survival is an extra check; it doesn't change the shape metrics' meaning.
        return {key: value for key, value in settings.items()
                if key not in {"panel", "tolerance", "retain_initialized_base", "survival"}}

    def group_cases(settings, group):
        return sorted(json.dumps({key: value for key, value in case.items() if key != "case_id"}, sort_keys=True)
                      for case in settings.get("panel", [])
                      if f"{case['genome']['family']}/{case['category']}" == group)

    seen = set()
    while payload:
        saved = (payload.get("transition_state") or {}).get("retention")
        if saved and comparable_settings(saved["settings"]) == comparable_settings(guard["settings"]):
            changed = False
            # Translate earlier absolute floors/ceilings to the new tolerance.
            tolerance_change = guard["settings"]["tolerance"] - saved["settings"]["tolerance"]
            for group, metrics in guard["baseline"].items():
                if group not in saved["baseline"] or group_cases(saved["settings"], group) != group_cases(guard["settings"], group):
                    continue
                for name in ("target_iou", "material_accuracy", "late_drift"):
                    old = saved["baseline"][group][name]
                    value = (min(metrics[name], old - tolerance_change) if name == "late_drift"
                             else max(metrics[name], old + tolerance_change))
                    changed |= value != metrics[name]
                    metrics[name] = value
                if "survival" in metrics and "survival" in saved["baseline"][group] and (
                        saved["settings"].get("survival") == guard["settings"].get("survival")):
                    value = max(metrics["survival"], saved["baseline"][group]["survival"])
                    changed |= value != metrics["survival"]
                    metrics["survival"] = value
            if changed:
                guard.setdefault("inherited_from", []).append(str(path))
        source = payload.get("config") or {}
        origin = source.get("initialize_from_checkpoint") or source.get("initialize_from_specialist") or source.get("resume")
        if not origin or not Path(origin).is_file() or str(Path(origin).resolve()) in seen:
            break
        seen.add(str(Path(origin).resolve()))
        path = origin
        payload = torch.load(path, map_location="cpu", weights_only=False)


def transition_rank(report) -> tuple[float, float]:
    """Rank tree validation, including serialized reports from older checkpoints."""
    metrics = ([trial["metrics"] for trial in report["trials"]] if isinstance(report, dict)
               else [trial.metrics for trial in report.trials])
    score = report["score"] if isinstance(report, dict) else report.score
    destination = sum(values["target_iou"] for values in metrics) / len(metrics)
    edits = [values["transition_edit_accuracy"] for values in metrics
             if values.get("transition_edited_voxels", 0) > 0]
    responses = [values["gene_response_accuracy"] for values in metrics
                 if values.get("gene_response_edited_voxels", 0) > 0]
    quality = [destination]
    if edits:
        quality.append(sum(edits) / len(edits))
    if responses:
        quality.append(sum(responses) / len(responses))
    return score, min(quality)

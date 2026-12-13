"""Fixed 16³ single-tree benchmark for any family; independent of training loss.

    .venv/bin/python -m morphovoxel.benchmark runs/<run>/checkpoints/latest.pt --output runs/<run>/benchmark.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .genomes import FAMILY_GENE_NAMES, tree_genome_tensor
from .lab import LabSession
from .metrics import connected_components, material_accuracy, threshold_iou
from .random_utils import fork_rng
from .seeding import seed_state
from .targets import make_tree_target
from .targets.targets_3d import TREE_TARGET_VERSION
from .validation import ValidationCriteria, validate_gene_transition_sessions

# Change the protocol version when the panel, metrics, or gates change. Never
# compare scores from different protocols or quietly relax a failed criterion.
# Version 2 (December 2026, the project owner's decision) drops two gates that failed
# every model without marking a failure anyone could see, and still reports both values:
# * peak state (every channel within +-4). Trained models spike past 4 only while
#   growing from a seed (to about 14-21), then settle near 4 (materials about 4.7), and
#   they stayed finite and bounded over 20,000 steps with cuts and gene edits.
# * occupancy within [0, 1]. Occupancy overshoots to about -2..3 while a tree grows and
#   drifts about 0.1-0.3 outside afterwards; the app only compares it with thresholds
#   (0.5 to draw, 0.1 for living cells). Smooth rendering would need it in range.
# The finiteness gate stays. The panel, metrics and other gates are unchanged.
PROTOCOL = {"version": 2, "world_size": 16, "target_version": TREE_TARGET_VERSION,
            "styles": [42, 970806], "fire_seeds": [100042, 74001],
            "horizons": [128, 256, 512, 1024], "live_steps": 1024,
            "min_base_iou": .9, "min_iou": .7, "min_material": .9,
            "max_drift": .05, "state_limit": None, "max_occupancy_violation": None,
            "retention_tolerance": .05}


def live_safety() -> dict:
    """The protocol's state and occupancy limits as ValidationCriteria arguments (a
    violation fraction of 1 can never be exceeded, so no occupancy limit)."""
    occupancy = PROTOCOL["max_occupancy_violation"]
    return dict(state_limit=PROTOCOL["state_limit"], max_occupancy_violation_fraction=1. if occupancy is None else occupancy)


def _panel(base):
    """Endpoints, interiors, and two combined edits; all eight shape genes."""
    cases = [("base", base)]
    for gene in FAMILY_GENE_NAMES:
        cases.extend((f"{gene}:{value:g}", base.with_values({gene: value}))
                     for value in (-1., -.5, .5, 1.))
    cases.extend((f"height+branch:{value:g}", base.with_values({"height": value, "branch_length": value}))
                 for value in (-.75, .75))
    return cases


def summarize(rows: list[dict]) -> dict:
    final = [row for row in rows if row["steps"] == 1024]
    edited = [row for row in final if row["case"] != "base"]
    if not edited:
        raise ValueError("benchmark has no completed gene cases")
    mean_iou = float(np.mean([r["iou"] for r in edited]))
    worst_iou = min(r["iou"] for r in edited)
    max_state = max(r["max_state"] for r in rows)
    violation = max(r["occupancy_violation"] for r in rows)
    drift = float(np.mean([r["late_drift"] for r in final]))
    responses = [r["gene_response"] for r in final if r.get("gene_response") is not None]
    response = float(np.mean(responses)) if responses else 0.
    finite = all(r["finite"] for r in rows)
    reasons = []
    for failed, reason in (
        (not finite, "nonfinite"),
        (PROTOCOL["state_limit"] is not None and max_state > PROTOCOL["state_limit"], "state_bounds"),
        (PROTOCOL["max_occupancy_violation"] is not None and violation > PROTOCOL["max_occupancy_violation"],
         "occupancy_bounds"),
        (any(r["iou"] < (PROTOCOL["min_base_iou"] if r["case"] == "base" and r["style"] == 42
                        else PROTOCOL["min_iou"]) for r in final), "shape_accuracy"),
        (any(r["material"] < PROTOCOL["min_material"] for r in final), "material_accuracy"),
        (any(r["late_drift"] > PROTOCOL["max_drift"] for r in final), "late_drift"),
        (any(r["connected"] < .85 for r in final), "connectedness"),
        (not responses or min(responses) < .7, "gene_response"),
    ):
        if failed:
            reasons.append(reason)
    return dict(mean_iou=mean_iou, worst_iou=worst_iou, max_state=max_state,
                occupancy_violation=violation, mean_drift=drift, finite=finite, gene_response=response,
                fresh_passed=not reasons, failures=reasons)


def evaluate(checkpoint: str | Path, *, device: str = "auto", confirmation: bool = False) -> dict:
    """Batched common random numbers; no gradients and no changes to weights."""
    path = Path(checkpoint)
    session = LabSession.from_run(path.parent.parent, requested_device=device, requested_checkpoint=path.name)
    if session.shape != (16, 16, 16) or session.model_kind != "tree_gene":
        raise ValueError("the benchmark requires a 16³ single-tree gene checkpoint")
    rows = []
    # Held-out confirmation seeds; consult them only for a final claim, never to choose between models.
    seeds = [381907, 912443] if confirmation else PROTOCOL["fire_seeds"]
    with torch.inference_mode(), fork_rng(session.device):
        for style in PROTOCOL["styles"]:
            base = replace(session.active_tree_genome, style_seed=style)
            cases = _panel(base)
            targets = [make_tree_target(g, 16, session.environment_spec) for _, g in cases]
            genes = tree_genome_tensor([g for _, g in cases], device=session.device)
            context = session.context.expand(len(cases), -1, -1, -1, -1) if session.context is not None else None
            conditioning = session.model.prepare_conditioning(genes, context) if context is not None else None
            for seed in seeds:
                torch.manual_seed(seed)
                state = seed_state(1, 16, session.layout, dimensions=3, device=session.device,
                                   seed_size=int(session.config.get("seed_size", 1)),
                                   noise=float(session.config.get("seed_noise", 0)), random_seed=seed).repeat_interleave(len(cases), 0)
                # Aggregate safety on device; transfer only at measurement points.
                maximum = torch.zeros(len(cases), device=session.device)
                finite = torch.ones(len(cases), device=session.device, dtype=torch.bool)
                violation = torch.zeros(len(cases), device=session.device)
                for step in range(1, 1025):
                    fire = (torch.rand_like(state[:1, :1]) <= session.model.fire_rate).expand(len(cases), -1, -1, -1, -1)
                    state = session.model(state, genes, context=context, fire_mask=fire, prepared_conditioning=conditioning)
                    finite &= torch.isfinite(state).flatten(1).all(1)
                    maximum = torch.maximum(maximum, torch.nan_to_num(state, nan=1e6, posinf=1e6, neginf=-1e6).abs().flatten(1).amax(1))
                    occupancy = state[:, 0]
                    violation = torch.maximum(violation, ((occupancy < -1e-4) | (occupancy > 1.0001)
                                                         | ~torch.isfinite(occupancy)).float().flatten(1).mean(1))
                    if step == 896:
                        early = state[:, 0].cpu().numpy() > .5
                    if step not in PROTOCOL["horizons"]:
                        continue
                    array = state.cpu().numpy()
                    maxima, finites, violations = maximum.tolist(), finite.tolist(), violation.tolist()
                    responses = {}
                    for gene_index, _ in enumerate(FAMILY_GENE_NAMES):
                        for low, high in ((1 + gene_index * 4, 4 + gene_index * 4), (2 + gene_index * 4, 3 + gene_index * 4)):
                            left, lm = targets[low]
                            right, rm = targets[high]
                            changed = ((left > .5) != (right > .5)) | ((left > .5) & (right > .5) & (lm != rm))
                            correct = []
                            for item in (low, high):
                                target, materials = targets[item]
                                correct.append(((array[item, 0] > .5) == (target > .5)) & (
                                    (target <= .5) | (array[item, session.layout.material_slice].argmax(0) == materials)))
                            responses[low] = responses[high] = float((correct[0] & correct[1])[changed].mean()) if changed.any() else None
                    for index, (name, _) in enumerate(cases):
                        target, materials = targets[index]
                        mask = array[index, 0] > .5
                        _, connected = connected_components(mask)
                        rows.append(dict(case=name, style=style, fire_seed=seed, steps=step,
                                         iou=threshold_iou(mask, target), connected=connected,
                                         material=material_accuracy(array[index, session.layout.material_slice], materials, target),
                                         volume=int(mask.sum()), target_volume=int((target > .5).sum()),
                                         max_state=maxima[index], finite=finites[index], occupancy_violation=violations[index],
                                         gene_response=responses.get(index),
                                         late_drift=1 - threshold_iou(mask, early[index]) if step == 1024 else None))
                print(f"BENCHMARK style={style} fire_seed={seed} completed", flush=True)
    summary = summarize(rows)
    result = dict(protocol=PROTOCOL, family=session.active_tree_genome.family, checkpoint=str(path), sha256=session.checkpoint_sha256,
                  confirmation=confirmation, rows=rows, summary=summary, live=None, prototype_passed=False)
    if summary["fresh_passed"]:
        criteria = ValidationCriteria(min_steps=1024, **live_safety(), min_target_iou=.7,
                                      min_material_accuracy=.9, max_late_drift=.05,
                                      min_transition_edit_accuracy=.7)
        result["live"] = validate_gene_transition_sessions(
            session.model, [replace(session.active_tree_genome, style_seed=s) for s in PROTOCOL["styles"]],
            layout=session.layout, world_size=16, fire_seeds=seeds, environment=session.environment_spec,
            source_steps=512, steps=1024, device=session.device, criteria=criteria,
        )
        # The original neutral silhouette must also survive returning from edits.
        base_ok = all(r["target_iou"] >= .9 for r in result["live"]["trials"]
                      if r["style_seed"] == 42 and (r["phase"] == "return_base" or r["gene"] == "unchanged"))
        result["prototype_passed"] = result["live"]["accepted"] and base_ok
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confirmation", action="store_true", help="score the held-out confirmation seeds")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate(args.checkpoint, device=args.device, confirmation=args.confirmation)
    # Write atomically: callers such as run_ablations.py treat an existing report as finished.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

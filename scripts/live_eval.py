"""Measure live gene edits (remodeling a grown tree) against fresh growth with the same genes.

    .venv/bin/python scripts/live_eval.py runs/WEB_weeping_s0 [runs/...] --output out.json

For each run, on the benchmark's styles (42, 970806) and fire seeds (100042, 74001):

* ``protocol``: morphovoxel.validation.validate_gene_transition_sessions exactly as the
  benchmark calls it (grow 512, every gene to +1, then -1, then back to base, 1,024 steps
  each), with the benchmark's criteria.
* ``detail``: grow the base for ``--source-steps`` steps, then set one gene to each of
  ``--values`` and keep running, scoring at several horizons after the edit:
  - ``iou``: IoU to the new genes' target;
  - ``edit``: accuracy on the voxels whose target changes (occupancy or material), the
    benchmark's live-edit accuracy;
  - ``pre_edit``: the same accuracy for the unedited tree (what doing nothing scores);
  - ``fresh_iou`` / ``fresh_edit``: the same scores for a tree grown from a seed with the
    new genes for 1,024 steps (what the network can grow at all);
  - ``reproduced``: (edit - pre_edit) / (fresh_edit - pre_edit), the share of the
    fresh-growth gain the live edit achieves;
  - ``model_match``: among voxels where the network's own fresh base and fresh edited
    trees differ, the share where the live tree matches the fresh edited tree;
  - then the genes go back to base for ``--undo-steps``: ``undo_iou`` to the base target,
    ``undo_vs_before`` IoU to the tree before the edit.

No gradients; weights are never changed.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from morphovoxel.benchmark import PROTOCOL
from morphovoxel.genomes import FAMILY_GENE_NAMES, tree_genome_tensor
from morphovoxel.lab import LabSession
from morphovoxel.random_utils import fork_rng
from morphovoxel.seeding import seed_state
from morphovoxel.targets import make_tree_target
from morphovoxel.validation import ValidationCriteria, validate_gene_transition_sessions

STYLES = (42, 970806)
FIRE_SEEDS = (100042, 74001)
HORIZONS = (16, 32, 64, 96, 128, 256, 512, 1024)


def _correct(occupancy: np.ndarray, materials: np.ndarray, target: np.ndarray, target_materials: np.ndarray) -> np.ndarray:
    return ((occupancy > .5) == (target > .5)) & ((target <= .5) | (materials == target_materials))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def _grow(model, state: torch.Tensor, steps: int, genome: torch.Tensor) -> torch.Tensor:
    """Run ``steps`` updates in which every organism in the batch shares each step's update mask."""
    for _ in range(steps):
        fire = (torch.rand_like(state[:1, :1]) <= float(model.fire_rate)).expand(len(state), -1, -1, -1, -1)
        state = model(state, genome, fire_mask=fire)
    return state


def _changed(a, am, b, bm) -> np.ndarray:
    return ((a > .5) != (b > .5)) | ((a > .5) & (b > .5) & (am != bm))


def protocol(session: LabSession) -> dict:
    criteria = ValidationCriteria(min_steps=1024, state_limit=PROTOCOL["state_limit"], min_target_iou=.7, min_material_accuracy=.9,
                                  max_late_drift=.05, min_transition_edit_accuracy=.7)
    return validate_gene_transition_sessions(
        session.model, [replace(session.active_tree_genome, style_seed=s) for s in STYLES],
        layout=session.layout, world_size=16, fire_seeds=FIRE_SEEDS, environment=session.environment_spec,
        source_steps=512, steps=1024, device=session.device, criteria=criteria)


@torch.inference_mode()
def detail(session: LabSession, *, source_steps: int, values: tuple[float, ...], horizons=HORIZONS,
           undo_steps: int = 1024, fresh_steps: int = 1024, genes=FAMILY_GENE_NAMES) -> list[dict]:
    model, layout, device = session.model, session.layout, session.device
    material = layout.material_slice
    rows = []
    with fork_rng(device):
        for style in STYLES:
            base = replace(session.active_tree_genome, style_seed=style)
            cases = [("unchanged", 0., base)] + [(gene, value, base.with_values({gene: value}))
                                                 for gene in genes for value in values]
            genomes = tree_genome_tensor([g for *_, g in cases], device=device)
            base_genes = tree_genome_tensor([base] * len(cases), device=device)
            targets = [make_tree_target(g, 16, session.environment_spec) for *_, g in cases]
            base_target, base_materials = targets[0]
            for fire_seed in FIRE_SEEDS:
                seed = seed_state(1, 16, layout, dimensions=3, random_seed=fire_seed, device=device)
                # Every case in a batch shares each step's update mask, so differences between
                # cases are gene effects, not growth noise; and the source tree has its own
                # stream, so it does not depend on how many cases are measured.
                torch.manual_seed(fire_seed)
                fresh = _grow(model, seed.repeat_interleave(len(cases), 0), fresh_steps, genomes).cpu().numpy()
                torch.manual_seed(fire_seed + 1)
                source = _grow(model, seed, source_steps, base_genes[:1])
                before = source.cpu().numpy()[0]
                state = source.repeat_interleave(len(cases), 0)
                snapshots, done = {}, 0
                for horizon in sorted(horizons):
                    state = _grow(model, state, horizon - done, genomes)
                    done = horizon
                    snapshots[horizon] = state.cpu().numpy()
                undone = _grow(model, state, undo_steps, base_genes)
                undone = undone.cpu().numpy()
                before_occ, before_mat = before[0], before[material].argmax(0)
                fresh_base_occ, fresh_base_mat = fresh[0, 0], fresh[0, material].argmax(0)
                for index, (gene, value, genome) in enumerate(cases):
                    target, target_materials = targets[index]
                    changed = _changed(base_target, base_materials, target, target_materials)
                    edited = int(changed.sum())
                    fresh_occ, fresh_mat = fresh[index, 0], fresh[index, material].argmax(0)
                    # The network's own gene effect: voxels where its fresh base and fresh edit differ.
                    model_changed = _changed(fresh_base_occ, fresh_base_mat, fresh_occ, fresh_mat)
                    # Split the change into voxels to grow, to clear, and to recolour.
                    parts = {"add": (target > .5) & (base_target <= .5), "remove": (base_target > .5) & (target <= .5),
                             "recolour": changed & (target > .5) & (base_target > .5)}
                    pre = _correct(before_occ, before_mat, target, target_materials)
                    fresh_correct = _correct(fresh_occ, fresh_mat, target, target_materials)
                    row = dict(family=base.family, style=style, fire_seed=fire_seed, gene=gene, value=value,
                               source_steps=source_steps, edited_voxels=edited, model_changed_voxels=int(model_changed.sum()),
                               target_volume=int((target > .5).sum()),
                               source_iou=_iou(before_occ > .5, base_target > .5),
                               pre_edit_iou=_iou(before_occ > .5, target > .5),
                               pre_edit=float(pre[changed].mean()) if edited else None,
                               fresh_iou=_iou(fresh_occ > .5, target > .5),
                               fresh_edit=float(fresh_correct[changed].mean()) if edited else None,
                               **{f"{part}_voxels": int(voxels.sum()) for part, voxels in parts.items()},
                               **{f"pre_{part}": float(pre[voxels].mean()) if voxels.any() else None for part, voxels in parts.items()},
                               **{f"fresh_{part}": float(fresh_correct[voxels].mean()) if voxels.any() else None
                                  for part, voxels in parts.items()},
                               fresh_volume=int((fresh_occ > .5).sum()), before_volume=int((before_occ > .5).sum()))
                    for horizon, snapshot in snapshots.items():
                        occ, mat = snapshot[index, 0], snapshot[index, material].argmax(0)
                        correct = _correct(occ, mat, target, target_materials)
                        row[f"iou@{horizon}"] = _iou(occ > .5, target > .5)
                        row[f"edit@{horizon}"] = float(correct[changed].mean()) if edited else None
                        for part, voxels in parts.items():
                            row[f"{part}@{horizon}"] = float(correct[voxels].mean()) if voxels.any() else None
                        row[f"base_iou@{horizon}"] = _iou(occ > .5, base_target > .5)
                        row[f"vs_fresh@{horizon}"] = _iou(occ > .5, fresh_occ > .5)
                        matches = (((occ > .5) == (fresh_occ > .5)) & ((fresh_occ <= .5) | (mat == fresh_mat)))
                        row[f"model_match@{horizon}"] = float(matches[model_changed].mean()) if model_changed.any() else None
                        row[f"volume@{horizon}"] = int((occ > .5).sum())
                        row[f"max_state@{horizon}"] = float(np.abs(snapshot[index]).max())
                    undo_occ, undo_mat = undone[index, 0], undone[index, material].argmax(0)
                    undo_correct = _correct(undo_occ, undo_mat, base_target, base_materials)
                    row["undo_iou"] = _iou(undo_occ > .5, base_target > .5)
                    row["undo_vs_before"] = _iou(undo_occ > .5, before_occ > .5)
                    row["undo_edit"] = float(undo_correct[changed].mean()) if edited else None
                    rows.append(row)
    return rows


def _ratio(pairs):
    """Summed live gain over summed fresh gain; None when fresh growth gains nothing."""
    denominator = sum(b for _, b in pairs)
    return float(sum(a for a, _ in pairs) / denominator) if denominator > 0 else None


def summarize(rows: list[dict], horizons=HORIZONS) -> dict:
    edits = [r for r in rows if r["gene"] != "unchanged" and r["edited_voxels"] > 0]
    control = [r for r in rows if r["gene"] == "unchanged"]
    last = max(horizons)

    def mean(key, found=edits):
        values = [r[key] for r in found if r.get(key) is not None]
        return float(np.mean(values)) if values else None

    summary = {"edits": len(edits),
               "pre_edit": mean("pre_edit"), "fresh_edit": mean("fresh_edit"), "fresh_iou": mean("fresh_iou"),
               "pre_edit_iou": mean("pre_edit_iou"),
               **{f"edit@{h}": mean(f"edit@{h}") for h in horizons},
               **{f"iou@{h}": mean(f"iou@{h}") for h in horizons},
               **{f"model_match@{h}": mean(f"model_match@{h}") for h in horizons},
               **{f"{kind}{part}": mean(f"{kind}{part}") for part in ("add", "remove", "recolour")
                  for kind in ("pre_", "fresh_")},
               **{f"{part}@{last}": mean(f"{part}@{last}") for part in ("add", "remove", "recolour")},
               "undo_iou": mean("undo_iou"), "undo_vs_before": mean("undo_vs_before"), "undo_edit": mean("undo_edit"),
               "control_iou": mean(f"iou@{last}", control), "control_undo_iou": mean("undo_iou", control),
               "source_iou": mean("source_iou", control)}
    gain = [(r[f"edit@{last}"] - r["pre_edit"], r["fresh_edit"] - r["pre_edit"]) for r in edits]
    summary["reproduced"] = _ratio(gain)
    per_gene = {}
    for gene in dict.fromkeys(r["gene"] for r in edits):
        found = [r for r in edits if r["gene"] == gene]
        per_gene[gene] = {key: mean(key, found) for key in (
            "pre_edit", f"edit@{last}", "fresh_edit", f"iou@{last}", "fresh_iou", f"model_match@{last}", "undo_iou")}
        g = [(r[f"edit@{last}"] - r["pre_edit"], r["fresh_edit"] - r["pre_edit"]) for r in found]
        per_gene[gene]["reproduced"] = _ratio(g)
        per_gene[gene]["edited_voxels"] = float(np.mean([r["edited_voxels"] for r in found]))
    summary["per_gene"] = per_gene
    return summary


def summarize_protocol(report: dict) -> dict:
    trials = report["trials"]
    out = {"accepted": report["accepted"]}
    for phase in ("increase", "reverse", "return_base"):
        found = [t for t in trials if t["phase"] == phase and t["gene"] != "unchanged"]
        edited = [t["transition_edit_accuracy"] for t in found if t["transition_edited_voxels"] > 0]
        out[phase] = {"edit_accuracy": float(np.mean(edited)), "target_iou": float(np.mean([t["target_iou"] for t in found])),
                      "max_state": float(max(t["max_channel_magnitude"] for t in found))}
    control = [t for t in trials if t["gene"] == "unchanged"]
    out["unchanged_iou"] = float(np.mean([t["target_iou"] for t in control]))
    edits = [t["transition_edit_accuracy"] for t in trials if t["gene"] != "unchanged" and t["transition_edited_voxels"] > 0]
    out["edit_accuracy_all"] = float(np.mean(edits))
    out["base42_return_iou"] = float(np.mean([t["target_iou"] for t in trials if t["style_seed"] == 42 and t["phase"] == "return_base"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="latest.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--source-steps", type=int, nargs="+", default=[512])
    parser.add_argument("--values", type=float, nargs="+", default=[1., -1., .5, -.5])
    parser.add_argument("--no-protocol", action="store_true")
    args = parser.parse_args()
    results = {}
    for run in args.runs:
        session = LabSession.from_run(run, requested_device=args.device, requested_checkpoint=args.checkpoint)
        entry = {"checkpoint": str(run / "checkpoints" / args.checkpoint), "family": session.active_tree_genome.family}
        if not args.no_protocol:
            report = protocol(session)
            entry["protocol"] = summarize_protocol(report)
            entry["protocol_trials"] = report["trials"]
        for steps in args.source_steps:
            rows = detail(session, source_steps=steps, values=tuple(args.values))
            entry[f"detail_{steps}"] = {"summary": summarize(rows), "rows": rows}
        results[run.name] = entry
        brief = {k: v for k, v in entry.items() if k not in ("protocol_trials",) and not k.startswith("detail")}
        print(run.name, json.dumps(brief.get("protocol"), indent=None), flush=True)
        for steps in args.source_steps:
            s = entry[f"detail_{steps}"]["summary"]
            print(f"  source {steps}: " + ", ".join(f"{k}={v:.3f}" for k, v in s.items() if isinstance(v, float)), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

"""Diagnose why live gene edits barely remodel a grown tree.

    .venv/bin/python scripts/live_diagnose.py runs/WEB_weeping_s0 --output out.json

1. ``sensitivity``: grow the base tree; at several ages, apply one deterministic step
   (every cell fires) with the base genes and with each gene at +-1. Report the mean
   update size on living cells under the base genes, the mean difference the edit makes
   to that update (occupancy channel and all channels), and the hidden-channel and
   occupancy magnitudes.
2. ``interventions`` at the edit (grow 512 steps, then each gene to +-1, run 1,024):
   - ``plain``: the usual live edit;
   - ``hidden_reset``: hidden channels set to zero at the edit;
   - ``hidden_scaled``: hidden channels halved at the edit;
   - ``cut_to_core``: every cell outside the 5^3 cube around the seed removed (the tree
     regrows from that core with the new genes);
   - ``hidden_reset_noedit``: hidden reset with the base genes (control: does the reset
     alone break the tree?).
   Scores: accuracy on the target-changed voxels (edit), IoU to the new target.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from morphovoxel.genomes import FAMILY_GENE_NAMES, tree_genome_tensor
from morphovoxel.lab import LabSession
from morphovoxel.random_utils import fork_rng
from morphovoxel.rollout import rollout
from morphovoxel.seeding import seed_state
from morphovoxel.targets import make_tree_target

STYLES = (42, 970806)
FIRE_SEEDS = (100042, 74001)


@torch.inference_mode()
def sensitivity(session, ages=(0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512)) -> list[dict]:
    model, layout, device = session.model, session.layout, session.device
    rows = []
    with fork_rng(device):
        for style in STYLES:
            base = replace(session.active_tree_genome, style_seed=style)
            edited = [base.with_values({gene: value}) for gene in FAMILY_GENE_NAMES for value in (1., -1.)]
            genes = tree_genome_tensor([base, *edited], device=device)
            for fire_seed in FIRE_SEEDS:
                torch.manual_seed(fire_seed)
                state = seed_state(1, 16, layout, dimensions=3, random_seed=fire_seed, device=device)
                done = 0
                for age in ages:
                    state, _ = rollout(model, state, age - done, genes[:1])
                    done = age
                    batch = state.repeat_interleave(len(genes), 0)
                    fire = torch.ones_like(batch[:, :1])
                    update = model(batch, genes, fire_mask=fire) - batch
                    living = (model.living_mask(state)[0, 0]).flatten()
                    flat = update.flatten(2)[:, :, living]  # [B, C, cells]
                    base_update = flat[0]
                    difference = (flat[1:] - base_update).abs()
                    rows.append(dict(style=style, fire_seed=fire_seed, age=age, living=int(living.sum()),
                                     volume=int((state[0, 0] > .5).sum()),
                                     base_update=float(base_update.abs().mean()),
                                     base_update_occ=float(base_update[0].abs().mean()),
                                     edit_difference=float(difference.mean()),
                                     edit_difference_occ=float(difference[:, 0].mean()),
                                     hidden_mean_abs=float(state[0, layout.hidden_slice].flatten(1)[:, living].abs().mean()),
                                     hidden_max=float(state[0, layout.hidden_slice].abs().max()),
                                     state_max=float(state.abs().max())))
    return rows


def _scores(final, genomes, base_target, base_materials, layout, environment):
    out = []
    array = final.cpu().numpy()
    for index, genome in enumerate(genomes):
        target, materials = make_tree_target(genome, 16, environment)
        changed = ((base_target > .5) != (target > .5)) | ((base_target > .5) & (target > .5) & (base_materials != materials))
        occupancy, predicted = array[index, 0], array[index, layout.material_slice].argmax(0)
        correct = ((occupancy > .5) == (target > .5)) & ((target <= .5) | (predicted == materials))
        union = ((occupancy > .5) | (target > .5)).sum()
        out.append(dict(edit=float(correct[changed].mean()) if changed.any() else None,
                        iou=float(((occupancy > .5) & (target > .5)).sum() / union) if union else 1.,
                        volume=int((occupancy > .5).sum()), target_volume=int((target > .5).sum()),
                        alive=bool((occupancy > .1).any())))
    return out


@torch.inference_mode()
def interventions(session, source_steps=512, steps=1024) -> dict:
    model, layout, device = session.model, session.layout, session.device
    results = {}
    with fork_rng(device):
        for style in STYLES:
            base = replace(session.active_tree_genome, style_seed=style)
            edited = [base.with_values({gene: value}) for gene in FAMILY_GENE_NAMES for value in (1., -1.)]
            genes = tree_genome_tensor(edited, device=device)
            base_genes = tree_genome_tensor([base] * len(edited), device=device)
            base_target, base_materials = make_tree_target(base, 16, session.environment_spec)
            for fire_seed in FIRE_SEEDS:
                torch.manual_seed(fire_seed)
                seed = seed_state(1, 16, layout, dimensions=3, random_seed=fire_seed, device=device)
                grown, _ = rollout(model, seed, source_steps, base_genes[:1])
                start = grown.repeat_interleave(len(edited), 0)
                variants = {}
                variants["plain"] = (start.clone(), genes)
                reset = start.clone(); reset[:, layout.hidden_slice] = 0
                variants["hidden_reset"] = (reset, genes)
                variants["hidden_reset_noedit"] = (reset.clone(), base_genes)
                scaled = start.clone(); scaled[:, layout.hidden_slice] *= .5
                variants["hidden_scaled"] = (scaled, genes)
                variants["plain_noedit"] = (start.clone(), base_genes)
                core = torch.zeros_like(start); core[..., 6:11, 6:11, 6:11] = start[..., 6:11, 6:11, 6:11]
                variants["cut_to_core"] = (core, genes)
                for name, (state, conditioning) in variants.items():
                    final, _ = rollout(model, state, steps, conditioning)
                    names = edited if "noedit" not in name else [base] * len(edited)
                    scores = _scores(final, edited, base_target, base_materials, layout, session.environment_spec)
                    if "noedit" in name:
                        scores = _scores(final, [base] * len(edited), base_target, base_materials, layout, session.environment_spec)
                    results.setdefault(name, []).extend(
                        dict(style=style, fire_seed=fire_seed, gene=g.values and FAMILY_GENE_NAMES[i // 2],
                             value=(1., -1.)[i % 2], **s) for i, (g, s) in enumerate(zip(names, scores)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="latest.pt")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    session = LabSession.from_run(args.run, requested_device=args.device, requested_checkpoint=args.checkpoint)
    sens = sensitivity(session)
    by_age = {}
    for row in sens:
        by_age.setdefault(row["age"], []).append(row)
    print("age living volume base_update base_update_occ edit_diff edit_diff_occ hidden_abs hidden_max")
    for age, found in by_age.items():
        print(age, *(f"{np.mean([r[k] for r in found]):.4f}" for k in (
            "living", "volume", "base_update", "base_update_occ", "edit_difference", "edit_difference_occ",
            "hidden_mean_abs", "hidden_max")))
    inter = interventions(session)
    for name, rows in inter.items():
        if name.startswith("_"):
            continue
        edits = [r["edit"] for r in rows if r["edit"] is not None]
        print(f"{name}: edit={np.mean(edits):.3f} iou={np.mean([r['iou'] for r in rows]):.3f} "
              f"alive={np.mean([r['alive'] for r in rows]):.2f} volume={np.mean([r['volume'] for r in rows]):.1f}")
    args.output.write_text(json.dumps({"sensitivity": sens, "interventions": inter}, indent=1))


if __name__ == "__main__":
    main()

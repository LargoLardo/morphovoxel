"""Compare gene-conditioning architectures on the weeping tree at the same training budget.

    .venv/bin/python scripts/run_architecture.py              # seed 0
    .venv/bin/python scripts/run_architecture.py --seeds 0 1 2

Every arm trains 8,000 updates from runs/ABL_specialist and starts as (exactly, or for
steered arms within a 7e-5 rad turn) that specialist's rule. Unless marked v2, an arm
is the ablations' pair_on recipe (configs/tree_family.yaml, variation curriculum):

  current            genes shift each first-layer unit (the published model)
  modulated          genes also scale each first-layer unit (gene_modulation: true)
  deeper             a second 64-unit hidden layer, inserted as the identity
  steered            gradients read in the frame the style turns the tree to (steer_style: true)
  steered_modulated  both of the above
  v2                 configs/tree_family_v2.yaml: the six opt-in training fixes
  combined           v2 + steer_style + gene_modulation + state_clamp
  steered_clip5/20   steered with gradient_clip 5 or 20 instead of 1
  steered_pair3      steered with counterfactual_weight 3
  steered_modulated_clamp / _fresh   steered_modulated plus state_clamp, or fresh_fraction 0.0625
  steered_modulated_pair3_trunk      plus counterfactual_weight 3 and trunk_dice 1.0
  steered_modulated_focus_trunk      plus extra pairs for the four weakest genes and trunk_dice 1.0
  steered_modulated_16k / weakgene_16k   16,000 updates: the website recipe, and pair weight 3 +
                                     focus 2 on the four weakest genes + trunk_dice 1.0
  weakgene_16k_rv                    weakgene_16k plus loss_weights.relative_volume 1.0
  weakgene_16k_height                weakgene_16k with height also focused (weight 2)
  weakgene_16k_height_cos / _deep_cos   plus a cosine learning rate (to 10%), and a second
                                     64-unit hidden layer inserted as the identity

Runs are runs/ARCH_<arm>_s<seed>. Finished steps are skipped and an interrupted run
resumes from its latest checkpoint. Writes runs/ARCHITECTURE/summary.md, with paired
bootstrap 95% intervals against `current` over the benchmark's cases.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ablations as ablations  # noqa: E402  (same training, benchmark and pairing as the ablations)

from morphovoxel.config import load_config  # noqa: E402
from morphovoxel.metrics import paired_bootstrap_interval  # noqa: E402

ROOT = ablations.ROOT
TRUNK_WEIGHTS = {**load_config(ROOT / "configs/tree_family.yaml")["loss_weights"], "trunk_dice": 1.0}
WEAKGENE_HEIGHT = {"steer_style": True, "gene_modulation": True, "iterations": 16000, "counterfactual_weight": 3.0,
                   "loss_weights": TRUNK_WEIGHTS,
                   "gene_focus_weights": {"canopy_spread": 2, "branch_density": 2, "height": 2,
                                          "trunk_thickness": 2, "root_canopy_allocation": 2}}
ARMS = {  # arm: (recipe, changes)
    "current": ("pair_on", {}),
    "modulated": ("pair_on", {"gene_modulation": True}),
    "deeper": ("pair_on", {"hidden_layers": [64, 64], "deepen_initialization": True}),
    "steered": ("pair_on", {"steer_style": True}),
    "steered_modulated": ("pair_on", {"steer_style": True, "gene_modulation": True}),
    "v2": ("v2", {}),
    "combined": ("v2", {"steer_style": True, "gene_modulation": True, "state_clamp": True}),
    # Rebalancing gene batches against base rehearsal, and v2's parts one at a time.
    "steered_clip5": ("pair_on", {"steer_style": True, "gradient_clip": 5.0}),
    "steered_clip20": ("pair_on", {"steer_style": True, "gradient_clip": 20.0}),
    "steered_pair3": ("pair_on", {"steer_style": True, "counterfactual_weight": 3.0}),
    "steered_modulated_clamp": ("pair_on", {"steer_style": True, "gene_modulation": True, "state_clamp": True}),
    "steered_modulated_fresh": ("pair_on", {"steer_style": True, "gene_modulation": True, "fresh_fraction": 0.0625}),
    # Weak genes and lost trunks (reports/architecture.md, "Weak genes"): a heavier pair
    # loss or extra pairs for the weakest genes, each with the trunk weighted like leaves.
    "steered_modulated_pair3_trunk": ("pair_on", {"steer_style": True, "gene_modulation": True,
                                                  "counterfactual_weight": 3.0, "loss_weights": TRUNK_WEIGHTS}),
    "steered_modulated_focus_trunk": ("pair_on", {"steer_style": True, "gene_modulation": True,
                                                  "gene_focus_weights": {"canopy_spread": 3, "branch_density": 3,
                                                                         "trunk_thickness": 2, "root_canopy_allocation": 2},
                                                  "loss_weights": TRUNK_WEIGHTS}),
    # Does a longer budget remove the shape cost? The website recipe and the combined
    # weak-gene recipe (pair weight 3, milder focus, trunk) at 16,000 updates.
    "steered_modulated_16k": ("pair_on", {"steer_style": True, "gene_modulation": True, "iterations": 16000}),
    "weakgene_16k": ("pair_on", {"steer_style": True, "gene_modulation": True, "iterations": 16000,
                                 "counterfactual_weight": 3.0, "loss_weights": TRUNK_WEIGHTS,
                                 "gene_focus_weights": {"canopy_spread": 2, "branch_density": 2,
                                                        "trunk_thickness": 2, "root_canopy_allocation": 2}}),
    # The weak-gene recipe starves height of pairs; its short trees (height -1) overgrow.
    "weakgene_16k_height": ("pair_on", {"steer_style": True, "gene_modulation": True, "iterations": 16000,
                                        "counterfactual_weight": 3.0, "loss_weights": TRUNK_WEIGHTS,
                                        "gene_focus_weights": {"canopy_spread": 2, "branch_density": 2, "height": 2,
                                                               "trunk_thickness": 2, "root_canopy_allocation": 2}}),
    # Before a long run: does a decaying learning rate, and then a second hidden layer, help?
    "weakgene_16k_height_cos": ("pair_on", {**WEAKGENE_HEIGHT, "scheduler": {"kind": "cosine", "total": 16000}}),
    "weakgene_16k_height_deep_cos": ("pair_on", {**WEAKGENE_HEIGHT, "scheduler": {"kind": "cosine", "total": 16000},
                                                 "hidden_layers": [64, 64], "deepen_initialization": True}),
    # The weak-gene recipe's worst case is an overgrown short tree (height -1, 2.6x its
    # target's voxels): add the overgrowth loss relative to the target's own mass.
    "weakgene_16k_rv": ("pair_on", {"steer_style": True, "gene_modulation": True, "iterations": 16000,
                                    "counterfactual_weight": 3.0,
                                    "loss_weights": {**TRUNK_WEIGHTS, "relative_volume": 1.0},
                                    "gene_focus_weights": {"canopy_spread": 2, "branch_density": 2,
                                                           "trunk_thickness": 2, "root_canopy_allocation": 2}}),
}
METRICS = ("gene_response", "mean_iou", "worst_iou", "base_iou_style42", "dead_cases", "max_state", "mean_drift")


def base_config(recipe: str) -> dict:
    if recipe == "v2":
        config = load_config(ROOT / "configs/tree_family_v2.yaml")
    else:
        config = load_config(ROOT / "configs/tree_family.yaml")
        config.update(family_curriculum="variation")
    config.update(initialize_from_checkpoint=ablations.SPECIALIST, live_preview=False)
    return config


def interval(arm: list[Path], current: list[Path], field: str) -> str:
    pairs = ablations.paired_cases(arm, current, field)
    if not pairs:
        return "n/a"
    left, right = map(np.asarray, zip(*pairs))
    mean, low, high = paired_bootstrap_interval(left, right)
    return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def summarize(seeds: list[int], arms: list[str]) -> str:
    runs = {arm: [ROOT / "runs" / f"ARCH_{arm}_s{seed}" for seed in seeds] for arm in arms}
    lines = [f"# Gene-conditioning architectures (weeping, seeds {', '.join(map(str, seeds))})", "",
             "| Arm | Weights | Minutes | " + " | ".join(METRICS) + " |",
             "| --- | ---: | ---: | " + " | ".join("---:" for _ in METRICS) + " |"]
    for arm, found in runs.items():
        measured = [ablations.measure(run) for run in found]
        minutes = np.mean([json.loads((run / "metadata.json").read_text())["training_seconds"] / 60 for run in found])
        model = torch.load(found[0] / "checkpoints/latest.pt", map_location="cpu", weights_only=False)["model"]
        weights = f"{sum(tensor.numel() for tensor in model.values()):,}"
        lines.append(f"| `{arm}` | {weights} | {minutes:.1f} | " + " | ".join(
            f"{np.mean([values[key] for values in measured]):.3f}" for key in METRICS) + " |")
    lines += ["", "Differences from `current` (arm − current), paired over benchmark cases:", "",
              "| Arm | Gene response | Shape IoU |", "| --- | ---: | ---: |"]
    for arm in arms:
        if arm != "current":
            lines.append(f"| `{arm}` | {interval(runs[arm], runs['current'], 'gene_response')} | "
                         f"{interval(runs[arm], runs['current'], 'iou')} |")
    lines += ["", "Gene response per gene:", "", "| Gene | " + " | ".join(f"`{arm}`" for arm in arms) + " |",
              "| --- | " + " | ".join("---:" for _ in arms) + " |"]
    per_gene = {arm: [ablations.gene_responses(run) for run in found] for arm, found in runs.items()}
    for gene in per_gene["current"][0]:
        lines.append(f"| {gene} | " + " | ".join(
            f"{np.mean([values[gene] for values in per_gene[arm]]):.3f}" for arm in arms) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS),
                        help="arms to train (finished runs are reused); current is always included")
    args = parser.parse_args()
    arms = ["current", *[arm for arm in args.arms if arm != "current"]]
    configs = ROOT / "runs/ARCHITECTURE/configs"
    configs.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for arm in arms:
            recipe, change = ARMS[arm]
            run = ROOT / "runs" / f"ARCH_{arm}_s{seed}"
            ablations.train(run, {**base_config(recipe), **change, "seed": seed}, configs)
            values = ablations.measure(run)
            print(f"ARCH {run.name}: " + ", ".join(f"{key}={values[key]:.3f}" for key in METRICS), flush=True)
    summary = summarize(args.seeds, arms)
    (ROOT / "runs/ARCHITECTURE/summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

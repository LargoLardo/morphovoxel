"""Compare gene-conditioning architectures on the weeping tree at the same training budget.

    .venv/bin/python scripts/run_architecture.py              # seed 0
    .venv/bin/python scripts/run_architecture.py --seeds 0 1 2

Every arm is the ablations' pair_on recipe (configs/tree_family.yaml, variation
curriculum, 8,000 updates) from runs/ABL_specialist, and starts as exactly that
specialist's rule, so only the architecture differs:

  current    genes shift each first-layer unit (the published model)
  modulated  genes also scale each first-layer unit (gene_modulation: true)
  deeper     a second 64-unit hidden layer, inserted as the identity (hidden_layers: [64, 64])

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
ARMS = {
    "current": {},
    "modulated": {"gene_modulation": True},
    "deeper": {"hidden_layers": [64, 64], "deepen_initialization": True},
}
METRICS = ("gene_response", "mean_iou", "worst_iou", "base_iou_style42", "dead_cases", "max_state", "mean_drift")


def base_config() -> dict:
    config = load_config(ROOT / "configs/tree_family.yaml")
    config.update(family_curriculum="variation", initialize_from_checkpoint=ablations.SPECIALIST, live_preview=False)
    return config


def interval(arm: list[Path], current: list[Path], field: str) -> str:
    pairs = ablations.paired_cases(arm, current, field)
    if not pairs:
        return "n/a"
    left, right = map(np.asarray, zip(*pairs))
    mean, low, high = paired_bootstrap_interval(left, right)
    return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def summarize(seeds: list[int]) -> str:
    runs = {arm: [ROOT / "runs" / f"ARCH_{arm}_s{seed}" for seed in seeds] for arm in ARMS}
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
    for arm in ARMS:
        if arm != "current":
            lines.append(f"| `{arm}` | {interval(runs[arm], runs['current'], 'gene_response')} | "
                         f"{interval(runs[arm], runs['current'], 'iou')} |")
    lines += ["", "Gene response per gene:", "", "| Gene | " + " | ".join(f"`{arm}`" for arm in ARMS) + " |",
              "| --- | " + " | ".join("---:" for _ in ARMS) + " |"]
    per_gene = {arm: [ablations.gene_responses(run) for run in found] for arm, found in runs.items()}
    for gene in per_gene["current"][0]:
        lines.append(f"| {gene} | " + " | ".join(
            f"{np.mean([values[gene] for values in per_gene[arm]]):.3f}" for arm in ARMS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    configs = ROOT / "runs/ARCHITECTURE/configs"
    configs.mkdir(parents=True, exist_ok=True)
    base = base_config()
    for seed in args.seeds:
        for arm, change in ARMS.items():
            run = ROOT / "runs" / f"ARCH_{arm}_s{seed}"
            ablations.train(run, {**base, **change, "seed": seed}, configs)
            values = ablations.measure(run)
            print(f"ARCH {run.name}: " + ", ".join(f"{key}={values[key]:.3f}" for key in METRICS), flush=True)
    summary = summarize(args.seeds)
    (ROOT / "runs/ARCHITECTURE/summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

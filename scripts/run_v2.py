"""Train configs/tree_family_v2.yaml once per tree family and score each on the fixed benchmark.

    .venv/bin/python scripts/run_v2.py                  # seed 0, all four families
    .venv/bin/python scripts/run_v2.py --families conifer --seeds 0 1

Each family starts from the same specialist as its ablation arm, so V2_<family>_s<seed>
compares directly with ABL_<family>_pair_on_s<seed> (weeping: ABL_pair_on_s<seed>).
Finished steps are skipped; an interrupted run resumes from its latest checkpoint.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from morphovoxel.config import load_config, save_config

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("weeping", "conifer", "broad_canopy", "branching")


def specialist(family: str) -> str:
    return f"runs/ABL_specialist{'' if family == 'weeping' else '_' + family}/checkpoints/best.pt"


def train(run: Path, config: dict) -> None:
    metadata = run / "metadata.json"
    if metadata.is_file() and "training_seconds" in json.loads(metadata.read_text()):
        return
    latest = run / "checkpoints/latest.pt"
    if latest.is_file():
        step = int(torch.load(latest, map_location="cpu", weights_only=False)["step"])
        config.pop("initialize_from_checkpoint")
        config.update(resume=str(latest.relative_to(ROOT)), iterations=config["iterations"] - step)
        print(f"V2 resume {run.name} from step {step}", flush=True)
    elif run.exists():
        raise RuntimeError(f"{run} is incomplete and has no checkpoint; move it aside to retrain")
    path = ROOT / "runs/V2_CONFIGS" / f"{run.name}.yaml"
    save_config(config, path)
    print(f"V2 train {run.name}", flush=True)
    subprocess.run([sys.executable, "-m", "morphovoxel.train", "--config", str(path)], cwd=ROOT, check=True)


def benchmark(run: Path) -> dict:
    path = run / "benchmark.json"
    if not path.is_file():
        subprocess.run([sys.executable, "-m", "morphovoxel.benchmark", str(run / "checkpoints/latest.pt"),
                        "--output", str(path)], cwd=ROOT, check=True)
    return json.loads(path.read_text())["summary"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tree_family_v2.yaml")
    args = parser.parse_args()
    base = load_config(args.config)
    for seed in args.seeds:
        for family in args.families:
            name = f"V2_{family}_s{seed}"
            run = ROOT / "runs" / name
            train(run, {**base, "run_name": name, "runs_root": "runs", "seed": seed,
                        "initialize_from_checkpoint": specialist(family)})
            summary = benchmark(run)
            print(f"V2 {name}: " + ", ".join(f"{key}={summary[key]}" for key in (
                "fresh_passed", "failures", "mean_iou", "worst_iou", "max_state", "occupancy_violation", "gene_response")),
                flush=True)


if __name__ == "__main__":
    main()

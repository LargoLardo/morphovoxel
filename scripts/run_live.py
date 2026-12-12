"""Short live-edit fine-tunes of a website model, scored on live edits and the fixed benchmark.

    .venv/bin/python scripts/run_live.py --arms gt gt_lowlr ...

Every arm starts from runs/WEB_<family>_s0/checkpoints/latest.pt (the published website
model: steer_style + gene_modulation, pair_on recipe) with configs/tree_family.yaml and a
fresh optimizer and pool, as the ablations' ``live`` arm did. Runs are
runs/LIVE_<arm>[_i<iterations> unless 2,000]_<family>_s<seed>. In-training validation is off (validation_steps: 0);
each final latest.pt is scored with morphovoxel.benchmark (unchanged protocol) and
scripts/live_eval.py. Finished steps are skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ablations as ablations  # noqa: E402

from morphovoxel.config import load_config  # noqa: E402

ROOT = ablations.ROOT
ITERATIONS = 2000
ARMS = {
    # The existing gene_transition curriculum: 25% edits, 25% holds, 25% base, 25% variation.
    "gt": {"family_curriculum": "gene_transition"},
    "gt_lowlr": {"family_curriculum": "gene_transition", "learning_rate": 1e-4},
    # Variation continued alone, same budget: separates edit training from extra updates.
    "var": {"family_curriculum": "variation"},
    # Longer growth and persistence after each edit (ordinary batches keep 24-48 / 16-32).
    "gt_long": {"family_curriculum": "gene_transition", "transition_edit_rollout_steps": [48, 96],
                "transition_edit_persistence_steps": [32, 64]},
    # Twice the live edits, no holds; base and variation rehearsal unchanged.
    "gt_edit50": {"family_curriculum": "gene_transition",
                  "transition_batch_mix": {"neutral": .25, "variation": .25, "hold": 0., "edit": .5}},
    # Twice the variation rehearsal (fresh gene growth), fewer holds; edits unchanged.
    "gt_mix": {"family_curriculum": "gene_transition",
               "transition_batch_mix": {"neutral": .2, "variation": .4, "hold": .15, "edit": .25}},
    # A second 64-unit layer inserted as the identity (starts as the website rule), then edits.
    "gt_deep": {"family_curriculum": "gene_transition", "hidden_layers": [64, 64], "deepen_initialization": True},
    # gt_lowlr with varied rehearsal trees that live ~4x longer (reseeded 1 in 16 visits, not 1 in 4),
    # so fresh-grown varied trees are also trained to hold their shape at late ages.
    "gt_lowlr_old": {"family_curriculum": "gene_transition", "learning_rate": 1e-4,
                     "transition_variation_fresh_fraction": .0625},
}


def config_for(arm: str, family: str, seed: int, iterations: int) -> dict:
    config = load_config(ROOT / "configs/tree_family.yaml")
    config.update(initialize_from_checkpoint=f"runs/WEB_{family}_s0/checkpoints/latest.pt", live_preview=False,
                  iterations=iterations, seed=seed, validation_steps=0, validation_every=iterations)
    config.update(ARMS[arm])
    return config


def live(run: Path) -> dict:
    path = run / "live_eval.json"
    if not path.is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts/live_eval.py"), str(run), "--output", str(path)],
                       cwd=ROOT, check=True)
    entry = json.loads(path.read_text())[run.name]
    return {"protocol": entry["protocol"], "detail": entry["detail_512"]["summary"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), required=True)
    parser.add_argument("--family", default="weeping")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    configs = ROOT / "runs/LIVE/configs"
    configs.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        budget = "" if args.iterations == ITERATIONS else f"_i{args.iterations}"
        run = ROOT / "runs" / f"LIVE_{arm}{budget}_{args.family}_s{args.seed}"
        ablations.train(run, config_for(arm, args.family, args.seed, args.iterations), configs)
        if args.skip_eval:
            continue
        fresh = ablations.measure(run)
        edits = live(run)
        print(f"LIVE {run.name}: fresh " + json.dumps({k: round(v, 4) for k, v in fresh.items()})
              + " live " + json.dumps({k: round(v, 4) for k, v in edits["detail"].items() if isinstance(v, float)}), flush=True)


if __name__ == "__main__":
    main()

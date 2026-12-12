"""Paired differences (arm - baseline) on fresh growth and live edits, with bootstrap 95% intervals.

    .venv/bin/python scripts/live_compare.py runs/WEB_weeping_s0 runs/LIVE_gt_weeping_s0 [...]

Fresh: the fixed benchmark's cases (benchmark.json), as run_ablations.paired_cases pairs them.
Live: live_eval.json, edits matched by style, fire seed, gene and value (source 512), and
the benchmark's live sessions matched by style, fire seed, gene and phase.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ablations as ablations  # noqa: E402

from morphovoxel.metrics import paired_bootstrap_interval  # noqa: E402


def interval(pairs) -> str:
    if not pairs:
        return "n/a"
    left, right = map(np.asarray, zip(*pairs))
    mean, low, high = paired_bootstrap_interval(left, right)
    return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def live_rows(run: Path, baseline: Path | None = None) -> dict:
    path = run / "live_eval.json"
    if not path.is_file() and baseline is not None:
        path = baseline
    return json.loads(path.read_text())[run.name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("arms", nargs="+", type=Path)
    parser.add_argument("--baseline-live", type=Path, help="live_eval.json holding the baseline's results")
    args = parser.parse_args()
    base_live = live_rows(args.baseline, args.baseline_live)
    print("| Arm | Fresh gene response | Fresh shape IoU | Fresh base IoU | Live edit @96 | Live edit @1024 | "
          "Protocol +1 edit | Protocol return-to-base IoU |")
    print("|" + "---|" * 8)
    for arm in args.arms:
        cells = [interval(ablations.paired_cases([arm], [args.baseline], field, base_only=base))
                 for field, base in (("gene_response", False), ("iou", False), ("iou", True))]
        arm_live = live_rows(arm)
        key = lambda r: (r["style"], r["fire_seed"], r["gene"], r["value"])  # noqa: E731
        left = {key(r): r for r in arm_live["detail_512"]["rows"] if r["gene"] != "unchanged" and r["edited_voxels"]}
        right = {key(r): r for r in base_live["detail_512"]["rows"] if r["gene"] != "unchanged" and r["edited_voxels"]}
        for horizon in (96, 1024):
            cells.append(interval([(left[k][f"edit@{horizon}"], right[k][f"edit@{horizon}"]) for k in sorted(left.keys() & right.keys())]))
        trial = lambda t: (t["style_seed"], t["fire_seed"], t["gene"], t["phase"])  # noqa: E731
        left = {trial(t): t for t in arm_live["protocol_trials"]}
        right = {trial(t): t for t in base_live["protocol_trials"]}
        shared = sorted(left.keys() & right.keys())
        cells.append(interval([(left[k]["transition_edit_accuracy"], right[k]["transition_edit_accuracy"])
                               for k in shared if k[3] == "increase" and k[2] != "unchanged"]))
        cells.append(interval([(left[k]["target_iou"], right[k]["target_iou"]) for k in shared if k[3] == "return_base"]))
        print(f"| {arm.name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

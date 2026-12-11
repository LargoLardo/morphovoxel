"""Markdown tables from live_eval.py outputs (and benchmark.json for fresh growth).

    .venv/bin/python scripts/live_tables.py results/*.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fresh(run: str) -> dict:
    path = ROOT / "runs" / run / "benchmark.json"
    if not path.is_file():
        return {}
    report = json.loads(path.read_text())
    final = [row for row in report["rows"] if row["steps"] == 1024]
    base = [row["iou"] for row in final if row["case"] == "base" and row["style"] == 42]
    return {"gene_response": report["summary"]["gene_response"], "mean_iou": report["summary"]["mean_iou"],
            "worst_iou": report["summary"]["worst_iou"], "base_iou_style42": float(np.mean(base)),
            "dead": sum(row["volume"] == 0 and row["target_volume"] > 0 for row in final),
            "max_state": report["summary"]["max_state"]}


def fmt(value):
    return "" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--source", type=int, default=512)
    parser.add_argument("--per-gene", action="store_true")
    args = parser.parse_args()
    entries = {}
    for path in args.results:
        entries.update(json.loads(path.read_text()))
    key = f"detail_{args.source}"
    print("| Run | Fresh gene resp. | Fresh mean IoU | Base IoU s42 | Protocol +1 edit | Protocol -1 (reverse) | Protocol return | "
          "Protocol mean (benchmark's) | Pre-edit | Live @96 | Live @1024 | Fresh same genes | Reproduced | "
          "IoU live / fresh | Undo IoU (control) |")
    print("|" + "---|" * 15)
    for run, entry in entries.items():
        if key not in entry:
            continue
        s, p, f = entry[key]["summary"], entry.get("protocol", {}), fresh(run)
        print(f"| {run} | {fmt(f.get('gene_response'))} | {fmt(f.get('mean_iou'))} | {fmt(f.get('base_iou_style42'))} | "
              f"{fmt(p.get('increase', {}).get('edit_accuracy'))} | {fmt(p.get('reverse', {}).get('edit_accuracy'))} | "
              f"{fmt(p.get('return_base', {}).get('edit_accuracy'))} | {fmt(p.get('edit_accuracy_all'))} | "
              f"{fmt(s['pre_edit'])} | {fmt(s['edit@96'])} | {fmt(s['edit@1024'])} | {fmt(s['fresh_edit'])} | "
              f"{fmt(s['reproduced'])} | {fmt(s['iou@1024'])} / {fmt(s['fresh_iou'])} | "
              f"{fmt(s['undo_iou'])} ({fmt(s['control_undo_iou'])}) |")
    if any("add@1024" in entry.get(key, {}).get("summary", {}) for entry in entries.values()):
        print("\n| Run | grow: pre / live / fresh | clear: pre / live / fresh | recolour: pre / live / fresh |")
        print("|---|---|---|---|")
        for run, entry in entries.items():
            s = entry.get(key, {}).get("summary", {})
            if "add@1024" in s:
                print(f"| {run} | " + " | ".join(
                    f"{fmt(s[f'pre_{p}'])} / {fmt(s[f'{p}@1024'])} / {fmt(s[f'fresh_{p}'])}" for p in ("add", "remove", "recolour")) + " |")
    if args.per_gene:
        for run, entry in entries.items():
            if key not in entry:
                continue
            print(f"\n{run} per gene (pre / live@1024 / fresh, reproduced):\n")
            for gene, v in entry[key]["summary"]["per_gene"].items():
                print(f"- {gene} ({v['edited_voxels']:.0f} voxels): {fmt(v['pre_edit'])} / {fmt(v['edit@1024'])} / "
                      f"{fmt(v['fresh_edit'])}, {fmt(v['reproduced'])}")


if __name__ == "__main__":
    main()

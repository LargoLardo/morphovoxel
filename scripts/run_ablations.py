"""Train, benchmark, and summarize the weeping 16³ ablations, one run at a time.

First retrains the weeping specialist on the current target version (WEEPING_SPEC used
version 4), then starts every arm from its best.pt with configs/tree_family.yaml:
  pair_on / pair_off   variation, counterfactual_weight 1 vs 0, seeds 0-2
  rehearsal_off        variation without the dedicated base batches, seeds 0-2 (pair_on is "on")
  live                 gene_transition from each pair_on checkpoint, seeds 0-2
  magnitude_0.1 / _1   variation with loss_weights.magnitude 0.1 / 1 (0.01 is pair_on), seed 0
  voxel_weight         counterfactual_loss_mode changed_voxels: the paired loss's voxel weighting
                       without comparing pair members, seeds 0-2
  <family>_pair_on/off pair_on/pair_off for branching, conifer and broad_canopy, each from its
                       own retrained specialist, seeds 0-2 (seed-major order)

Each final latest.pt is scored on the fixed benchmark (morphovoxel.benchmark).
Live runs and their pair_on sources are also scored on the 32 weeping cases of the
gene-transition validation panel. Finished steps are skipped; an interrupted run
resumes from its latest checkpoint. Writes runs/ABLATIONS/summary.md and results.json
after every run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from morphovoxel.config import load_config, save_config
from morphovoxel.genomes import FAMILY_GENE_NAMES, TreeGenome
from morphovoxel.lab import LabSession
from morphovoxel.metrics import paired_bootstrap_interval
from morphovoxel.targets import make_tree_target
from morphovoxel.validation import ValidationCriteria, build_gene_transition_panel, validate_panel

ROOT = Path(__file__).resolve().parents[1]
SPECIALIST = "runs/ABL_specialist/checkpoints/best.pt"
SEEDS = (0, 1, 2)
FAMILIES = ("branching", "conifer", "broad_canopy")
METRICS = ("dead_cases", "gene_response", "mean_iou", "worst_iou", "base_iou_style42", "max_state", "mean_drift",
           "retention_iou_start", "retention_iou_end", "edit_accuracy", "destination_iou", "source_iou")


def plan() -> list[tuple[str, dict]]:
    specialist = load_config(ROOT / "configs/tree_specialist.yaml")
    specialist.update(iterations=8000, live_preview=False)
    def specialist_of(family: str) -> dict:
        return {**specialist, "tree_genome": {"family": family, "style_seed": 42, "genes": {}}}
    base = load_config(ROOT / "configs/tree_family.yaml")
    base.update(family_curriculum="variation", initialize_from_checkpoint=SPECIALIST, live_preview=False)
    runs = [("specialist", specialist_of("weeping"))]
    for seed in SEEDS:
        runs += [(f"pair_on_s{seed}", {**base, "seed": seed}),
                 (f"pair_off_s{seed}", {**base, "seed": seed, "counterfactual_weight": 0.0})]
    runs += [(f"rehearsal_off_s{seed}", {**base, "seed": seed, "base_rehearsal": False}) for seed in SEEDS]
    runs += [(f"live_s{seed}", {**base, "seed": seed, "family_curriculum": "gene_transition",
                                "initialize_from_checkpoint": f"runs/ABL_pair_on_s{seed}/checkpoints/latest.pt"})
             for seed in SEEDS]
    runs += [(f"magnitude_{weight:g}_s0", {**base, "seed": 0, "loss_weights": {**base["loss_weights"], "magnitude": weight}})
             for weight in (0.1, 1.0)]
    runs += [(f"voxel_weight_s{seed}", {**base, "seed": seed, "counterfactual_loss_mode": "changed_voxels"}) for seed in SEEDS]
    runs += [(f"specialist_{family}", specialist_of(family)) for family in FAMILIES]
    for seed in SEEDS:
        for family in FAMILIES:
            start = {**base, "seed": seed, "initialize_from_checkpoint": f"runs/ABL_specialist_{family}/checkpoints/best.pt"}
            runs += [(f"{family}_pair_on_s{seed}", start), (f"{family}_pair_off_s{seed}", {**start, "counterfactual_weight": 0.0})]
    return runs


def train(run: Path, config: dict, configs: Path) -> None:
    metadata = run / "metadata.json"
    if metadata.is_file() and "training_seconds" in json.loads(metadata.read_text()):
        return
    config = {**config, "run_name": run.name, "runs_root": "runs"}
    latest = run / "checkpoints/latest.pt"
    if latest.is_file():
        step = int(torch.load(latest, map_location="cpu", weights_only=False)["step"])
        config.pop("initialize_from_checkpoint", None)
        config.update(resume=str(latest.relative_to(ROOT)), iterations=config["iterations"] - step)
        print(f"ABLATION resume {run.name} from step {step}", flush=True)
    elif run.exists():
        raise RuntimeError(f"{run} is incomplete and has no checkpoint; move it aside to retrain")
    path = configs / f"{run.name}.yaml"
    save_config(config, path)
    print(f"ABLATION train {run.name}", flush=True)
    subprocess.run([sys.executable, "-m", "morphovoxel.train", "--config", str(path)], cwd=ROOT, check=True)


def benchmark(run: Path) -> dict:
    path = run / "benchmark.json"
    if path.is_file():
        # A report scored before the family's current targets describes a different task.
        from morphovoxel.targets.targets_3d import TREE_TARGET_SINCE
        report = json.loads(path.read_text())
        family = report.get("family") or "weeping"  # reports from before the field were all weeping
        if (report.get("protocol", {}).get("target_version") or 0) < TREE_TARGET_SINCE[family]:
            path.rename(path.with_name(f"benchmark_v{report['protocol'].get('target_version')}.json"))
    if not path.is_file():
        subprocess.run([sys.executable, "-m", "morphovoxel.benchmark", str(run / "checkpoints/latest.pt"),
                        "--output", str(path)], cwd=ROOT, check=True)
    return json.loads(path.read_text())


def edit_eval(run: Path) -> dict:
    """Live gene edits from a grown tree: 8 genes x 2 sizes x 2 directions, fixed seeds."""
    path = run / "edit_eval.json"
    if path.is_file():
        return json.loads(path.read_text())
    lab = LabSession.from_run(run, requested_checkpoint="latest.pt")
    panel = [case for case in build_gene_transition_panel(style_seeds=(0, 970806, 1941611, 2912417), fire_seeds=(100042, 74001))
             if case.genome.family == "weeping"]
    report = validate_panel(lab.model, panel, layout=lab.layout, world_size=16, steps=256, recovery_steps=64,
                            device=lab.device, criteria=ValidationCriteria(min_steps=256, min_recovery_steps=64))
    rows = [{"case": trial.case.case_id, **trial.metrics} for trial in report.trials]
    edited = [row["transition_edit_accuracy"] for row in rows if row.get("transition_edited_voxels", 0) > 0]
    result = {"rows": rows, "edited_cases": len(edited), "edit_accuracy": float(np.mean(edited)),
              "destination_iou": float(np.mean([row["target_iou"] for row in rows])),
              "source_iou": float(np.mean([row["source_target_iou"] for row in rows]))}
    path.write_text(json.dumps(result, indent=2))
    return result


def measure(run: Path) -> dict:
    report = benchmark(run)
    final = [row for row in report["rows"] if row["steps"] == 1024]
    values = {key: report["summary"][key] for key in ("gene_response", "mean_iou", "worst_iou", "max_state", "mean_drift")}
    values["base_iou_style42"] = float(np.mean([row["iou"] for row in final if row["case"] == "base" and row["style"] == 42]))
    # A dead seed never regrows; averages alone make a dead tree look like a weak one.
    values["dead_cases"] = sum(row["volume"] == 0 and row["target_volume"] > 0 for row in final)
    baseline, retention = run / "metrics/retention_baseline.json", run / "metrics/retention_validation.csv"
    if baseline.is_file() and retention.is_file():
        groups = json.loads(baseline.read_text())["baseline"]
        values["retention_iou_start"] = float(np.mean([group["target_iou"] for group in groups.values()]))
        rows = pd.read_csv(retention)
        values["retention_iou_end"] = float(rows[rows.step == rows.step.max()].target_iou.mean())
    return values


def paired_cases(left: list[Path], right: list[Path], field: str, *, base_only: bool = False,
                 alive_only: bool = False) -> list[tuple[float, float]]:
    """Match final benchmark cases by training seed, case, style and fire seed; one row per gene pair.

    ``alive_only`` drops cases whose tree died in either run; a gene pair is dropped if either member died."""
    def keep(row):
        if row["steps"] != 1024 or row[field] is None or (base_only and row["case"] != "base"):
            return False
        # Both members of a gene pair carry the same response; count the pair once.
        return field != "gene_response" or float(row["case"].rsplit(":", 1)[-1]) < 0

    def key(row):
        case = row["case"].replace(":-", ":") if field == "gene_response" else row["case"]
        return case, row["style"], row["fire_seed"]

    pairs = []
    for a, b in zip(left, right):
        reports = [json.loads((run / "benchmark.json").read_text())["rows"] for run in (a, b)]
        dead = {key(r) for rows in reports for r in rows if r["steps"] == 1024 and r["volume"] == 0 and r["target_volume"] > 0}
        rows = [{key(r): r[field] for r in report if keep(r) and not (alive_only and key(r) in dead)} for report in reports]
        pairs += [(rows[0][found], rows[1][found]) for found in sorted(rows[0].keys() & rows[1].keys())]
    return pairs


def edit_pairs(left: list[Path], right: list[Path]) -> list[tuple[float, float]]:
    """Match live-edit cases by training seed and case id; skip edits whose targets do not differ."""
    pairs = []
    for a, b in zip(left, right):
        rows = [{r["case"]: r["transition_edit_accuracy"] for r in json.loads((run / "edit_eval.json").read_text())["rows"]
                 if r.get("transition_edited_voxels", 0) > 0} for run in (a, b)]
        pairs += [(rows[0][key], rows[1][key]) for key in sorted(rows[0].keys() & rows[1].keys())]
    return pairs


def gene_responses(run: Path) -> dict[str, float]:
    """Mean final gene response per gene, counting each low/high benchmark pair once."""
    values: dict[str, list[float]] = {}
    for row in json.loads((run / "benchmark.json").read_text())["rows"]:
        if row["steps"] == 1024 and row["gene_response"] is not None and float(row["case"].rsplit(":", 1)[1]) < 0:
            values.setdefault(row["case"].split(":")[0], []).append(row["gene_response"])
    return {gene: float(np.mean(found)) for gene, found in values.items()}


def changed_voxels(family: str) -> dict[str, float]:
    """Mean voxels each gene changes between its benchmark pairs (both styles, ±0.5 and ±1)."""
    counts = {}
    for gene in FAMILY_GENE_NAMES:
        found = []
        for style in (42, 970806):
            base = TreeGenome(family=family, style_seed=style)
            for value in (1., .5):
                (low, low_materials), (high, high_materials) = (make_tree_target(base.with_values({gene: x}), 16) for x in (-value, value))
                found.append(float((((low > .5) != (high > .5)) | ((low > .5) & (high > .5) & (low_materials != high_materials))).sum()))
        counts[gene] = float(np.mean(found))
    return counts


def summarize(out: Path, results: dict[str, dict]) -> None:
    arms: dict[str, list[str]] = {}
    for name in results:
        arms.setdefault(name.rsplit("_s", 1)[0], []).append(name)
    lines = ["| Arm | n | " + " | ".join(METRICS) + " |", "|---|---:|" + "---:|" * len(METRICS)]
    for arm, names in arms.items():
        cells = []
        for metric in METRICS:
            values = [results[name][metric] for name in names if metric in results[name]]
            cells.append(f"{np.mean(values):.3f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.3f}" if values else "")
        lines.append(f"| {arm} | {len(names)} | " + " | ".join(cells) + " |")
    comparisons = [("pair_on", "pair_off", ("gene_response", "iou")), ("pair_on", "rehearsal_off", ("iou", "base iou")),
                   ("pair_on", "voxel_weight", ("gene_response", "iou")), ("voxel_weight", "pair_off", ("gene_response", "iou"))]
    comparisons += [(f"{family}_pair_on", f"{family}_pair_off", ("gene_response", "iou")) for family in FAMILIES]
    lines.append("\nPaired benchmark-case differences (left − right), bootstrap 95% CI across cases and seeds:\n")
    for left, right, fields in comparisons:
        seeds = sorted({name.rsplit("_s", 1)[1] for name in arms.get(left, [])} & {name.rsplit("_s", 1)[1] for name in arms.get(right, [])})
        if not seeds:
            continue
        # Dead seeds score zero and swamp a comparison, so arms with deaths are also compared on living trees.
        deaths = any(results[f"{arm}_s{s}"].get("dead_cases", 0) for arm in (left, right) for s in seeds)
        for field in fields:
            for alive_only in (False, True) if deaths else (False,):
                pairs = paired_cases([out.parent / f"ABL_{left}_s{s}" for s in seeds], [out.parent / f"ABL_{right}_s{s}" for s in seeds],
                                     field.split()[-1], base_only=field.startswith("base"), alive_only=alive_only)
                if not pairs:
                    continue
                mean, low, high = paired_bootstrap_interval(*zip(*pairs))
                label = f"{field}, both alive" if alive_only else field
                lines.append(f"- {left} − {right}, {label}: {mean:+.3f} [{low:+.3f}, {high:+.3f}] over {len(pairs)} cases, seeds {', '.join(seeds)}")
    seeds = [name.rsplit("_s", 1)[1] for name in arms.get("live", [])]
    if seeds:
        pairs = edit_pairs([out.parent / f"ABL_live_s{s}" for s in seeds], [out.parent / f"ABL_pair_on_s{s}" for s in seeds])
        mean, low, high = paired_bootstrap_interval(*zip(*pairs))
        lines.append(f"- live − pair_on, edit accuracy: {mean:+.3f} [{low:+.3f}, {high:+.3f}] over {len(pairs)} edits, seeds {', '.join(seeds)}")
    lines.append("\nPer-gene gain (left − right, mean over shared seeds) against voxels the gene changes:\n")
    for family, left, right in [("weeping", "pair_on", "pair_off"), ("weeping", "voxel_weight", "pair_off"), ("weeping", "pair_on", "voxel_weight"),
                                *((family, f"{family}_pair_on", f"{family}_pair_off") for family in FAMILIES)]:
        seeds = sorted({name.rsplit("_s", 1)[1] for name in arms.get(left, [])} & {name.rsplit("_s", 1)[1] for name in arms.get(right, [])})
        if not seeds:
            continue
        responses = [(gene_responses(out.parent / f"ABL_{left}_s{s}"), gene_responses(out.parent / f"ABL_{right}_s{s}")) for s in seeds]
        gains = {gene: float(np.mean([a[gene] - b[gene] for a, b in responses])) for gene in FAMILY_GENE_NAMES}
        counts = changed_voxels(family)
        ranks = [np.argsort(np.argsort([values[gene] for gene in FAMILY_GENE_NAMES])) for values in (counts, gains)]
        rho = float(np.corrcoef(*ranks)[0, 1])
        ordered = sorted(FAMILY_GENE_NAMES, key=counts.get)
        lines.append(f"- {left} − {right} ({family}, seeds {', '.join(seeds)}): Spearman {rho:+.2f}; "
                     + ", ".join(f"{gene} {counts[gene]:.0f}v {gains[gene]:+.2f}" for gene in ordered))
    lines.append("\nPer seed, in seed order:\n")
    for arm, names in arms.items():
        values = {metric: [results[name][metric] for name in names if metric in results[name]]
                  for metric in ("dead_cases", "gene_response", "mean_iou", "base_iou_style42", "max_state", "edit_accuracy")}
        lines.append(f"- {arm}: " + "; ".join(f"{metric} " + " / ".join(f"{value:.3f}" for value in found)
                                             for metric, found in values.items() if found))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=2))


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    out = ROOT / "runs" / "ABLATIONS"
    (out / "configs").mkdir(parents=True, exist_ok=True)
    results = {}
    for name, config in plan():
        run = ROOT / "runs" / f"ABL_{name}"
        train(run, config, out / "configs")
        if name.startswith("specialist"):
            continue  # The fixed benchmark scores gene models; the specialist is their shared start.
        results[name] = measure(run)
        if name.startswith("live_"):
            results[name].update({key: value for key, value in edit_eval(run).items() if key != "rows"})
            source = ROOT / "runs" / f"ABL_pair_on_s{name.rsplit('_s', 1)[1]}"
            results[f"pair_on_s{name.rsplit('_s', 1)[1]}"].update(
                {key: value for key, value in edit_eval(source).items() if key != "rows"})
        summarize(out, results)
        print(f"ABLATION done {name}: {json.dumps(results[name])}", flush=True)


if __name__ == "__main__":
    main()

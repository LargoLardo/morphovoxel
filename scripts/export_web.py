"""Export trained tree checkpoints for the web app in web/.

    .venv/bin/python scripts/export_web.py                  # writes web/public/models.json
    .venv/bin/python scripts/export_web.py --model conifer=runs/ABL_conifer_pair_on_s2

Only model weights and a few benchmark numbers are written: no optimizer state,
pools or paths outside the run name. web/src/nca/ runs the same update rule, on
the visitor's GPU (gpu.js) or CPU (cpu.js).
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from morphovoxel.genomes import TREE_FAMILIES, TREE_GENE_SPECS, TREE_STYLE_PHASE_SCALE, TreeGenome
from morphovoxel.lab import LabSession
from morphovoxel.model_3d import NeuralCA3D
from morphovoxel.targets.targets_3d import TREE_TARGET_SINCE

ROOT = Path(__file__).resolve().parents[1]
# Steered, gene-modulated models, one per family from that family's specialist: 16 hidden
# channels and two 128-unit layers, 28,000 gene updates with the rate decayed over the
# last quarter. Each beat the previously published model on gene response and shape IoU
# (reports/architecture.md). The Facing slider turns them.
DEFAULT_MODELS = {family: f"runs/F28_w128x2_gene_{family}" for family in TREE_FAMILIES}
# Branching uses one 128-unit layer: its two-layer network keeps growing after about 1,300
# steps (a hidden value climbs until it sets off new growth); the one-layer pair stays put,
# grows as well and remodels better.
DEFAULT_MODELS["branching"] = "runs/F28_w128x1_gene_branching"
# The network the app switches to once genes change on a grown tree. Trained on live
# edits, it remodels far better than the growth network, but grows worse from a seed;
# the two together keep both (reports/architecture.md, "Two networks per tree").
DEFAULT_EDIT_MODELS = {family: f"runs/F28_w128x2_live_{family}" for family in TREE_FAMILIES}
DEFAULT_EDIT_MODELS["branching"] = "runs/F28_w128x1_live_branching"
# 2: models may carry `steer` (style-steered perception, which the app's orientation
# turns) and `gene_scale` (the first layer's genome-dependent scale).
# 3: models may carry `edit`, a second network of the same shape for remodelling.
FORMAT_VERSION = 3


def _b64(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    return base64.b64encode(array.tobytes()).decode("ascii")


def _report(run: Path) -> dict | None:
    path = run / "benchmark.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _benchmark(report: dict) -> dict:
    rows = report["rows"]
    horizon = max(row["steps"] for row in rows)
    final = [row for row in rows if row["steps"] == horizon]
    base = [row["iou"] for row in final if row["case"] == "base" and row["style"] == 42]
    return {
        "steps": horizon,
        "growths": len(final),
        "base_iou": round(float(np.mean(base)), 3) if base else None,
        "mean_iou": round(float(np.mean([row["iou"] for row in final])), 3),
        "gene_response": round(float(report["summary"]["gene_response"]), 3),
        "dead": sum(1 for row in final if row["volume"] == 0),
    }


def model_layers(model: NeuralCA3D) -> list[dict]:
    """The per-voxel network as dense layers: weight rows are [out][in], ReLU between."""
    convs = [layer for layer in model.update if isinstance(layer, torch.nn.Conv3d)]
    return [{
        "in": layer.in_channels,
        "out": layer.out_channels,
        "relu": index < len(convs) - 1,
        "weight": _b64(layer.weight[:, :, 0, 0, 0]),
        "bias": _b64(layer.bias),
    } for index, layer in enumerate(convs)]


def model_extras(model: NeuralCA3D) -> dict:
    """Steering and the first layer's gene scale (weight rows [out][genome]), when the model has them."""
    extras = {"steer": bool(model.steer_style)}
    if model.gene_modulation:
        extras["gene_scale"] = {"weight": _b64(model.gene_scale.weight), "bias": _b64(model.gene_scale.bias)}
    return extras


def export_model(run: Path, family: str) -> dict:
    # Export the checkpoint the benchmark scored, so the published numbers describe these weights.
    report = _report(run)
    checkpoint = Path(report["checkpoint"]).name if report else "latest.pt"
    session = LabSession.from_run(run, requested_device="cpu", requested_checkpoint=checkpoint)
    if report and report["sha256"] != session.checkpoint_sha256:
        raise ValueError(f"{run.name}: {checkpoint} changed after benchmark.json was written; re-run the benchmark")
    scored_on = (report or {}).get("protocol", {}).get("target_version")
    if report and (scored_on or 0) < TREE_TARGET_SINCE[family]:
        raise ValueError(f"{run.name}: benchmark.json was scored on target version {scored_on}, but {family} targets "
                         f"changed in version {TREE_TARGET_SINCE[family]}; train or re-benchmark on the current targets")
    model = session.model
    if not isinstance(model, NeuralCA3D) or model.context_channels:
        raise ValueError(f"{run.name}: the web app runs single-family gene models without environment context")
    if model.state_clamp is not None:
        raise ValueError(f"{run.name}: the web app does not run state_clamp models yet")
    if session.active_tree_genome is None or session.active_tree_genome.family != family:
        raise ValueError(f"{run.name} is not a {family} model")
    trained = [spec.name for spec in TREE_GENE_SPECS
               if spec.stage == "family" or bool(session.config.get("train_light_tropism", False))]
    return {
        "family": family,
        "run": run.name,
        "checkpoint": session.checkpoint_name,
        "sha256": session.checkpoint_sha256,
        "fire_rate": model.fire_rate,
        "trained_genes": trained,
        "layers": model_layers(model),
        **model_extras(model),
        "benchmark": _benchmark(report) if report else None,
    }


def _shape(model: dict) -> tuple:
    return ([(layer["in"], layer["out"], layer["relu"]) for layer in model["layers"]],
            model["steer"], "gene_scale" in model)


def export_edit_model(run: Path, family: str, growth: dict) -> dict:
    """The remodelling network, which must run in the growth network's place unchanged."""
    model = export_model(run, family)
    if _shape(model) != _shape(growth) or model["fire_rate"] != growth["fire_rate"]:
        raise ValueError(f"{run.name}: the edit network must have the growth network's shape, steering and gene scale")
    keep = ("run", "checkpoint", "sha256", "fire_rate", "layers", "steer", "gene_scale", "benchmark")
    edit = {key: model[key] for key in keep if key in model}
    # Measured with both networks: grown by the growth network, remodelled by this one.
    measured = run / "live_two_models.json"
    if measured.is_file():
        summary = json.loads(measured.read_text(encoding="utf-8"))["summary"]
        edit["live_edit"] = round(float(summary["edit@1024"]), 3)
        edit["live_edit_unchanged"] = round(float(summary["pre_edit"]), 3)
    return edit


def export(models: dict[str, str], edits: dict[str, str] | None = None) -> dict:
    layout = None
    exported = {}
    for family in set(edits or {}) - set(models):
        raise ValueError(f"edit network for {family!r} without a growth network")
    for family, run in models.items():
        if family not in TREE_FAMILIES:
            raise ValueError(f"unknown family {family!r}")
        session = LabSession.from_run(ROOT / run, requested_device="cpu")
        shape = (session.shape, session.layout.materials, session.layout.hidden, int(session.config.get("seed_size", 1) or 1))
        if layout is not None and shape != layout:
            raise ValueError("every exported model must share one world shape and state layout")
        if float(session.config.get("seed_noise", 0) or 0):
            raise ValueError("seed noise is not supported by the web app")
        layout = shape
        exported[family] = export_model(ROOT / run, family)
        if (edits or {}).get(family):
            edit_session = LabSession.from_run(ROOT / edits[family], requested_device="cpu")
            if (edit_session.shape, edit_session.layout.materials, edit_session.layout.hidden) != shape[:3]:
                raise ValueError(f"{edits[family]}: the edit network must share the growth network's state layout")
            exported[family]["edit"] = export_edit_model(ROOT / edits[family], family, exported[family])
    (world, *_), materials, hidden, seed_size = layout
    return {
        "format": FORMAT_VERSION,
        "world": world,
        "materials": materials,
        "hidden": hidden,
        "channels": 1 + materials + hidden,
        "seed_size": seed_size,
        "living_threshold": 0.1,
        "genome": {
            "families": list(TREE_FAMILIES),
            "genes": [{"name": spec.name, "label": spec.label, "min": spec.minimum, "max": spec.maximum,
                       "default": spec.default} for spec in TREE_GENE_SPECS],
            "style_features": TreeGenome.MODEL_STYLE_FEATURES,
            "style_phase_scale": TREE_STYLE_PHASE_SCALE,
            "default_style_seed": 42,
        },
        "models": exported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", default=[], metavar="FAMILY=RUN",
                        help="replace one family's run (repeatable)")
    parser.add_argument("--edit", action="append", default=[], metavar="FAMILY=RUN",
                        help="replace one family's remodelling run, or drop it with FAMILY= (repeatable)")
    parser.add_argument("--output", type=Path, default=ROOT / "web/public/models.json")
    args = parser.parse_args()
    models, edits = dict(DEFAULT_MODELS), dict(DEFAULT_EDIT_MODELS)
    for item in args.model:
        family, _, run = item.partition("=")
        models[family] = run
    for item in args.edit:
        family, _, run = item.partition("=")
        edits[family] = run
    payload = export(models, {family: run for family, run in edits.items() if run})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KiB)")
    for family, model in payload["models"].items():
        print(f"  {family:13} {model['run']:32} {model['benchmark']}")
        if "edit" in model:
            print(f"  {'':13} edit: {model['edit']['run']:26} live edit {model['edit'].get('live_edit')}")


if __name__ == "__main__":
    main()

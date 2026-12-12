"""The web app in web/ must run the same update rule as PyTorch, on the CPU and on WebGPU.

The WebGPU cases need a GPU and Google's Dawn build for Node, which is large, so it
is not a dependency of the app. To run them: ``cd web && npm install --no-save webgpu``
(or point MORPHOVOXEL_WEBGPU at an installed ``webgpu`` package directory).
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from morphovoxel.genomes import TREE_FAMILIES, TreeGenome
from morphovoxel.model_3d import NeuralCA3D
from morphovoxel.seeding import seed_state
from morphovoxel.state import StateLayout

ROOT = Path(__file__).resolve().parents[1]
NCA = ROOT / "web/src/nca"
spec = importlib.util.spec_from_file_location("export_web", ROOT / "scripts/export_web.py")
export_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_web)


def _b64(array: torch.Tensor) -> str:
    return base64.b64encode(array.detach().contiguous().numpy().astype("<f4").tobytes()).decode()


def _node(tmp_path: Path, script: str, payload: dict) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    (tmp_path / "input.json").write_text(json.dumps(payload))
    # web/package.json declares ES modules, so the app's files import as they are.
    (tmp_path / "run.mjs").write_text(
        "import { readFileSync, writeFileSync } from 'node:fs';\n"
        "const input = JSON.parse(readFileSync(new URL('./input.json', import.meta.url)));\n"
        f"const nca = await import({json.dumps((NCA / 'index.js').as_uri())});\n"
        # A file, not stdout: exiting (which Dawn needs) can cut off piped output.
        "const done = (value) => { writeFileSync(new URL('./output.json', import.meta.url), JSON.stringify(value)); process.exit(0); };\n"
        + script
    )
    subprocess.run([node, str(tmp_path / "run.mjs")], check=True, capture_output=True, text=True, timeout=300)
    return json.loads((tmp_path / "output.json").read_text())


def _webgpu_package() -> Path | None:
    for candidate in (os.environ.get("MORPHOVOXEL_WEBGPU"), ROOT / "web/node_modules/webgpu"):
        if candidate and (Path(candidate) / "index.js").is_file():
            return Path(candidate)
    return None


def _manifest(model: NeuralCA3D, layout: StateLayout) -> dict:
    genome = {
        "families": list(TREE_FAMILIES),
        "genes": [{"name": s.name, "min": s.minimum, "max": s.maximum, "default": s.default}
                  for s in export_web.TREE_GENE_SPECS],
        "style_features": TreeGenome.MODEL_STYLE_FEATURES,
        "style_phase_scale": export_web.TREE_STYLE_PHASE_SCALE,
    }
    return {
        "world": 8, "materials": layout.materials, "hidden": layout.hidden, "channels": layout.channels,
        "seed_size": 1, "living_threshold": 0.1, "genome": genome,
        "model": {"fire_rate": model.fire_rate, "layers": export_web.model_layers(model), **export_web.model_extras(model)},
    }


# Network shapes and options the app must run: (hidden_layers, steer_style, gene_modulation).
MODELS = [(None, False, False), ([24, 16], False, False), (None, True, False), ([24, 16], True, True)]
MODEL_IDS = ["plain", "deep", "steered", "steered-scaled"]


def _scenario(hidden_layers, steer=False, scaled=False):
    """Four PyTorch steps from a busy random state, with the update masks they used."""
    torch.manual_seed(0)
    layout = StateLayout(4, 8)
    model = NeuralCA3D(layout.channels, 32, TreeGenome.model_size(), 0.5, hidden_layers=hidden_layers,
                       steer_style=steer, gene_modulation=scaled).eval()
    with torch.no_grad():
        model.update[-1].weight.normal_(std=0.2)  # untrained heads barely move the state
        if scaled:  # starts at zero, which would leave the scale untested
            model.gene_scale.weight.normal_(std=0.3)
            model.gene_scale.bias.normal_(std=0.3)
    genome = TreeGenome("conifer", (0.4, -0.2, 0.9, -1.0, 0.1, 0.0, 0.3, 0.0, -0.5), style_seed=1234567)
    vector = genome.model_vector()[None]
    state = seed_state(1, 8, layout, dimensions=3)
    state[:, :, 2:6, 2:6, 2:6] += torch.rand(1, layout.channels, 4, 4, 4) * 0.8
    masks, expected = [], []
    with torch.no_grad():
        for _ in range(4):
            fire = torch.rand(1, 1, 8, 8, 8) <= 0.5
            masks.append(fire.flatten().int().tolist())
            expected.append(model(state if not expected else expected[-1], vector, fire_mask=fire))
    # The last state must have both living and dead cells, so the masks are exercised.
    occupancy = expected[-1][0, 0]
    assert 0 < int((occupancy != 0).sum()) < occupancy.numel()
    payload = {
        "manifest": _manifest(model, layout), "genes": genome.values, "style": genome.style_seed,
        "state": _b64(state), "masks": masks,
    }
    return payload, vector, expected


def _assert_matches(result, vector, expected):
    np.testing.assert_allclose(result["vector"], vector[0].numpy(), atol=1e-7)
    assert len(result["states"]) == len(expected)
    for got, want in zip(result["states"], expected):
        np.testing.assert_allclose(np.asarray(got, dtype=np.float32), want.flatten().numpy(), atol=2e-5)


@pytest.mark.parametrize("options", MODELS, ids=MODEL_IDS)
def test_javascript_steps_match_pytorch(tmp_path, options):
    payload, vector, expected = _scenario(*options)
    result = _node(tmp_path, """
const world = new nca.World(input.manifest, input.manifest.model);
const vector = nca.genomeVector(input.manifest, 'conifer', input.genes, input.style);
world.setGenome(vector);
world.state.set(nca.decode(input.state));
const states = input.masks.map((mask) => { world.step(Uint8Array.from(mask)); return Array.from(world.state); });
done({ vector: Array.from(vector), states });
""", payload)
    _assert_matches(result, vector, expected)


@pytest.mark.parametrize("options", MODELS, ids=MODEL_IDS)
def test_webgpu_steps_match_pytorch(tmp_path, options):
    package = _webgpu_package()
    if package is None:
        pytest.skip("Dawn for Node is not installed: cd web && npm install --no-save webgpu")
    payload, vector, expected = _scenario(*options)
    payload["webgpu"] = (package / "index.js").as_uri()
    result = _node(tmp_path, """
const { create, globals } = await import(input.webgpu);
Object.assign(globalThis, globals);
const context = await nca.requestGpu(create([]));
if (!context) { done({ skip: 'no GPU adapter' }); }
const world = await nca.GpuWorld.create(context, input.manifest, input.manifest.model);
const vector = nca.genomeVector(input.manifest, 'conifer', input.genes, input.style);
world.setGenome(vector);
world.state.set(nca.decode(input.state));
world.markDirty();
const states = [];
for (const mask of input.masks) {
  await world.advance(1, { fire: [Uint8Array.from(mask)] });
  states.push(Array.from(world.state));
}
done({ vector: Array.from(vector), states, backend: world.backend });
""", payload)
    if "skip" in result:
        pytest.skip(result["skip"])
    assert result["backend"] == "webgpu", "the GPU world fell back to the CPU"
    _assert_matches(result, vector, expected)


def test_javascript_orientation_turns_a_steered_tree_exactly_by_a_quarter(tmp_path):
    """Facing a quarter turn further grows the same tree turned by a quarter (+x to +y)."""
    payload, _, _ = _scenario([24, 16], steer=True, scaled=True)
    shape = (1, payload["manifest"]["channels"], 8, 8, 8)
    state = torch.from_numpy(np.frombuffer(base64.b64decode(payload["state"]), dtype="<f4").copy()).reshape(shape)
    turn = lambda tensor: torch.rot90(tensor, -1, dims=(-2, -1))
    payload["turned_state"] = _b64(turn(state))
    payload["turned_masks"] = [turn(torch.tensor(mask).reshape(8, 8, 8)).flatten().tolist() for mask in payload["masks"]]
    result = _node(tmp_path, """
const grow = (state, masks, orientation) => {
  const world = new nca.World(input.manifest, input.manifest.model);
  world.setGenome(nca.genomeVector(input.manifest, 'conifer', input.genes, input.style));
  world.setOrientation(orientation);
  world.state.set(nca.decode(state));
  return masks.map((mask) => { world.step(Uint8Array.from(mask)); return Array.from(world.state); });
};
done({
  facing: grow(input.state, input.masks, 0),
  turned: grow(input.turned_state, input.turned_masks, Math.PI / 2),
  unturned: grow(input.turned_state, input.turned_masks, 0),
});
""", payload)
    for facing, turned, unturned in zip(result["facing"], result["turned"], result["unturned"]):
        want = turn(torch.tensor(facing, dtype=torch.float32).reshape(shape)).flatten().numpy()
        np.testing.assert_allclose(np.asarray(turned, dtype=np.float32), want, atol=2e-5)
    # Without the orientation the turned tree reads its gradients in the wrong frame.
    assert np.abs(np.asarray(result["unturned"][-1]) - want).max() > 1e-3


def test_webgpu_orientation_matches_the_cpu(tmp_path):
    package = _webgpu_package()
    if package is None:
        pytest.skip("Dawn for Node is not installed: cd web && npm install --no-save webgpu")
    payload, _, _ = _scenario([24, 16], steer=True, scaled=True)
    payload["webgpu"] = (package / "index.js").as_uri()
    result = _node(tmp_path, """
const { create, globals } = await import(input.webgpu);
Object.assign(globalThis, globals);
const context = await nca.requestGpu(create([]));
if (!context) { done({ skip: 'no GPU adapter' }); }
const vector = nca.genomeVector(input.manifest, 'conifer', input.genes, input.style);
const fire = input.masks.map((mask) => Uint8Array.from(mask));
const grow = async (world, turn) => {
  world.setGenome(vector);
  world.state.set(nca.decode(input.state));
  world.markDirty?.();
  await world.advance(2, { fire: fire.slice(0, 2) });
  world.setOrientation(turn);  // turned mid-growth: the GPU must pick it up
  await world.advance(2, { fire: fire.slice(2) });
  return Array.from(world.state);
};
const gpu = await nca.GpuWorld.create(context, input.manifest, input.manifest.model);
done({
  gpu: await grow(gpu, 1.1),
  cpu: await grow(new nca.World(input.manifest, input.manifest.model), 1.1),
  still: await grow(new nca.World(input.manifest, input.manifest.model), 0),
  backend: gpu.backend,
});
""", payload)
    if "skip" in result:
        pytest.skip(result["skip"])
    assert result["backend"] == "webgpu"
    np.testing.assert_allclose(result["gpu"], result["cpu"], atol=2e-5)
    assert np.abs(np.asarray(result["cpu"]) - np.asarray(result["still"])).max() > 1e-3  # the turn mattered


def test_webgpu_batches_match_single_steps(tmp_path):
    """Several steps in one GPU submit must equal the same steps run one at a time."""
    package = _webgpu_package()
    if package is None:
        pytest.skip("Dawn for Node is not installed: cd web && npm install --no-save webgpu")
    payload, _, _ = _scenario(None)
    payload["webgpu"] = (package / "index.js").as_uri()
    result = _node(tmp_path, """
const { create, globals } = await import(input.webgpu);
Object.assign(globalThis, globals);
const context = await nca.requestGpu(create([]));
if (!context) { done({ skip: 'no GPU adapter' }); }
const grow = async (batch) => {
  const world = await nca.GpuWorld.create(context, input.manifest, input.manifest.model, { seed: 5 });
  world.setGenome(nca.genomeVector(input.manifest, 'conifer', input.genes, input.style));
  world.plant();
  while (world.steps < 60) await world.advance(Math.min(batch, 60 - world.steps));
  return { state: Array.from(world.state), steps: world.steps };
};
done({ one: await grow(1), many: await grow(60) });
""", payload)
    if "skip" in result:
        pytest.skip(result["skip"])
    assert result["one"]["steps"] == result["many"]["steps"] == 60
    np.testing.assert_array_equal(result["one"]["state"], result["many"]["state"])


def test_javascript_seed_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    layout = StateLayout(4, 8)
    model = NeuralCA3D(layout.channels, 16, TreeGenome.model_size(), 0.5).eval()
    result = _node(tmp_path, """
const world = new nca.World(input.manifest, input.manifest.model);
world.plant();
done(Array.from(world.state));
""", {"manifest": _manifest(model, layout)})
    np.testing.assert_array_equal(np.asarray(result, dtype=np.float32), seed_state(1, 8, layout, dimensions=3).flatten().numpy())


def test_published_models_are_complete():
    manifest = json.loads((ROOT / "web/public/models.json").read_text())
    assert manifest["format"] == export_web.FORMAT_VERSION
    assert set(manifest["models"]) == set(TREE_FAMILIES)
    assert [gene["name"] for gene in manifest["genome"]["genes"]] == [s.name for s in export_web.TREE_GENE_SPECS]
    for model in manifest["models"].values():
        _check_published_network(model, manifest)
        if "edit" in model:  # the app runs it in the growth network's world
            edit = model["edit"]
            assert [(l["in"], l["out"], l["relu"]) for l in edit["layers"]] == \
                [(l["in"], l["out"], l["relu"]) for l in model["layers"]]
            assert edit["steer"] == model["steer"] and ("gene_scale" in edit) == ("gene_scale" in model)
            assert edit["fire_rate"] == model["fire_rate"]
            _check_published_network(edit, manifest)


def _check_published_network(model, manifest):
    genome_size = TreeGenome.model_size()
    layers = model["layers"]
    assert layers[0]["in"] == manifest["channels"] * 5 + genome_size
    assert layers[-1]["out"] == manifest["channels"] and not layers[-1]["relu"]
    for layer in layers:
        weights = np.frombuffer(base64.b64decode(layer["weight"]), dtype="<f4")
        assert weights.size == layer["in"] * layer["out"] and np.isfinite(weights).all()
        assert np.frombuffer(base64.b64decode(layer["bias"]), dtype="<f4").size == layer["out"]
    if "gene_scale" in model:
        scale = model["gene_scale"]
        assert np.frombuffer(base64.b64decode(scale["weight"]), dtype="<f4").size == layers[0]["out"] * genome_size
        assert np.frombuffer(base64.b64decode(scale["bias"]), dtype="<f4").size == layers[0]["out"]
    checkpoint = ROOT / "runs" / model["run"] / "checkpoints" / model["checkpoint"]
    if checkpoint.is_file():  # runs/ is local only; CI checks the structure above
        # The published weights are the checkpoint's (whatever targets its benchmark used:
        # export_model refuses to publish a score from superseded targets, tested elsewhere).
        from morphovoxel.lab import LabSession

        session = LabSession.from_run(checkpoint.parents[1], requested_device="cpu",
                                      requested_checkpoint=model["checkpoint"])
        assert session.checkpoint_sha256 == model["sha256"]
        exported = {"layers": export_web.model_layers(session.model), **export_web.model_extras(session.model)}
        assert {key: exported.get(key) for key in ("layers", "steer", "gene_scale")} == \
            {key: model.get(key) for key in ("layers", "steer", "gene_scale")}

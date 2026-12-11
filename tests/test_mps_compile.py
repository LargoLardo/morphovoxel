"""Compiled Metal kernels: same training maths as eager, and every preset's losses compile.

Training on an Apple GPU compiles the perception stencil, the step's elementwise
tail and the losses. Large fused kernels can exceed Metal's 31-buffer argument
limit, and a new loss term changes the fused graph, so each preset's loss weights
are compiled and differentiated here rather than first failing inside a run.
"""
from pathlib import Path

import pytest
import torch

from morphovoxel.config import load_config
from morphovoxel.perception_3d import MPS_COMPILE, mps_training
from morphovoxel.state import StateLayout
from morphovoxel.training import losses

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and MPS_COMPILE), reason="needs an Apple GPU with compilation on",
)
PRESETS = sorted(path for path in (ROOT / "configs").glob("*.yaml") if load_config(path).get("loss_weights"))


def _batch(layout, batch=8, size=16):
    generator = torch.Generator().manual_seed(3)
    state = torch.rand(batch, layout.channels, size, size, size, generator=generator) * 6 - 1
    target = (torch.rand(batch, size, size, size, generator=generator) > .8).float()
    material = torch.randint(1, layout.materials, (batch, size, size, size), generator=generator) * target.long()
    return state.to("mps"), target.to("mps"), material.to("mps")


def _losses(state, target, material, layout, weights):
    prepared = losses.prepare_morphology_targets(target, material)
    total, _ = losses.morphology_loss(state, target, material, layout, weights, prepared_targets=prepared)
    penalty = losses.StateTrajectoryPenalty(4.0)
    penalty(0, state)
    pair = losses.counterfactual_loss(state, target, layout, material, informative_only=True)
    return total + penalty.value() + pair


# Opt-in terms no preset uses yet, on top of the newest preset's weights.
OPT_IN = {"cldice": 1.0}


@pytest.mark.parametrize("preset", [*PRESETS, "opt_in"], ids=[*(path.stem for path in PRESETS), "opt_in"])
def test_each_presets_losses_compile_and_match_eager_on_metal(preset, monkeypatch):
    if preset == "opt_in":
        weights = {**load_config(ROOT / "configs/tree_family_v3.yaml")["loss_weights"], **OPT_IN}
    else:
        weights = load_config(preset)["loss_weights"]
    layout = StateLayout(materials=4, hidden=8)
    state, target, material = _batch(layout)
    results = []
    for compiled in (True, False):
        if not compiled:
            monkeypatch.setattr(losses, "mps_training", lambda state: False)
        leaf = state.clone().requires_grad_()
        assert losses.mps_training(leaf) is compiled
        value = _losses(leaf, target, material, layout, weights)
        value.backward()
        results.append((value.detach(), leaf.grad))
    (compiled_value, compiled_grad), (eager_value, eager_grad) = results
    torch.testing.assert_close(compiled_value, eager_value, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(compiled_grad, eager_grad, rtol=1e-4, atol=1e-7)


def test_compiled_kernels_are_for_training_only():
    state = torch.zeros(1, 13, 4, 4, 4, device="mps")
    assert mps_training(state)
    with torch.no_grad():
        assert not mps_training(state)
    assert not mps_training(state.cpu())


def test_shifted_max_is_exactly_the_max_pool():
    from morphovoxel.model_3d import _max_pool, _shifted_max
    values = torch.randn(3, 2, 5, 6, 7, generator=torch.Generator().manual_seed(0)) - 1  # mostly negative
    assert torch.equal(_shifted_max(values), _max_pool(values))


def test_compiled_living_update_matches_eager_bit_for_bit():
    from morphovoxel.model_3d import _living_update, _metal_living_update
    from morphovoxel.perception_3d import compiled
    generator = torch.Generator().manual_seed(4)
    alive = torch.rand(4, 1, 8, 8, 8, generator=generator) > .7
    state = (torch.rand(4, 13, 8, 8, 8, generator=generator) * alive).to("mps").requires_grad_()
    delta = (torch.randn(4, 13, 8, 8, 8, generator=generator) * .1).to("mps").requires_grad_()
    fire = (torch.rand(4, 1, 8, 8, 8, generator=generator) < .5).to("mps")
    weight = torch.randn(4, 13, 8, 8, 8, generator=generator).to("mps")
    results = []
    for function in (compiled(_metal_living_update), _living_update):
        updated = function(state, delta, fire)
        results.append((updated.detach(), *torch.autograd.grad((updated * weight).sum(), (state, delta))))
    for compiled_value, eager_value in zip(*results):
        assert torch.equal(compiled_value, eager_value)

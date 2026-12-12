"""Opt-in Metal kernels for the training step's network: same step, same gradients, safe fallback."""
import os

import pytest
import torch

from morphovoxel import metal_fused
from morphovoxel.model_3d import NeuralCA3D

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
# (hidden channels, hidden layers, gene modulation)
SHAPES = [(8, [64, 64], True), (16, [128, 128], True), (8, [128], True), (8, [64, 64], False)]


def _rollout(model, state, genome, fires):
    """A short training rollout as the trainer runs it: prepared conditioning, then a loss."""
    prepared = model.prepare_conditioning(genome, state.new_empty((state.shape[0], 0, 1, 1, 1)))
    model.zero_grad(set_to_none=True)
    for fire in fires:
        state = model(state, genome, fire_mask=fire, prepared_conditioning=prepared)
    (state[:, 0].square().mean() + 0.1 * state[:, 1:].square().mean()).backward()
    return state.detach(), {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def _case(hidden, layers, scaled):
    torch.manual_seed(0)
    channels = 1 + 4 + hidden
    model = NeuralCA3D(channels, layers[0], 15, 0.5, hidden_layers=layers, steer_style=True,
                       gene_modulation=scaled).to("mps")
    with torch.no_grad():
        model.update[-1].weight.normal_(std=0.05)
        if scaled:
            model.gene_scale.weight.normal_(std=0.2)
    generator = torch.Generator().manual_seed(1)
    state = torch.zeros(2, channels, 16, 16, 16)
    state[:, :, 4:10, 5:11, 2:12] = torch.rand(2, channels, 6, 6, 10, generator=generator)
    genome = torch.rand(2, 15, generator=generator) * 2 - 1
    fires = [torch.rand(2, 1, 16, 16, 16, generator=generator) < 0.5 for _ in range(6)]
    return model, state.to("mps"), genome.to("mps"), [fire.to("mps") for fire in fires]


def test_off_unless_asked():
    assert metal_fused.ENABLED == (os.environ.get("MORPHOVOXEL_METAL_FUSED") == "1")


@pytest.mark.parametrize("hidden,layers,scaled", SHAPES)
def test_kernels_match_the_standard_step(monkeypatch, hidden, layers, scaled):
    model, state, genome, fires = _case(hidden, layers, scaled)
    monkeypatch.setattr(metal_fused, "ENABLED", False)
    want_state, want_grads = _rollout(model, state, genome, fires)
    monkeypatch.setattr(metal_fused, "ENABLED", True)
    prepared = model.prepare_conditioning(genome, state.new_empty((2, 0, 1, 1, 1)))
    assert metal_fused.applies(model, state, prepared)
    got_state, got_grads = _rollout(model, state, genome, fires)
    assert metal_fused.ENABLED, "the kernels fell back"
    torch.testing.assert_close(got_state, want_state, atol=1e-5, rtol=1e-4)
    assert got_grads.keys() == want_grads.keys()
    for name, grad in want_grads.items():
        scale = grad.abs().max().clamp_min(1e-12)
        assert (got_grads[name] - grad).abs().max() / scale < 1e-4, name


def test_a_failure_falls_back_to_the_standard_step(monkeypatch):
    model, state, genome, fires = _case(8, [64, 64], True)
    monkeypatch.setattr(metal_fused, "ENABLED", False)
    want_state, _ = _rollout(model, state, genome, fires)

    def broken(*args):
        raise RuntimeError("simulated kernel failure")

    monkeypatch.setattr(metal_fused, "ENABLED", True)
    monkeypatch.setattr(metal_fused._FusedNetwork, "apply", broken)
    got_state, _ = _rollout(model, state, genome, fires)
    assert not metal_fused.ENABLED
    torch.testing.assert_close(got_state, want_state)


def test_unsupported_steps_keep_the_standard_path(monkeypatch):
    monkeypatch.setattr(metal_fused, "ENABLED", True)
    model, state, genome, _ = _case(8, [64, 32], True)  # unequal widths
    prepared = model.prepare_conditioning(genome, state.new_empty((2, 0, 1, 1, 1)))
    assert not metal_fused.applies(model, state, prepared)
    model, state, genome, _ = _case(8, [64, 64], True)
    assert not metal_fused.applies(model, state, None)            # no prepared conditioning
    with torch.no_grad():
        prepared = model.prepare_conditioning(genome, state.new_empty((2, 0, 1, 1, 1)))
        assert not metal_fused.applies(model, state, prepared)    # inference keeps PyTorch's path

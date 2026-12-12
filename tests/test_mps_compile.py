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


@pytest.mark.parametrize("options", [
    {"genome_size": 0},
    {"genome_size": 15, "gene_modulation": True, "steer_style": True},
    {"genome_size": 15, "hidden_layers": [32, 16], "state_clamp": 2.0, "steer_style": True},
    {"genome_size": 15, "context_channels": 12, "gene_modulation": True},
], ids=["specialist", "steered_modulated", "deeper_clamped", "environment"])
def test_compiled_training_rollout_matches_eager_values_and_gradients(options, monkeypatch):
    """Compiled Metal training (stencil and steering in one kernel, the gene scale
    prepared once per rollout) against the same rollout with compilation off."""
    with torch.random.fork_rng(device_type="mps"):  # leave other tests' random inputs alone
        _compare_compiled_rollout(options, monkeypatch)


def _compare_compiled_rollout(options, monkeypatch):
    import morphovoxel.perception_3d as perception
    from morphovoxel.model_3d import NeuralCA3D
    from morphovoxel.rollout import rollout
    options = dict(options)
    genome_size, context_channels = options.pop("genome_size"), options.pop("context_channels", 0)
    torch.manual_seed(5)
    model = NeuralCA3D(13, 64, genome_size, 0.5, context_channels, **options).to("mps")
    for parameter in model.parameters():  # trained-looking weights, not the zero-initialized ones
        parameter.data.normal_(0, .05)
    generator = torch.Generator().manual_seed(6)
    alive = torch.rand(4, 1, 8, 8, 8, generator=generator) > .6
    initial = (torch.rand(4, 13, 8, 8, 8, generator=generator) * alive).to("mps")
    genome = torch.randn(4, genome_size, generator=generator).to("mps") if genome_size else None
    context = torch.randn(4, context_channels, 8, 8, 8, generator=generator).to("mps") if context_channels else None
    weight = torch.randn(4, 13, 8, 8, 8, generator=generator).to("mps")
    results = []
    for compile_step in (True, False):
        monkeypatch.setattr(perception, "MPS_COMPILE", compile_step)
        torch.mps.manual_seed(7)
        state = initial.clone().requires_grad_()
        final, _ = rollout(model, state, 6, genome, context=context, shared_fire_pairs=True)
        gradients = torch.autograd.grad((final * weight).sum(), [state, *model.parameters()])
        results.append((final.detach(), *gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-5, atol=1e-6)
    for compiled_value, eager_value in zip(results[0][1:], results[1][1:]):
        # Summation order differs; compare with each gradient's own scale.
        assert (compiled_value - eager_value).abs().max() <= 1e-5 * eager_value.abs().max()


def test_prepared_gene_scale_matches_the_per_step_scale():
    from morphovoxel.model_3d import NeuralCA3D
    from functools import partial
    generator = torch.Generator().manual_seed(8)
    model = NeuralCA3D(13, 16, 15, 0.5, 0, gene_modulation=True)
    for parameter in model.parameters():
        parameter.data.normal_(0, .1, generator=generator)
    state, genome = torch.rand(2, 13, 6, 6, 6, generator=generator), torch.randn(2, 15, generator=generator)
    fire = torch.rand(2, 1, 6, 6, 6, generator=generator) < .5
    prepared = model.prepare_conditioning(genome, state.new_empty((2, 0, 1, 1, 1)))
    assert len(prepared) == 3
    torch.testing.assert_close(partial(model, prepared_conditioning=prepared)(state, genome, fire_mask=fire),
                               model(state, genome, fire_mask=fire))


@pytest.mark.parametrize("kind", ["gene", "environment", "family_transition", "unstable"])
def test_batched_validation_matches_one_case_at_a_time_bit_for_bit(kind):
    """validate_panel simulates cases with the same phases as one batch on Metal."""
    from morphovoxel.environment import EnvironmentSpec
    from morphovoxel.genomes import TreeGenome
    from morphovoxel.model_3d import NeuralCA3D, TreeFamilyNCA3D
    from morphovoxel.validation import (ValidationCriteria, build_gene_response_panel, build_transition_panel,
                                        build_validation_panel, validate_candidate, validate_panel)
    generator = torch.Generator().manual_seed(9)
    if kind == "family_transition":
        model = TreeFamilyNCA3D(13, 16, 15, 0.5, 12)
        panel = build_transition_panel(style_seeds=(0,), fire_seeds=(3, 4), source_steps=6)[:5]
    else:
        model = NeuralCA3D(13, 16, 15, 0.5, 12 if kind == "environment" else 0,
                           gene_modulation=kind != "environment", steer_style=kind != "environment")
        panel = build_validation_panel(seed=1, boundary_genes=["height"], random_count=2, interpolation_steps=1,
                                       mutation_count=1, mutation_strength=.15, archived=(), fire_seeds=(3, 4),
                                       environments=(EnvironmentSpec(),))
        panel = panel[:6] + build_gene_response_panel(style_seeds=(0, 970806), fire_seeds=(3, 4))[:5]
    for parameter in model.parameters():
        parameter.data.normal_(0, 2.0 if kind == "unstable" else .1, generator=generator)
    model = model.to("mps")
    options = dict(layout=StateLayout(materials=4, hidden=8), world_size=12, steps=12, recovery_steps=4,
                   device="mps", criteria=ValidationCriteria(min_steps=1, min_recovery_steps=1))
    with torch.random.fork_rng(device_type="mps"):
        batched = validate_panel(model, panel, **options).trials
        alone = [validate_candidate(model, case, **options) for case in panel]
    assert [trial.to_dict() for trial in batched] == [trial.to_dict() for trial in alone]
    if kind == "unstable":
        assert any(not trial.metrics["finite_state"] for trial in alone)


@pytest.mark.parametrize("genome_size", [0, 15])
def test_a_full_validation_batch_steps_like_each_case_alone_at_training_shapes(genome_size):
    """The premise of batched validation at its batch size, 16^3 and width 64."""
    from morphovoxel.model_3d import NeuralCA3D
    from morphovoxel.validation import _VALIDATION_BATCH as count
    generator = torch.Generator().manual_seed(10)
    model = NeuralCA3D(13, 64, genome_size, 0.5, 0, gene_modulation=bool(genome_size), steer_style=bool(genome_size))
    for parameter in model.parameters():
        parameter.data.normal_(0, .1, generator=generator)
    model = model.to("mps").eval()
    alive = torch.rand(count, 1, 16, 16, 16, generator=generator) > .7
    state = (torch.rand(count, 13, 16, 16, 16, generator=generator) * alive).to("mps")
    genome = torch.randn(count, genome_size, generator=generator).to("mps") if genome_size else None
    fire = (torch.rand(count, 1, 16, 16, 16, generator=generator) < .5).to("mps")
    with torch.inference_mode():
        together = model(state, genome, fire_mask=fire)
        alone = torch.cat([model(state[i:i + 1], None if genome is None else genome[i:i + 1], fire_mask=fire[i:i + 1])
                           for i in range(count)])
    assert torch.equal(together, alone)

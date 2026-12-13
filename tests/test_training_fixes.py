"""Opt-in training changes from the gate diagnosis; each is off unless its key is set."""
import importlib.util
from pathlib import Path

import pandas as pd
import math

import pytest
import torch

from morphovoxel.config import load_config
from morphovoxel.genomes import TreeGenome, tree_genome_tensor
from morphovoxel.model_3d import NeuralCA3D
from morphovoxel.rollout import rollout
from morphovoxel.seeding import seed_state
from morphovoxel.state import StateLayout
from morphovoxel.training.family import curriculum_values
from morphovoxel.training.losses import StateTrajectoryPenalty, morphology_loss
from morphovoxel.training.trainer import train

ROOT = Path(__file__).parents[1]
DEVICES = ["cpu",pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple GPU unavailable",
))]

NEW_KEYS_OFF = {"state_trajectory_weight": 0.0, "curriculum_hold_iterations": 0, "counterfactual_pair_mean": "all",
                "damage_scale": "world", "focused_interior_fraction": 0.0, "dead_batch_patience": 0}


class _Transient(torch.nn.Module):
    """Spikes hidden channels on the first update only, then returns to zero."""

    def __init__(self, device="cpu"):
        super().__init__()
        self.spike = torch.nn.Parameter(torch.tensor(6., device=device))
        self.calls = 0

    def forward(self, state, genome=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return torch.cat((state[:, :2], state[:, 2:] + self.spike), dim=1)
        return state * 0


@pytest.mark.parametrize("device", DEVICES)
def test_trajectory_penalty_catches_a_spike_the_final_state_hides(device):
    layout = StateLayout(materials=1, hidden=1)
    model, initial = _Transient(device), torch.zeros(1, 3, 2, 2, 2, device=device)
    penalty = StateTrajectoryPenalty(4.)
    final, _ = rollout(model, initial, 3, observe=penalty)
    _, components = morphology_loss(final, torch.zeros(1, 2, 2, 2, device=device),
                                    torch.zeros(1, 2, 2, 2, dtype=torch.long, device=device), layout)
    assert float(components["magnitude"]) == 0  # The endpoint-only penalty misses it.
    assert penalty.steps == 3
    # Step one: (6 - 4)^2 = 4 everywhere in the spiked channel; mean over all
    # channels is 4/3, plus the organism's peak of 4. Steps two and three add 0.
    torch.testing.assert_close(penalty.value().detach().cpu(), torch.tensor((4 / 3 + 4) / 3))
    penalty.value().backward()
    assert float(model.spike.grad) > 0


def test_trajectory_penalty_is_zero_within_bounds_and_needs_a_step():
    penalty = StateTrajectoryPenalty(4.)
    with pytest.raises(ValueError, match="no rollout steps"):
        penalty.value()
    penalty(1, torch.full((2, 3, 2, 2, 2), 3.9))
    assert float(penalty.value()) == 0
    with pytest.raises(ValueError, match="state_limit"):
        StateTrajectoryPenalty(0.)


@pytest.mark.parametrize("device", DEVICES)
def test_observer_sees_the_same_states_as_on_step(device):
    torch.manual_seed(3)
    layout = StateLayout(4, 2)
    model = NeuralCA3D(layout.channels, 8, 15, 1.0).to(device)
    genome = tree_genome_tensor([TreeGenome(family="weeping")], device=device)
    state = seed_state(1, 8, layout, dimensions=3, device=device)
    observed, stepped = [], []
    rollout(model, state, 3, genome, observe=lambda step, value: observed.append((step, value.detach().clone())))
    rollout(model, state, 3, genome, on_step=lambda step, value: stepped.append((step, value.detach().clone())))
    assert [step for step, _ in observed] == [1, 2, 3]
    for (_, left), (_, right) in zip(observed, stepped[1:]):
        torch.testing.assert_close(left, right)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU unavailable")
def test_observer_keeps_the_fixed_conditioning_fast_path():
    layout = StateLayout(4, 2)
    model = NeuralCA3D(layout.channels, 8, 15, 1.0).to("mps")
    calls = []
    original = model.prepare_conditioning
    model.prepare_conditioning = lambda *args: calls.append(1) or original(*args)
    genome = tree_genome_tensor([TreeGenome(family="weeping")], device="mps")
    state = seed_state(1, 8, layout, dimensions=3, device="mps")
    rollout(model, state, 2, genome, observe=lambda step, value: None)
    assert calls == [1]
    rollout(model, state, 2, genome, on_step=lambda step, value: None)
    assert calls == [1]  # on_step may edit genes, so it still opts out.


def test_relative_volume_is_opt_in_and_scales_with_the_target_mass():
    torch.manual_seed(5)
    layout = StateLayout(4, 2)
    target = torch.zeros(2, 8, 8, 8)
    target[:, 2:6, 3:5, 3:5] = 1  # 16 voxels each.
    material = torch.ones_like(target, dtype=torch.long)
    state = torch.randn(2, layout.channels, 8, 8, 8)
    state[:, 0] = 0
    state[0, 0, 2:6, 3:5, 3:5] = 1  # Exact size.
    state[1, 0, 1:7, 3:5, 3:5] = 1  # 24 voxels: 50% too large.
    weights = {"occupancy": 1.0, "volume": 0.5}
    before, components = morphology_loss(state, target, material, layout, weights)
    assert "relative_volume" not in components
    off, off_components = morphology_loss(state, target, material, layout, {**weights, "relative_volume": 0.0})
    assert torch.equal(before, off) and off_components.keys() == components.keys()
    on, on_components = morphology_loss(state, target, material, layout, {**weights, "relative_volume": 2.0})
    torch.testing.assert_close(on_components["relative_volume"], torch.tensor((0 + .5 ** 2) / 2))
    torch.testing.assert_close(on - before, 2.0 * on_components["relative_volume"])
    # The grid-normalized volume term barely notices the same overgrowth.
    assert float(components["volume"]) < 1e-3 < float(on_components["relative_volume"])


@pytest.mark.parametrize("mode", ["variation", "gene_transition", "full", None])
def test_curriculum_hold_is_opt_in_and_reaches_the_final_mix_early(mode):
    config = {"family_curriculum": mode} if mode else {}
    for step in range(0, 100, 7):
        assert curriculum_values(step, 100, config) == curriculum_values(step, 100, {**config, "curriculum_hold_iterations": 0})
    held = {**config, "curriculum_hold_iterations": 40}
    if mode == "full":  # 25 basic steps, then 75 variation steps: 35 to widen, 40 held.
        assert curriculum_values(24, 100, held)["curriculum_stage"] == "basics"
        assert curriculum_values(25 + 34, 100, held)["progress"] == 1.0
        assert curriculum_values(25 + 33, 100, held)["progress"] < 1.0
    else:
        assert curriculum_values(59, 100, held)["progress"] == 1.0
        assert curriculum_values(58, 100, held)["progress"] < 1.0
        assert curriculum_values(59, 100, held) == curriculum_values(99, 100, config)


@pytest.mark.parametrize("hold", [-1, True, 1.5, 100])
def test_curriculum_hold_rejects_invalid_values(hold):
    with pytest.raises(ValueError, match="curriculum_hold_iterations"):
        curriculum_values(0, 100, {"family_curriculum": "variation", "curriculum_hold_iterations": hold})


def test_curriculum_hold_is_checked_against_the_full_curricula_variation_part():
    # 100 iterations of "full" leave 75 for variation; a 75-step hold is checked
    # while still in basics, not later in the run.
    with pytest.raises(ValueError, match="curriculum_hold_iterations"):
        curriculum_values(0, 100, {"family_curriculum": "full", "curriculum_hold_iterations": 75})


def _specialist(tmp_path, base):
    return train({
        **{key: value for key, value in base.items() if key != "family_style_seeds"},
        "run_name": "specialist", "model_kind": "tree_specialist", "environment_conditioning": False,
        "materials": 4, "hidden_channels": 2, "hidden_layers": [8], "iterations": 1,
        "tree_genome": {"family": "weeping", "style_seed": 42},
    }) / "checkpoints/latest.pt"


@pytest.fixture
def small_variation(tmp_path):
    base = {
        "runs_root": str(tmp_path), "device": "cpu", "world_size": 12, "batch_size": 4,
        "rollout_steps": [2, 3], "persistence_steps": [1, 2], "validation_steps": 0,
        "pool_size": 16, "fire_rate": 0.5, "family_style_seeds": [0, 970806, 1941611, 2912417],
    }
    source = _specialist(tmp_path, base)
    return {**base, "model_kind": "tree_family", "family_curriculum": "variation", "iterations": 3,
            "initialize_from_checkpoint": str(source), "learning_rate": 3e-3}


def test_training_without_the_new_keys_matches_training_with_them_off(small_variation):
    absent = train({**small_variation, "run_name": "absent"})
    off = train({**small_variation, "run_name": "off", **NEW_KEYS_OFF,
                 "loss_weights": {**small_variation.get("loss_weights", {}), "relative_volume": 0.0}})
    left, right = pd.read_csv(absent / "logs.csv"), pd.read_csv(off / "logs.csv")
    timing = [column for column in left if "second" in column or "time" in column]
    pd.testing.assert_frame_equal(left.drop(columns=timing), right.drop(columns=timing))
    first = torch.load(absent / "checkpoints/latest.pt", map_location="cpu", weights_only=False)["model"]
    second = torch.load(off / "checkpoints/latest.pt", map_location="cpu", weights_only=False)["model"]
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_training_stops_once_every_tree_has_been_dead_for_the_patience(small_variation, monkeypatch):
    from morphovoxel.training import trainer

    real = trainer.rollout
    def everything_dies(*args, **kwargs):
        final, frames = real(*args, **kwargs)
        return final * 0, frames
    monkeypatch.setattr(trainer, "rollout", everything_dies)
    with pytest.raises(RuntimeError, match="dead for 2 updates"):
        train({**small_variation, "run_name": "dead", "iterations": 6, "dead_batch_patience": 2})
    assert len(pd.read_csv(Path(small_variation["runs_root"]) / "dead" / "logs.csv")) == 2
    train({**small_variation, "run_name": "patient", "iterations": 3, "dead_batch_patience": 0})
    with pytest.raises(ValueError, match="dead_batch_patience"):
        train({**small_variation, "run_name": "bad", "dead_batch_patience": -1})


def test_training_logs_the_trajectory_penalty_and_relative_volume(small_variation):
    run = train({**small_variation, "run_name": "on", "state_trajectory_weight": 1.0,
                 "loss_weights": {"occupancy": 1.0, "relative_volume": 1.0}})
    logs = pd.read_csv(run / "logs.csv")
    assert {"state_trajectory", "relative_volume", "persistence_relative_volume"} <= set(logs)
    assert (logs.state_trajectory >= 0).all() and (logs.relative_volume > 0).all()


def test_base_rehearsal_styles_widen_training_bases_but_not_retention_checks(small_variation):
    config = {**small_variation, "validation_steps": 1, "validation_recovery_steps": 1,
              "validation_min_steps": 1, "validation_min_recovery_steps": 1, "validation_every": 99,
              "validation_fire_seeds": [7], "validation_random_count": 0,
              "validation_interpolation_steps": 0, "validation_mutation_count": 0, "iterations": 1}
    plain = train({**config, "run_name": "plain"})
    extra = (0, 970806, 1941611, 2912417)
    wide = train({**config, "run_name": "wide", "base_rehearsal_style_seeds": list(extra)})
    states = {}
    for name, run in (("plain", plain), ("wide", wide)):
        payload = torch.load(run / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
        transition = payload["transition_state"]
        states[name] = (set(transition["pools"]["neutral"]["style_seeds"].tolist()), transition["retention"]["settings"])
    assert states["plain"][0] == {42}
    assert 42 in states["wide"][0] and len(states["wide"][0]) > 1 and states["wide"][0] <= {42, *extra}
    assert states["plain"][1] == states["wide"][1]  # Same retention panel and limits.


def test_base_rehearsal_styles_require_base_rehearsal(small_variation):
    with pytest.raises(ValueError, match="base_rehearsal_style_seeds"):
        train({**small_variation, "run_name": "bad", "base_rehearsal": False, "base_rehearsal_style_seeds": [0]})
    with pytest.raises(ValueError):
        train({**small_variation, "run_name": "bad2", "base_rehearsal_style_seeds": [-1]})


def test_trajectory_weight_rejects_negative_values(small_variation):
    with pytest.raises(ValueError, match="state_trajectory_weight"):
        train({**small_variation, "run_name": "bad", "state_trajectory_weight": -1})


def test_v2_config_is_the_ablation_pair_on_arm_plus_the_six_changes():
    base = load_config(ROOT / "configs/tree_family.yaml")
    base.update(family_curriculum="variation", initialize_from_checkpoint="runs/ABL_specialist/checkpoints/best.pt",
                live_preview=False)  # As scripts/run_ablations.py builds every pair_on arm.
    v2 = load_config(ROOT / "configs/tree_family_v2.yaml")
    assert {key for key in {*base, *v2} if base.get(key) != v2.get(key)} == {
        "run_name", "seed", "loss_weights", "state_trajectory_weight", "base_rehearsal_style_seeds",
        "curriculum_hold_iterations", "fresh_fraction", "counterfactual_pair_mean",
    }
    assert v2["loss_weights"] == {**base["loss_weights"], "relative_volume": 1.0}
    held = v2["iterations"] - v2["curriculum_hold_iterations"]
    assert curriculum_values(held - 1, v2["iterations"], v2)["style_random_fraction"] == 1.0
    assert curriculum_values(held - 2, v2["iterations"], v2)["progress"] < 1.0


def test_v2_launcher_starts_each_family_from_its_ablation_specialist():
    spec = importlib.util.spec_from_file_location("run_v2", ROOT / "scripts/run_v2.py")
    run_v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_v2)
    assert set(run_v2.FAMILIES) == {"weeping", "conifer", "broad_canopy", "branching"}
    assert run_v2.specialist("weeping") == "runs/ABL_specialist/checkpoints/best.pt"
    assert run_v2.specialist("broad_canopy") == "runs/ABL_specialist_broad_canopy/checkpoints/best.pt"


def _pairs(first_target, second_target, prediction):
    """Two adjacent pair members per target pair, all with the same predicted occupancy."""
    layout = StateLayout(materials=4, hidden=2)
    targets = torch.stack([first_target, second_target]).float()
    state = torch.zeros(len(targets), layout.channels, *targets.shape[1:])
    state[:, layout.occupancy] = prediction
    return state, targets, layout


@pytest.mark.parametrize("loss_name", ["counterfactual_loss", "changed_voxel_loss"])
def test_informative_pair_mean_leaves_out_neutral_pairs(loss_name):
    from morphovoxel.training import losses

    loss = getattr(losses, loss_name)
    empty, grown = torch.zeros(4, 4, 4), torch.zeros(4, 4, 4)
    grown[1:3, 1:3, 1:3] = 1
    informative, _, layout = _pairs(empty, grown, 0.25)
    neutral, _, _ = _pairs(grown, grown, 0.25)
    state = torch.cat([informative, neutral])
    targets = torch.stack([empty, grown, grown, grown]).float()
    one_pair = loss(informative, targets[:2], layout)
    assert one_pair > 0
    # The published mean counts the neutral pair as a zero; the informative mean skips it.
    assert loss(state, targets, layout) == pytest.approx(one_pair / 2)
    assert loss(state, targets, layout, informative_only=True) == pytest.approx(one_pair)
    assert loss(informative, targets[:2], layout, informative_only=True) == pytest.approx(one_pair)


def test_counterfactual_pair_mean_rejects_unknown_values(small_variation):
    with pytest.raises(ValueError, match="counterfactual_pair_mean"):
        train({**small_variation, "run_name": "bad", "counterfactual_pair_mean": "some"})


def _grown_state(family="weeping", channels=7):
    from morphovoxel.targets import make_tree_target

    occupancy, _ = make_tree_target(TreeGenome(family=family, style_seed=42), 16)
    state = torch.zeros(2, channels, 16, 16, 16)
    state[:, 0] = torch.as_tensor(occupancy)
    state[:, 1:] = state[:, :1]
    return state


@pytest.mark.parametrize("kind", ["sphere", "cuboid"])
@pytest.mark.parametrize("severity", [0.1, 0.25, 0.5])
def test_organism_damage_removes_that_share_of_the_tree(kind, severity):
    from morphovoxel.damage import damage_3d

    state = _grown_state()
    living = state[0, 0] >= .1
    for seed in range(5):
        damaged, mask = damage_3d(state, severity, kind, seed, scale="organism")
        removed = (mask & living).sum() / living.sum()
        assert abs(removed - severity) <= 0.08, (seed, float(removed))
        # One mask for the whole batch keeps paired states comparable.
        assert torch.equal(damaged[0], damaged[1])
        assert (damaged[:, :, mask] == 0).all()
    # At grid scale the same severity erases most of the tree (this sphere: about 80% at 0.1).
    world = (damage_3d(state, 0.1, "sphere", scale="world")[1] & living).sum() / living.sum()
    assert world > 0.5


def test_organism_top_damage_cuts_the_tree_not_the_empty_grid_above_it():
    from morphovoxel.damage import damage_3d

    state = _grown_state()
    living = state[0, 0] >= .1
    top = int(torch.nonzero(living)[:, 0].min())
    assert not (damage_3d(state, 0.25, "top", scale="world")[1] & living).any()  # the bug: misses the tree
    _, mask = damage_3d(state, 0.25, "top", scale="organism")
    assert mask[top][living[top]].all() and 0 < (mask & living).sum() < living.sum()
    for kind in ("plane", "core", "branch", "dropout"):
        _, mask = damage_3d(state, 0.25, kind, 3, scale="organism")
        assert 0 < (mask & living).sum() < living.sum(), kind
    assert not damage_3d(torch.zeros(1, 7, 8, 8, 8), 0.5, "sphere", scale="organism")[1].any()
    with pytest.raises(ValueError):
        damage_3d(state, 0.25, "sphere", scale="tree")


def test_validation_score_grades_state_beyond_the_limit_while_the_check_still_fails():
    from morphovoxel.validation import ValidationCriteria, _state_safety

    layout = StateLayout(materials=4, hidden=2)
    criteria = ValidationCriteria()
    state = torch.zeros(1, layout.channels, 4, 4, 4)
    state[0, -1, 0, 0, 0] = 2 * criteria.state_limit
    safety = _state_safety([state], layout, criteria)
    assert safety["bounded_state"] == 0 and safety["state_headroom"] == pytest.approx(0.5)
    assert _state_safety([state * 0], layout, criteria)["state_headroom"] == 1
    state[0, -1, 1, 1, 1] = float("nan")
    assert _state_safety([state], layout, criteria)["state_headroom"] == 0


def test_training_seeds_do_not_share_per_step_random_streams():
    from morphovoxel.training.trainer import _stream_seed

    for purpose in (1, 3, 4):
        first = {_stream_seed(0, purpose, step + 1) for step in range(2000)}
        second = {_stream_seed(1, purpose, step) for step in range(2000)}
        assert len(first & second) <= 1  # was all of them with seed + offset + step
    assert _stream_seed(0, 3, 5) == _stream_seed(0, 3, 5) != _stream_seed(0, 4, 5)


def _random_specialist(hidden_layers=(8,)):
    torch.manual_seed(4)
    source = NeuralCA3D(StateLayout(4, 2).channels, hidden_layers[0], 0, 0.5, 0, hidden_layers=list(hidden_layers))
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.normal_(0, 0.3)
    return source


@pytest.mark.parametrize("options", [{"gene_modulation": True}, {"hidden_layers": [8, 8]}, {"hidden_layers": [8, 8, 8]}])
def test_architecture_options_start_as_exactly_the_specialist(options):
    from morphovoxel.checkpointing import convert_specialist_to_family, deepen_specialist

    source = _random_specialist()
    genome_size = TreeGenome.model_size()
    model = NeuralCA3D(source.channels, 8, genome_size, 0.5, 0, **{"hidden_layers": [8], **options})
    convert_specialist_to_family(deepen_specialist(source, model.hidden_layers) if len(model.hidden_layers) > 1 else source, model)
    state = seed_state(2, 8, StateLayout(4, 2), dimensions=3)
    state[:, 1:] = torch.rand_like(state[:, 1:]) * state[:, :1]
    genome = tree_genome_tensor([TreeGenome(family="weeping", style_seed=42)] * 2)
    torch.manual_seed(0)
    expected, _ = rollout(source, state, 6)
    torch.manual_seed(0)
    actual, _ = rollout(model, state, 6, genome)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    if model.gene_modulation:  # once trained, genes scale the first layer
        with torch.no_grad():
            model.gene_scale.weight.fill_(0.5)
        torch.manual_seed(0)
        assert not torch.allclose(rollout(model, state, 6, genome)[0], expected)


def test_deepening_only_repeats_the_last_hidden_width():
    from morphovoxel.checkpointing import CheckpointCompatibilityError, deepen_specialist

    for layers in ([8], [16, 8], [8, 16]):
        with pytest.raises(CheckpointCompatibilityError, match="deepen"):
            deepen_specialist(_random_specialist(), layers)
    with pytest.raises(ValueError, match="gene_modulation"):
        NeuralCA3D(13, 8, 0, 0.5, 0, gene_modulation=True)


def _export_web():
    spec = importlib.util.spec_from_file_location("export_web", ROOT / "scripts/export_web.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("options", [{"gene_modulation": True}, {"hidden_layers": [8, 8], "deepen_initialization": True}])
def test_architecture_options_train_and_reopen_for_the_benchmark(small_variation, options):
    from morphovoxel.lab import LabSession

    run = train({**small_variation, "run_name": "arch", **options})
    session = LabSession.from_run(run, requested_device="cpu", requested_checkpoint="latest.pt")
    assert session.model.gene_modulation == bool(options.get("gene_modulation"))
    assert list(session.model.hidden_layers) == options.get("hidden_layers", [8])
    if session.model.gene_modulation:  # the web app runs these, with the gene scale exported
        exported = _export_web().export_model(run, "weeping")
        assert exported["steer"] is False and set(exported["gene_scale"]) == {"weight", "bias"}


def test_without_deepening_a_run_keeps_its_specialists_layers(small_variation):
    from morphovoxel.lab import LabSession

    run = train({**small_variation, "run_name": "arch", "hidden_layers": [8, 8]})
    assert list(LabSession.from_run(run, requested_device="cpu").model.hidden_layers) == [8]


@pytest.mark.parametrize("family_model", [False, True])
def test_steered_models_grow_a_quarter_turned_style_as_the_turned_tree(family_model):
    from morphovoxel.model_3d import TreeFamilyNCA3D

    torch.manual_seed(0)
    if family_model:
        model = TreeFamilyNCA3D(13, 16, 15, 0.5, 0, 4, hidden_layers=[16], steer_style=True)
    else:
        model = NeuralCA3D(13, 16, 15, 0.5, 0, hidden_layers=[16], steer_style=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.2)
        if not family_model:
            model.update[0].weight[:, 65:] = 0  # only the frame differs between the two styles
    state = torch.zeros(2, 13, 12, 12, 12)
    state[:, :, 4:9, 3:10, 4:8] = torch.rand(2, 13, 5, 7, 4)
    genome = torch.zeros(2, 15)
    genome[:, 0] = 1
    turned_genome = genome.clone()
    genome[:, -1] = 1          # style phase 0: (sin, cos) = (0, 1)
    turned_genome[:, -2] = 1   # phase pi/2, which the target generator turns from +x to +y
    fire = torch.rand(2, 1, 12, 12, 12) < 0.5
    turn = lambda tensor: torch.rot90(tensor, -1, dims=(3, 4))  # +x to +y
    if family_model:  # its FiLM sees the style inputs too; zero it so only the frame differs
        with torch.no_grad():
            for film in model.film:
                film.weight.zero_()
    expected = turn(model(state, genome, fire_mask=fire))
    torch.testing.assert_close(model(turn(state), turned_genome, fire_mask=turn(fire)), expected, rtol=0, atol=1e-5)


def test_steering_with_no_style_and_clamping_within_bounds_change_nothing():
    torch.manual_seed(1)
    plain = NeuralCA3D(13, 16, 15, 0.5, 0, hidden_layers=[16])
    options = NeuralCA3D(13, 16, 15, 0.5, 0, hidden_layers=[16], steer_style=True, state_clamp=4.0)
    options.load_state_dict(plain.state_dict())
    state = torch.rand(2, 13, 8, 8, 8) * 0.5
    genome = torch.zeros(2, 15)  # a zero (sin, cos) pair: no rotation, as in specialist conversion
    fire = torch.rand(2, 1, 8, 8, 8) < 0.5
    from morphovoxel.model_3d import _clamp_state

    # Steering does nothing without a style; the clamp only clips what the plain rule produced.
    torch.testing.assert_close(options(state, genome, fire_mask=fire), _clamp_state(plain(state, genome, fire_mask=fire), 4.0))
    huge = torch.zeros(1, 13, 6, 6, 6)
    huge[:, :, 2:4, 2:4, 2:4] = 50
    stepped = options(huge, torch.zeros(1, 15), fire_mask=torch.ones(1, 1, 6, 6, 6, dtype=torch.bool))
    assert stepped[:, 0].min() >= 0 and stepped[:, 0].max() <= 1 and stepped[:, 1:].abs().max() <= 4
    with pytest.raises(ValueError, match="state_clamp"):
        NeuralCA3D(13, 16, 15, 0.5, 0, state_clamp=0.0)


def test_steered_clamped_runs_train_and_reopen_for_the_benchmark(small_variation):
    from morphovoxel.lab import LabSession

    run = train({**small_variation, "run_name": "steered", "steer_style": True, "state_clamp": True,
                 "gene_modulation": True})
    model = LabSession.from_run(run, requested_device="cpu", requested_checkpoint="latest.pt").model
    assert model.steer_style and model.state_clamp == 4.0 and model.gene_modulation
    with pytest.raises(ValueError, match="does not run state_clamp"):  # the web app has no clamp yet
        _export_web().export_model(run, "weeping")


def test_v3_config_is_the_pair_on_arm_plus_steering_and_modulation():
    base = load_config(ROOT / "configs/tree_family.yaml")
    base.update(family_curriculum="variation", initialize_from_checkpoint="runs/ABL_specialist/checkpoints/best.pt")
    v3 = load_config(ROOT / "configs/tree_family_v3.yaml")
    assert {key for key in {*base, *v3} if base.get(key) != v3.get(key)} == {"run_name", "steer_style", "gene_modulation"}
    assert v3["steer_style"] is True and v3["gene_modulation"] is True


def test_steering_refuses_environment_inputs_until_their_arrows_are_turned():
    from morphovoxel.model_3d import TreeFamilyNCA3D

    with pytest.raises(ValueError, match="horizontal gravity and wind"):
        NeuralCA3D(13, 16, 15, 0.5, 12, steer_style=True)
    with pytest.raises(ValueError, match="horizontal gravity and wind"):
        TreeFamilyNCA3D(13, 16, 15, 0.5, 12, 4, steer_style=True)


@pytest.mark.parametrize("device", DEVICES)
def test_organism_damage_runs_on_every_device(device):
    from morphovoxel.damage import damage_3d

    state = _grown_state().to(device)
    for kind in ("sphere", "cuboid", "plane", "top", "core", "branch", "dropout"):
        damaged, mask = damage_3d(state, 0.25, kind, 5, scale="organism")
        assert damaged.device.type == mask.device.type == torch.device(device).type
        assert mask.any(), kind


def test_soft_skeleton_keeps_lines_and_thins_solids():
    from morphovoxel.training.losses import soft_skeleton

    line = torch.zeros(1, 12, 12, 12)
    line[0, 2:10, 6, 6] = 1
    torch.testing.assert_close(soft_skeleton(line, 3), line)  # a one-voxel line is its own centreline
    zz, yy, xx = torch.meshgrid(*(torch.arange(12.0),) * 3, indexing="ij")
    ball = (((zz - 6) ** 2 + (yy - 6) ** 2 + (xx - 6) ** 2) <= 16).float()[None]
    skeleton = soft_skeleton(ball, 4)
    assert float(skeleton.sum()) < 0.1 * float(ball.sum()) and float((skeleton * (1 - ball)).sum()) == 0


def test_cldice_is_opt_in_and_makes_lost_branches_cost_more_than_soft_dice():
    from morphovoxel.targets import make_tree_target

    layout = StateLayout(4, 2)
    occupancy, materials = make_tree_target(TreeGenome("weeping", (0.0,) * 9, style_seed=42), 16)
    target = torch.from_numpy(occupancy)[None]
    material = torch.from_numpy(materials)[None]
    state = torch.zeros(1, layout.channels, 16, 16, 16)
    state[:, 0] = target
    weights = {"occupancy": 1.0, "soft_dice": 1.0}
    exact, components = morphology_loss(state, target, material, layout, weights)
    assert "cldice" not in components
    on, on_components = morphology_loss(state, target, material, layout, {**weights, "cldice": 1.0})
    assert float(on_components["cldice"]) < 1e-6 and torch.allclose(on, exact, atol=1e-6)
    pruned = state.clone()
    pruned[:, 0][torch.from_numpy(materials == 2)[None]] = 0  # every branch lost, the leaves left floating
    _, lost = morphology_loss(pruned, target, material, layout, {**weights, "cldice": 1.0})
    assert float(lost["cldice"]) > 1.5 * float(lost["soft_dice"])
    # Inside (0, 1), since the occupancy clamp passes no gradient at its ends.
    inside = pruned.clone()
    inside[:, 0] = inside[:, 0] * 0.96 + 0.02
    inside.requires_grad_()
    morphology_loss(inside, target, material, layout, {"cldice": 1.0})[1]["cldice"].backward()
    assert torch.isfinite(inside.grad).all() and inside.grad[:, 0].abs().sum() > 0


def test_a_larger_grid_specialist_starts_from_a_smaller_ones_weights(tmp_path):
    config = {
        "runs_root": str(tmp_path), "device": "cpu", "materials": 4, "hidden_channels": 1,
        "batch_size": 2, "pool_size": 2, "fire_rate": 1, "iterations": 1,
        "rollout_steps": 1, "persistence_steps": 1, "validation_steps": 0, "model_kind": "tree_specialist",
    }
    small = train({**config, "run_name": "small", "world_size": 12})
    source = small / "checkpoints/latest.pt"
    # Learning rate 0 keeps the loaded weights, so they can be compared exactly.
    large = train({**config, "run_name": "large", "world_size": 16, "learning_rate": 0.0,
                   "initialize_from_checkpoint": str(source)})
    loaded = torch.load(large / "checkpoints/latest.pt", map_location="cpu", weights_only=False)["model"]
    for name, value in torch.load(source, map_location="cpu", weights_only=False)["model"].items():
        torch.testing.assert_close(loaded[name], value)
    with pytest.raises(Exception, match="hidden_layers|width|shape|size"):
        train({**config, "run_name": "wider", "world_size": 16, "model_width": 8,
               "initialize_from_checkpoint": str(source)})


def _block_case(device, *, genome_size=0, context_channels=0, size=8, **options):
    torch.manual_seed(7)
    # Double precision on the CPU, so rounding cannot hide a real difference; Metal has no float64.
    dtype = torch.float64 if device == "cpu" else torch.float32
    plain = NeuralCA3D(13, 16, genome_size, 0.5, context_channels, **options).to(device, dtype)
    blocks = NeuralCA3D(13, 16, genome_size, 0.5, context_channels, active_blocks=4, **options).to(device, dtype)
    with torch.no_grad():
        for parameter in plain.parameters():
            parameter.normal_(0, 0.3)
    blocks.load_state_dict(plain.state_dict())
    state = torch.zeros(2, 13, size, size, size)
    state[:, :, 1:4, 1:4, 1:4] = torch.rand(2, 13, 3, 3, 3)  # a small tree: most blocks stay idle
    state[1, :, 5:7, 5:7, 5:7] = torch.rand(13, 2, 2, 2)
    genome = torch.randn(2, genome_size) if genome_size else None
    context = torch.randn(2, context_channels, size, size, size) if context_channels else None
    move = lambda tensor: None if tensor is None else tensor.to(device, dtype)
    return plain, blocks, move(state), move(genome), move(context)


BLOCK_OPTIONS = [
    {}, {"genome_size": 15}, {"genome_size": 15, "steer_style": True, "gene_modulation": True},
    {"genome_size": 15, "context_channels": 4}, {"state_clamp": 2.0, "hidden_layers": [16, 8]},
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("options", BLOCK_OPTIONS, ids=["specialist", "genes", "steered", "context", "deep-clamped"])
@pytest.mark.parametrize("prepared", [False, True], ids=["plain", "prepared"])
def test_active_blocks_give_the_dense_step_and_gradients(device, options, prepared):
    from functools import partial

    plain, blocks, state, genome, context = _block_case(device, **options)
    fire = (torch.rand(2, 1, 8, 8, 8) < 0.5).to(device)
    results = []
    for model in (plain, blocks):
        model.zero_grad()
        step = model
        if prepared:
            fixed = context if context is not None else state.new_empty((2, 0, 1, 1, 1))
            if not model.genome_size and context is None:
                pytest.skip("nothing to prepare without genes or context")
            step = partial(model, prepared_conditioning=model.prepare_conditioning(genome, fixed))
        current = state.clone().requires_grad_()
        out = current
        for _ in range(3):
            out = step(out, genome, context, fire) if context is not None else step(out, genome, fire_mask=fire)
        out.square().sum().backward()
        results.append((out.detach(), current.grad, [p.grad for p in model.parameters()]))
    (dense, dense_input, dense_grads), (sparse, sparse_input, sparse_grads) = results
    # Same maths, different summation order: float rounding only, relative to each tensor's size.
    tolerance = 1e-10 if device == "cpu" else 2e-5
    for got, want in ((sparse, dense), (sparse_input, dense_input), *zip(sparse_grads, dense_grads)):
        assert float((got - want).abs().max()) <= tolerance * max(1.0, float(want.abs().max()))


def test_active_blocks_stay_dense_without_gradients_or_on_odd_grids(monkeypatch):
    _, blocks, state, _, _ = _block_case("cpu")
    calls = []
    monkeypatch.setattr(blocks, "_block_forward", lambda *args: calls.append(1) or args[0])
    with torch.no_grad():
        blocks(state)  # validation and the benchmark run the dense step
    odd = state.new_zeros(1, 13, 6, 6, 6)
    blocks(odd)  # 6 is not a multiple of 4
    assert calls == []
    blocks(state)
    assert calls == [1]
    with pytest.raises(ValueError, match="2 to 16"):
        NeuralCA3D(13, 16, 0, 0.5, active_blocks=1)


def test_active_blocks_train_a_specialist_and_refuse_family_models(small_variation, tmp_path):
    from morphovoxel.model_3d import TreeFamilyNCA3D

    run = train({
        "runs_root": str(tmp_path), "device": "cpu", "materials": 4, "hidden_channels": 1, "world_size": 16,
        "batch_size": 2, "pool_size": 2, "iterations": 2, "rollout_steps": 2, "persistence_steps": 1,
        "validation_steps": 0, "model_kind": "tree_specialist", "run_name": "blocks", "active_blocks": 4,
    })
    assert (run / "checkpoints/latest.pt").is_file()
    with pytest.raises(ValueError, match="not tree_family"):
        TreeFamilyNCA3D(13, 16, 15, 0.5, 0, 4, active_blocks=4)


def test_prefetched_replacement_targets_leave_training_unchanged(small_variation, monkeypatch):
    """The next update's new targets are built on a worker thread from a predicted
    request; training must match building them when needed, bit for bit."""
    from morphovoxel.training import trainer as trainer_module
    config = {**small_variation, "iterations": 6, "fresh_fraction": 0.5}  # one fresh pair per batch of four
    used = []
    original_take = trainer_module._ReplacementPrefetch.take

    def counting_take(self, request):
        before = self.used
        result = original_take(self, request)
        used.append(self.used - before)
        return result
    monkeypatch.setattr(trainer_module._ReplacementPrefetch, "take", counting_take)
    prefetched = train({**config, "run_name": "prefetched"})
    assert sum(used) >= 4  # most updates used the worker's result
    monkeypatch.setattr(trainer_module._ReplacementPrefetch, "submit", lambda self, request: None)
    direct = train({**config, "run_name": "direct"})
    left, right = pd.read_csv(prefetched / "logs.csv"), pd.read_csv(direct / "logs.csv")
    pd.testing.assert_frame_equal(left, right)
    first = torch.load(prefetched / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
    second = torch.load(direct / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
    assert all(torch.equal(first["model"][key], second["model"][key]) for key in first["model"])
    assert all(torch.equal(value, second["pool"][key]) for key, value in first["pool"].items())


def test_cosine_learning_rate_falls_to_its_floor_and_survives_a_resume(tmp_path):
    import math

    from morphovoxel.training.trainer import _make_scheduler

    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    scheduler = _make_scheduler(optimizer, {"kind": "cosine", "total": 100, "min_factor": 0.1})
    rates = []
    for _ in range(120):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == pytest.approx(1e-3) and rates[50] == pytest.approx(1e-3 * (0.1 + 0.9 * 0.5))
    assert rates[100] == pytest.approx(1e-4) and rates[119] == pytest.approx(1e-4)
    assert all(a >= b for a, b in zip(rates, rates[1:]))
    # A resumed segment continues the same curve from the saved scheduler state.
    resumed_optimizer = torch.optim.Adam([parameter], lr=1e-3)
    resumed = _make_scheduler(resumed_optimizer, {"kind": "cosine", "total": 100, "min_factor": 0.1})
    resumed.load_state_dict({**scheduler.state_dict(), "last_epoch": 40, "_last_lr": [rates[40]]})
    resumed_optimizer.param_groups[0]["lr"] = rates[40]
    resumed_optimizer.step()
    resumed.step()
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(rates[41])
    # The step schedule is unchanged, and bad settings are refused.
    step = _make_scheduler(torch.optim.Adam([parameter], lr=1.0), {"step_size": 2, "gamma": 0.5})
    assert isinstance(step, torch.optim.lr_scheduler.StepLR)
    with pytest.raises(ValueError, match="cosine"):
        _make_scheduler(optimizer, {"kind": "cosine", "total": 10, "warmup": 3})
    assert math.isclose(rates[0], 1e-3)


def test_cosine_can_hold_the_base_rate_then_decay_over_the_end():
    from morphovoxel.training.trainer import _make_scheduler

    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    scheduler = _make_scheduler(optimizer, {"kind": "cosine", "total": 100, "start": 75, "min_factor": 0.1})
    rates = []
    for _ in range(110):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:76] == pytest.approx([1e-3] * 76)
    assert rates[100] == pytest.approx(1e-4) and rates[109] == pytest.approx(1e-4)
    assert rates[88] == pytest.approx(1e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 13 / 25))))
    assert all(a >= b for a, b in zip(rates, rates[1:]))
    for bad in (100, -1):
        with pytest.raises(ValueError, match="start"):
            _make_scheduler(optimizer, {"kind": "cosine", "total": 100, "start": bad})


def test_warmup_learning_rate_rises_to_the_base_rate_and_stays():
    from morphovoxel.training.trainer import _make_scheduler

    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    scheduler = _make_scheduler(optimizer, {"kind": "warmup", "steps": 4})
    rates = []
    for _ in range(8):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3])
    for bad in ({"kind": "warmup", "steps": 0}, {"kind": "warmup", "steps": 4, "total": 9}):
        with pytest.raises(ValueError, match="warmup"):
            _make_scheduler(optimizer, bad)


def test_cosine_schedule_trains_and_reaches_its_floor(small_variation):
    run = train({**small_variation, "run_name": "cosine", "iterations": 3,
                 "scheduler": {"kind": "cosine", "total": 2, "min_factor": 0.25}})
    payload = torch.load(run / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
    learning_rate = float(small_variation.get("learning_rate", 1e-3))
    assert payload["optimizer"]["param_groups"][0]["lr"] == pytest.approx(learning_rate * 0.25)


def test_scores_on_superseded_targets_are_refused_or_rescored(small_variation, monkeypatch):
    """A benchmark scored before a family's current targets describes a different task."""
    import json
    import subprocess

    from morphovoxel.lab import LabSession

    run = train({**small_variation, "run_name": "stale", "gene_modulation": True})
    session = LabSession.from_run(run, requested_device="cpu", requested_checkpoint="latest.pt")
    stale = {"checkpoint": str(run / "checkpoints/latest.pt"), "sha256": session.checkpoint_sha256,
             "family": "weeping", "protocol": {"target_version": 4}, "rows": [], "summary": {}}
    (run / "benchmark.json").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="target version 4"):
        _export_web().export_model(run, "weeping")

    spec = importlib.util.spec_from_file_location("run_ablations", ROOT / "scripts/run_ablations.py")
    ablations = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ablations)
    fresh = {**stale, "protocol": {"target_version": 9}}
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (run / "benchmark.json").write_text(json.dumps(fresh)))
    assert ablations.benchmark(run)["protocol"]["target_version"] == 9
    assert json.loads((run / "benchmark_v4.json").read_text())["protocol"]["target_version"] == 4


def test_deepening_a_gene_checkpoint_deepens_its_base_snapshot_for_validation(small_variation):
    """The retention baseline loads the base snapshot into the deepened model."""
    from morphovoxel.lab import LabSession

    source = train({**small_variation, "run_name": "shallow", "gene_modulation": True, "steer_style": True})
    run = train({**small_variation, "run_name": "deepened", "validation_steps": 2,
                 "initialize_from_checkpoint": str(source / "checkpoints/latest.pt"),
                 "hidden_layers": [8, 8], "deepen_initialization": True})
    model = LabSession.from_run(run, requested_device="cpu", requested_checkpoint="latest.pt").model
    assert list(model.hidden_layers) == [8, 8] and model.steer_style and model.gene_modulation


def test_genome_checkpoints_keep_their_steering_and_clamp_in_every_curriculum(small_variation):
    from morphovoxel.lab import LabSession
    from morphovoxel.training.trainer import _inherit_rule_options

    config = {"state_limit": 6.0}
    _inherit_rule_options(config, {"steer_style": True, "state_clamp": True, "state_limit": 4.0})
    assert config == {"state_limit": 6.0, "steer_style": True, "state_clamp": 4.0}  # the run keeps its own limit
    source = train({**small_variation, "run_name": "clamped", "steer_style": True, "state_clamp": True})
    run = train({**small_variation, "run_name": "continued", "family_curriculum": "gene_transition",
                 "initialize_from_checkpoint": str(source / "checkpoints/latest.pt"),
                 "steer_style": False, "state_clamp": False})
    model = LabSession.from_run(run, requested_device="cpu", requested_checkpoint="latest.pt").model
    assert model.steer_style and model.state_clamp == 4.0


@pytest.mark.parametrize("option", ["state_clamp", "steer_style", "gene_modulation"])
def test_specialists_refuse_options_they_would_ignore(tmp_path, option):
    with pytest.raises(ValueError, match="specialists run without"):
        train({"runs_root": str(tmp_path), "device": "cpu", "materials": 4, "hidden_channels": 1, "world_size": 8,
               "batch_size": 2, "pool_size": 2, "iterations": 1, "rollout_steps": 1, "persistence_steps": 1,
               "validation_steps": 0, "model_kind": "tree_specialist", option: True})


def test_an_edit_network_exports_beside_its_growth_network_only_with_the_same_shape(small_variation):
    """The app swaps the edit network into the growth network's world, so shapes must match."""
    import json

    exporter = _export_web()
    growth = train({**small_variation, "run_name": "growth", "gene_modulation": True, "steer_style": True})
    editor = train({**small_variation, "run_name": "editor", "gene_modulation": True, "steer_style": True,
                    "family_curriculum": "gene_transition", "initialize_from_checkpoint": str(growth / "checkpoints/latest.pt")})
    (editor / "live_two_models.json").write_text(json.dumps({"summary": {"edit@1024": 0.61234, "pre_edit": 0.1}}))
    payload = exporter.export({"weeping": str(growth)}, {"weeping": str(editor)})
    model = payload["models"]["weeping"]
    assert payload["format"] == 3 and model["edit"]["run"] == "editor" and model["edit"]["live_edit"] == 0.612
    assert [(l["in"], l["out"]) for l in model["edit"]["layers"]] == [(l["in"], l["out"]) for l in model["layers"]]
    assert model["edit"]["layers"] != model["layers"]  # its own weights
    assert "edit" not in exporter.export({"weeping": str(growth)})["models"]["weeping"]
    unsteered = train({**small_variation, "run_name": "unsteered", "gene_modulation": True})
    with pytest.raises(ValueError, match="shape, steering and gene scale"):
        exporter.export({"weeping": str(growth)}, {"weeping": str(unsteered)})
    with pytest.raises(ValueError, match="without a growth network"):
        exporter.export({"weeping": str(growth)}, {"conifer": str(editor)})

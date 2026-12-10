"""Opt-in training changes from the gate diagnosis; each is off unless its key is set."""
import importlib.util
from pathlib import Path

import pandas as pd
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

NEW_KEYS_OFF = {"state_trajectory_weight": 0.0, "curriculum_hold_iterations": 0}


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


def test_v2_config_is_the_ablation_pair_on_arm_plus_the_four_changes():
    base = load_config(ROOT / "configs/tree_family.yaml")
    base.update(family_curriculum="variation", initialize_from_checkpoint="runs/ABL_specialist/checkpoints/best.pt",
                live_preview=False)  # As scripts/run_ablations.py builds every pair_on arm.
    v2 = load_config(ROOT / "configs/tree_family_v2.yaml")
    assert {key for key in {*base, *v2} if base.get(key) != v2.get(key)} == {
        "run_name", "seed", "loss_weights", "state_trajectory_weight", "base_rehearsal_style_seeds",
        "curriculum_hold_iterations",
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

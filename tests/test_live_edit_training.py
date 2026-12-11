"""Gene-transition batch mix and post-edit horizons."""
import pytest
import torch

from morphovoxel.training import trainer
from morphovoxel.training.trainer import _transition_mix, train


def test_default_mix_is_the_original_quarter_split():
    assert _transition_mix({}) == pytest.approx((.25, .5, .75))
    assert _transition_mix({"transition_batch_mix": {"neutral": .2, "variation": .3, "edit": .5}}) == pytest.approx((.2, .5, .5))


@pytest.mark.parametrize("mix", [{"edit": .5}, {"neutral": .5, "variation": .5}, {"edit": 1.5, "hold": -.5},
                                 {"edits": 1.}, [1.]])
def test_mix_must_be_a_distribution_with_edits(mix):
    with pytest.raises(ValueError, match="transition_batch_mix"):
        _transition_mix({"transition_batch_mix": mix})


def _config(tmp_path, **changes):
    return {
        "run_name": "live", "runs_root": str(tmp_path), "model_kind": "tree_family",
        "family_curriculum": "gene_transition", "device": "cpu", "world_size": 12,
        "batch_size": 8, "pool_size": 64, "materials": 4, "hidden_channels": 1,
        "hidden_layers": [4, 4], "fire_rate": 1, "iterations": 1,
        "transition_source_steps": 2, "rollout_steps": 1, "persistence_steps": 1,
        "validation_steps": 0, "family_style_seeds": [0], **changes,
    }


def _observe(monkeypatch, draw):
    calls = []
    original = trainer.rollout

    def observed(model, state, steps, genome=None, *args, **kwargs):
        calls.append((torch.is_grad_enabled(), steps))
        return original(model, state, steps, genome, *args, **kwargs)
    monkeypatch.setattr(trainer, "rollout", observed)
    monkeypatch.setattr(trainer.random, "random", lambda: draw)
    return calls


def test_edit_batches_use_their_own_horizons(tmp_path, monkeypatch):
    calls = _observe(monkeypatch, .1)  # a neutral batch under the default mix
    train(_config(tmp_path, transition_batch_mix={"edit": 1.}, transition_edit_rollout_steps=3,
                  transition_edit_persistence_steps=2))
    # Warm the sources without gradients, then the edit and its persistence check.
    assert calls[:3] == [(False, 2), (True, 3), (True, 2)]


def test_default_mix_and_horizons_are_unchanged(tmp_path, monkeypatch):
    calls = _observe(monkeypatch, .9)  # an edit under the default mix
    train(_config(tmp_path))
    assert calls[:3] == [(False, 2), (True, 1), (True, 1)]
    calls.clear()
    monkeypatch.setattr(trainer.random, "random", lambda: .6)  # a hold: no edit horizons
    train(_config(tmp_path, run_name="hold", transition_edit_rollout_steps=3))
    assert calls[:3] == [(False, 2), (True, 1), (True, 1)]


def test_edit_options_require_gene_transitions(tmp_path):
    with pytest.raises(ValueError, match="gene_transition"):
        train(_config(tmp_path, family_curriculum="variation", transition_edit_rollout_steps=3))

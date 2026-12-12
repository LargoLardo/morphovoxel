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


def test_a_gene_model_deepens_to_exactly_its_rule(tmp_path):
    from morphovoxel.checkpointing import initialize_tree_family, save_checkpoint
    from morphovoxel.genomes import TreeGenome, tree_genome_tensor
    from morphovoxel.model_3d import NeuralCA3D
    from morphovoxel.rollout import rollout
    from morphovoxel.seeding import seed_state
    from morphovoxel.state import StateLayout

    layout = StateLayout(4, 2)
    torch.manual_seed(3)
    source = NeuralCA3D(layout.channels, 8, TreeGenome.model_size(), .5, 0, gene_modulation=True, steer_style=True)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.normal_(0, .3)
    path = tmp_path / "gene.pt"
    save_checkpoint(path, source, config={"model_kind": "tree_gene", "hidden_layers": [8], "gene_modulation": True,
                                          "steer_style": True, "tree_genome": {"family": "weeping"}})
    deeper = NeuralCA3D(layout.channels, 8, TreeGenome.model_size(), .5, 0, hidden_layers=[8, 8],
                        gene_modulation=True, steer_style=True)
    initialize_tree_family(path, deeper, deepen=True)
    state = seed_state(2, 8, layout, dimensions=3)
    genome = tree_genome_tensor([TreeGenome(family="weeping", style_seed=970806).with_values({"height": .7})] * 2)
    torch.manual_seed(0)
    expected, _ = rollout(source, state, 6, genome)
    torch.manual_seed(0)
    actual, _ = rollout(deeper, state, 6, genome)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    with pytest.raises(Exception):  # without deepening, the layers must match
        initialize_tree_family(path, NeuralCA3D(layout.channels, 8, TreeGenome.model_size(), .5, 0, hidden_layers=[8, 8],
                                                gene_modulation=True, steer_style=True))


def test_variation_rehearsal_can_keep_older_trees(tmp_path, monkeypatch):
    reseeded = []
    original = trainer._paired_pool_actions

    def observed(state, target, ages, fresh_pairs, *args, **kwargs):
        reseeded.append(fresh_pairs)
        return original(state, target, ages, fresh_pairs, *args, **kwargs)
    monkeypatch.setattr(trainer, "_paired_pool_actions", observed)
    monkeypatch.setattr(trainer.random, "random", lambda: .3)  # a variation-rehearsal batch, and no rounding up
    train(_config(tmp_path, transition_variation_fresh_fraction=0., fresh_fraction=1.))
    train(_config(tmp_path, run_name="default", fresh_fraction=1.))
    assert reseeded == [0, 4]  # four pairs reseeded at the ordinary fraction, none at zero
    with pytest.raises(ValueError, match="transition_variation_fresh_fraction"):
        train(_config(tmp_path, run_name="bad", transition_variation_fresh_fraction=1.5))

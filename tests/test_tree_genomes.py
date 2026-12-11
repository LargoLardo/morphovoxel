import json

import numpy as np
import pytest
import torch

from morphovoxel.genomes import TREE_GENE_SPECS, TreeGenome, tree_genome_from_vector, tree_genome_tensor
from morphovoxel.targets import make_tree_target


def test_tree_genome_roundtrip_bounds_and_model_vector():
    genome = TreeGenome.random(17, family="conifer")
    restored = TreeGenome.from_dict(json.loads(json.dumps(genome.to_dict())))
    assert restored == genome
    assert tree_genome_tensor([genome, restored]).shape == (2, TreeGenome.model_size())
    assert torch.equal(genome.model_vector(), restored.model_vector())
    decoded = tree_genome_from_vector(genome.model_vector(), genome.style_seed)
    assert decoded.family == genome.family and decoded.style_seed == genome.style_seed
    assert decoded.genes == pytest.approx(genome.genes)
    with pytest.raises(ValueError, match="within"):
        genome.with_values({TREE_GENE_SPECS[0].name: 1.01})
    with pytest.raises(ValueError, match="unknown tree genome fields"):
        TreeGenome.from_dict({"famly": "weeping"})


def test_tree_genome_random_mutation_interpolation_and_locks_are_reproducible():
    left = TreeGenome.random(2, family="branching")
    right = TreeGenome.random(3, family="branching")
    assert TreeGenome.random(2, family="branching") == left
    assert left.mutate(0.2, 9) == left.mutate(0.2, 9)
    locked = TREE_GENE_SPECS[0].name
    assert left.mutate(1.0, 9, locked=[locked]).value(locked) == left.value(locked)
    neutral = left.mutate(0, 999)
    assert neutral == left
    assert np.array_equal(make_tree_target(neutral, 16)[0], make_tree_target(left, 16)[0])
    midpoint = left.interpolate(right, 0.5)
    assert midpoint.style_seed == left.style_seed
    assert midpoint.genes == pytest.approx(tuple((a + b) / 2 for a, b in zip(left.genes, right.genes)))
    with pytest.raises(ValueError, match="same discrete"):
        left.interpolate(TreeGenome.random(4, family="weeping"), 0.5)


def test_conifer_target_is_a_closed_cone_that_every_shape_gene_changes():
    # Axis order is z, y, x with gravity toward +z: smaller z is higher up.
    names = [spec.name for spec in TREE_GENE_SPECS]
    for style in (42, 7, 1_500_000):
        occupancy, materials = make_tree_target(TreeGenome(family="conifer", style_seed=style), 16)
        occupied = occupancy > .5
        layers = [z for z in range(16) if occupied[z].any()]
        # Needles close the top: the highest layer is all leaves, not a bare trunk tip.
        assert (materials[layers[0]][occupied[layers[0]]] == 3).all()
        # The crown narrows upward: each leaf layer's width, from its widest down to the tip.
        widths = [np.ptp(np.nonzero((materials[z] == 3).any(0))[0]) + 1 if (materials[z] == 3).any() else 0
                  for z in range(16)]
        widest = int(np.argmax(widths))
        assert widths[widest] >= 5 and widths[layers[0]] <= 2
        assert all(widths[z] <= widths[z + 1] for z in range(layers[0], widest))
    neutral = make_tree_target(TreeGenome(family="conifer", style_seed=42), 16)[0]
    for name in names:
        if name == "light_tropism":
            continue  # acts only through an environment's light direction
        for value in (-1.0, 1.0):
            genes = [0.0] * len(names)
            genes[names.index(name)] = value
            changed = make_tree_target(TreeGenome(family="conifer", genes=tuple(genes), style_seed=42), 16)[0]
            assert (changed != neutral).sum() >= 5, (name, value)


def _target_set():
    from morphovoxel.environment import EnvironmentSpec
    from morphovoxel.genomes import TREE_FAMILIES

    rng = np.random.default_rng(0)
    windy = EnvironmentSpec(wind_direction_x=1.0, wind_strength=0.6, water_level=0.3, energy=0.5)
    for family in TREE_FAMILIES:
        for style in (42, 970806):
            for genes in ((0.0,) * 9, tuple(np.round(rng.uniform(-1, 1, 9), 3))):
                for environment in (None, windy):
                    yield TreeGenome(family, genes, style_seed=style), environment


def test_16_cube_targets_are_unchanged_by_radius_scaling():
    """Target version 7 scales radii with the grid; at 16^3 (the benchmark's size)
    every target must stay byte-identical to version 6. Change this digest only
    with a new target version and a note on what moved."""
    import hashlib

    digest = hashlib.sha256()
    for genome, environment in _target_set():
        occupancy, materials = make_tree_target(genome, 16, environment)
        digest.update(occupancy.tobytes())
        digest.update(materials.tobytes())
    assert digest.hexdigest() == "8f8f07361272bcee55077455a50f3a0a059c76e0a24eb36096a0baf7498f3f6b"


@pytest.mark.parametrize("family", ["weeping", "conifer", "broad_canopy", "branching"])
def test_32_cube_targets_keep_the_16_cube_proportions(family):
    rng = np.random.default_rng(1)
    for genes in ((0.0,) * 9, tuple(rng.uniform(-1, 1, 9)), (-1.0,) * 9):
        genome = TreeGenome(family, genes, style_seed=42)
        small = make_tree_target(genome, 16)[0] > 0.5
        large = make_tree_target(genome, 32)[0] > 0.5
        upscaled = small.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        # About the same volume (radii used to stay fixed: about 27%), in the same place.
        # The thinnest genome is the loosest: at 16^3 its 0.5-voxel radii rasterize to
        # one-voxel lines, which are fatter than their radius says.
        thinnest = genes[0] == -1.0
        assert (0.55 if thinnest else 0.85) < large.sum() / upscaled.sum() < 1.15
        assert (large & upscaled).sum() / (large | upscaled).sum() > (0.3 if thinnest else 0.45)

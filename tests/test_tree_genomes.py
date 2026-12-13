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
        # Tiers may leave gaps, but no layer is wider than the widest one below it.
        assert all(widths[z] <= max(widths[z + 1:widest + 1]) for z in range(layers[0], widest))
        # The trunk runs up through the crown (version 8), not only below it.
        leafy = [z for z in range(16) if widths[z]]
        assert any((materials[z] == 1).any() for z in range(leafy[0] + 1, leafy[-1]))
    # In the default tree the tiers are spaced: some crown layer shows bare trunk.
    occupancy, materials = make_tree_target(TreeGenome(family="conifer", style_seed=42), 16)
    crown = [z for z in range(16) if (materials[z] == 3).any()]
    assert any((materials[z] == 1).any() and (materials[z] == 3).sum() < 4 for z in range(crown[0] + 1, crown[-1]))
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
    """Pins every 16^3 target (the benchmark's size). Version 7 scaled radii with the
    grid and left 16^3 byte-identical; version 8 changed only the conifer (spaced
    tiers, trunk through the crown), version 10 only the branching tree (the other
    families are checked separately below).
    Change this digest only with a new target version and a note on what moved."""
    import hashlib

    digest = hashlib.sha256()
    for genome, environment in _target_set():
        occupancy, materials = make_tree_target(genome, 16, environment)
        digest.update(occupancy.tobytes())
        digest.update(materials.tobytes())
    assert digest.hexdigest() == "4781315ffedfb15f68699ef9d3a6969c2e12a52c56d61c92329db3dcbac662d6"


def _family_digest(families):
    import hashlib

    digest = hashlib.sha256()
    for genome, environment in _target_set():
        if genome.family in families:
            occupancy, materials = make_tree_target(genome, 16, environment)
            digest.update(occupancy.tobytes())
            digest.update(materials.tobytes())
    return digest.hexdigest()


def test_versions_8_to_10_left_weeping_and_broad_canopy_unchanged():
    """Their 16^3 targets are byte-identical to version 7's (and 6's)."""
    assert _family_digest({"weeping", "broad_canopy"}) == "f62f9589dee0f4b46a789bdd83cf6a2536a52d2cd4f7997081a8abc42c4915f1"


def test_version_10_changed_only_the_branching_tree():
    """Every other family's 16^3 targets are byte-identical to version 9's."""
    assert _family_digest({"weeping", "broad_canopy", "conifer"}) == "454250223887389ed3fad1687ca0f2df49a4b9733d252e99bec5484b47c88e6c"


@pytest.mark.parametrize("style", [42, 970806])
def test_branching_tree_has_a_rounded_crown_unlike_the_broad_canopy(style):
    def crown(family):
        occupancy, materials = make_tree_target(TreeGenome(family, style_seed=style), 16)
        leaves = np.argwhere(materials == 3)
        height = np.ptp(leaves[:, 0]) + 1
        return occupancy > 0.5, height / (max(np.ptp(leaves[:, 1]), np.ptp(leaves[:, 2])) + 1)

    branching, round_ratio = crown("branching")
    broad, flat_ratio = crown("broad_canopy")
    assert round_ratio > 0.9 and flat_ratio < 0.6          # a dome, not a flat table (1.11 vs 0.45)
    assert (branching & broad).sum() / (branching | broad).sum() < 0.3
    assert not branching[0].any()                          # room above the default tree to grow taller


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


@pytest.mark.parametrize("height", [-1.0, -0.5])
def test_32_cube_short_dense_conifers_keep_their_tiers(height):
    """Short, dense conifers pack tiers closely; at 32^3 their minimum thickness scales with
    the grid, so the tiers do not thin to half their 16^3 volume."""
    genes = [0.0] * 9
    genes[0], genes[2] = height, 1.0  # height, branch_density
    genome = TreeGenome("conifer", tuple(genes), style_seed=42)
    small = make_tree_target(genome, 16)[0] > 0.5
    large = make_tree_target(genome, 32)[0] > 0.5
    upscaled = small.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    assert 0.9 < large.sum() / upscaled.sum() < 1.1
    assert (large & upscaled).sum() / (large | upscaled).sum() > 0.6

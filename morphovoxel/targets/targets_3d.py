"""Procedural 3D voxel targets."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..environment import ENVIRONMENT_CHANNELS, EnvironmentSpec, make_environment_context
from ..genomes import TreeGenome

TREE_TARGET_VERSION = 10
# Earlier versions share the model layout, but their pooled targets and
# validation scores must be rebuilt when training resumes. Version 6 reshaped
# the conifer into a closed cone of whorls; the other families are unchanged.
# Version 7 scales radii with grids above 16^3 (size / 16), so larger grids keep
# the same proportions; targets up to 16^3 are unchanged. Version 8 spaces the
# conifer's tiers so the trunk shows between them, and keeps the trunk inside the
# crown; the other families are unchanged. Version 9 is the final form of that
# conifer: its 16^3 shape changed twice during development under version 8, so
# version-8 scores are not comparable. Its tiers' minimum thickness also scales with
# grids above 16^3. Known limits: on some genomes a tier more (branch density) adds
# fewer leaf voxels than it removes by thinning the others, and nearly flat tiers
# (branch inclination about 0.6) cover one or two layers together. Version 10 redraws
# the branching tree, which looked too much like the broad canopy, as a broadleaf tree
# with a rounded crown: forked limbs and side branches carrying leaf clusters over a
# bare lower trunk. The other families are unchanged.
TREE_TARGET_COMPATIBLE_VERSIONS = (3, 4, 5, 6, 7, 8, 9, TREE_TARGET_VERSION)
# The first version whose 16^3 targets equal the current ones, per family: scores
# measured on an earlier version describe a different task.
TREE_TARGET_SINCE = {"weeping": 5, "broad_canopy": 5, "branching": 10, "conifer": 9}


@lru_cache(maxsize=16)
def _ball_coordinates(shape: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
    coordinates = tuple(np.ogrid[:shape[0], :shape[1], :shape[2]])
    for coordinate in coordinates:
        coordinate.flags.writeable = False
    return coordinates


def _ball(mask: np.ndarray, z: float, y: float, x: float, radius: float) -> None:
    zz, yy, xx = _ball_coordinates(mask.shape)
    mask[(zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= radius**2] = True


def _centerline(mask: np.ndarray, start, end) -> None:
    """Rasterize a face-connected path through voxel cells, including thin lines."""
    # Canonical direction makes boundary-tie choices independent of traversal.
    start, end = sorted((tuple(start), tuple(end)))
    start, end = np.asarray(start), np.asarray(end)
    cell, last = np.floor(start + .5).astype(int), np.floor(end + .5).astype(int)
    direction = np.sign(end - start).astype(int)
    distance = np.abs(end - start)
    delta = np.divide(1., distance, out=np.full(3, np.inf), where=distance > 0)
    boundary = cell + direction * .5
    crossing = np.divide(np.abs(boundary - start), distance,
                         out=np.full(3, np.inf), where=distance > 0)
    while True:
        if np.all((cell >= 0) & (cell < mask.shape)):
            mask[tuple(cell)] = True
        if np.array_equal(cell, last):
            break
        # At a corner, take one face at a time. Never step past an endpoint
        # lying exactly on a voxel boundary in the negative direction.
        axis = int(np.argmin(np.where(cell != last, crossing, np.inf)))
        cell[axis] += direction[axis]
        crossing[axis] += delta[axis]


def _segment(mask: np.ndarray, start: tuple[float, float, float], end: tuple[float, float, float], radius: float, *, connected: bool = False) -> None:
    offset = np.subtract(end, start)
    distance = np.linalg.norm(offset)
    for t in np.linspace(0, 1, max(2, int(distance * 2))):
        _ball(mask, *(np.add(start, offset * t)), radius)
    if connected:
        _centerline(mask, start, end)


def _normalized(genome: TreeGenome, name: str) -> float:
    return (genome.value(name) + 1) / 2


def _seed_component(mask: np.ndarray, seed: tuple[int, int, int]) -> np.ndarray:
    """Keep only growth still connected to the planted base after avoidance."""
    if not mask[seed]:
        return np.zeros_like(mask)
    kept = np.zeros_like(mask)
    kept[seed] = True
    stack = [seed]
    while stack:
        z, y, x = stack.pop()
        for point in ((z - 1, y, x), (z + 1, y, x), (z, y - 1, x), (z, y + 1, x), (z, y, x - 1), (z, y, x + 1)):
            if all(0 <= value < limit for value, limit in zip(point, mask.shape)) and mask[point] and not kept[point]:
                kept[point] = True
                stack.append(point)
    return kept


CONIFER_CROWN = (0.14, 0.86)  # lowest tier and spire start, as fractions of the trunk


def _conifer_crown(
    shape: tuple[int, int, int],
    center: np.ndarray,
    top: np.ndarray,
    genome: TreeGenome,
    *,
    reach: float,
    fullness: float,
    sturdiness: float,
    shift: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Needles of a conifer: tiers of whorl skirts narrowing to a closed spire.

    ``reach`` is the widest skirt's radius, ``fullness`` (0 to 1) thickens and
    widens the skirts, ``sturdiness`` (trunk thickness above its minimum)
    deepens them a little as it does other families' foliage, ``shift``
    offsets the crown sideways, and ``scale`` (size / 16) scales thicknesses.
    """
    zz, yy, xx = _ball_coordinates(shape)
    leaves = np.zeros(shape, dtype=bool)
    style_phase = genome.style_phase
    whorls = 3 + int(_normalized(genome, "branch_density") * 2 + 0.5)
    # Positive inclination lifts the skirts; negative lets them droop (gravity is +z).
    slope = 0.3 - 0.5 * genome.value("branch_inclination")
    # Neighbouring columns of a skirt differ in height by up to |slope|; at least
    # 1 + |slope| thick, they always share a layer, so each skirt is face-connected.
    crown_base, crown_top = CONIFER_CROWN
    # Tiers leave about a voxel between them, where the trunk shows, unless that would
    # make them too thin to stay connected (dense or short crowns close up). A sturdier
    # trunk carries thicker tiers, as it carries fuller foliage in the other families.
    spacing = (center[0] - top[0]) * (crown_top - crown_base) / max(1, whorls - 1)
    full = (1 + abs(slope) + 1.2 * fullness + 0.3 * sturdiness) * scale
    thickness = max((1 + abs(slope)) * scale, min(full, spacing - scale + 0.6 * sturdiness * scale))
    for index in range(whorls):
        level = index / max(1, whorls - 1)
        fraction = crown_base + (crown_top - crown_base) * level
        on_trunk = center + (top - center) * fraction
        middle = on_trunk + shift * (1 - 0.5 * level)
        # Fuller foliage also widens each tier (canopy spread), now that tiers stay apart.
        # More tiers are thinner (they keep their gaps), so they also reach a little further.
        radius = ((0.9 * scale + (reach - 0.9 * scale) * (1 - fraction) / (1 - crown_base))
                  * (0.85 + 0.3 * fullness) * (1 + 0.08 * (whorls - 3)))
        distance = np.sqrt((yy - middle[1]) ** 2 + (xx - middle[2]) ** 2)
        # A slightly irregular, style-dependent outline instead of a perfect disc.
        angle = np.arctan2(yy - middle[1], xx - middle[2])
        outline = radius * (1 + 0.12 * np.cos(3 * angle + style_phase + index * 1.3))
        # Keep only columns joined to the skirt's centre by faces, not just corners.
        hub = tuple(int(min(max(np.floor(value + 0.5), 0), limit - 1)) for value, limit in zip(middle[1:], shape[1:]))
        disc = _seed_component(distance <= outline, (0, *hub))
        height = middle[0] + slope * distance
        leaves |= disc & (np.abs(zz - height) <= thickness / 2)
        # An offset crown still hangs from the trunk.
        _centerline(leaves, on_trunk, middle)
    # The spire: a tapering cone from the top whorl to just above the leader.
    tip = top + np.array((-0.6 * scale, 0.0, 0.0))
    tip[0] = max(tip[0], 0.0)
    start = center + (top - center) * crown_top + shift * 0.5
    steps = max(4, int(np.linalg.norm(tip - start) * 3))
    for fraction in np.linspace(0, 1, steps):
        _ball(leaves, *(start + (tip - start) * fraction), ((1.2 + 0.5 * fullness) * (1 - fraction) + 0.5 * fraction) * scale)
    _centerline(leaves, start, tip)
    return leaves


def _branching_crown(
    shape: tuple[int, int, int],
    center: np.ndarray,
    top: np.ndarray,
    genome: TreeGenome,
    *,
    length: float,
    limb: float,
    leaf: float,
    shift: np.ndarray,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The branching family's crown (version 10): a broadleaf tree with a bare lower trunk,
    a few steep limbs that each fork in two, and lower side branches between them, with
    leaf clusters at the forks, the tips and over the leader forming a rounded crown.

    ``length`` is a limb's length to its tips, ``limb`` its radius, ``leaf`` a cluster's
    radius, ``shift`` offsets the crown sideways (asymmetry), ``scale`` is size / 16.
    """
    branches = np.zeros(shape, dtype=bool)
    leaves = np.zeros(shape, dtype=bool)
    style_phase = genome.style_phase
    limbs = 2 + int(_normalized(genome, "branch_density") * 3 + 0.5)       # 2 to 5
    inclination = genome.value("branch_inclination")
    for index in range(limbs):
        level = (index + 0.5) / limbs
        on_trunk = center + (top - center) * (0.45 + 0.3 * level)
        offset = index * 2 * np.pi / limbs
        angle = style_phase + offset + 0.25 * math.sin(style_phase + offset * 1.7)
        reach = length * (1 + 0.1 * math.cos(style_phase + offset * 2.3))
        # The limb rises steeply to its fork; inclination lifts or lowers the whole limb.
        steep = 0.9 + 0.45 * inclination
        first = reach * 0.5
        fork = on_trunk + np.array((-first * steep, math.sin(angle) * first, math.cos(angle) * first)) + shift * 0.5
        _segment(branches, tuple(on_trunk), tuple(fork), limb, connected=True)
        # Foliage along the sides of the crown too: a cluster at each fork.
        _ball(leaves, *(fork + np.array((-0.3 * leaf, 0.0, 0.0))), leaf * 0.85)
        # One twig climbs inward toward the top of the crown, the other reaches out and
        # lower for its side, so the clusters trace a dome rather than a flat table.
        for side, turn, climb, out in ((-1.0, 0.35, 0.6, 0.45), (1.0, 0.75, -0.05, 0.75)):
            twig = angle + side * turn
            second = reach * 0.6
            tip = fork + np.array((-second * (steep + climb), math.sin(twig) * second * out,
                                   math.cos(twig) * second * out)) + shift * 0.5
            tip[0] = max(tip[0], leaf)   # keep the cluster inside the world, not cut off by its top
            _segment(branches, tuple(fork), tuple(tip), max(0.5 * scale, limb * 0.75), connected=True)
            _ball(leaves, *tip, leaf * 1.2)
    # The leader carries a cluster too, so the crown closes over the trunk.
    crown = top + shift + np.array((-0.6 * leaf, 0.0, 0.0))
    crown[0] = max(crown[0], leaf * 1.2)
    _segment(branches, tuple(top), tuple(crown), max(0.5 * scale, limb * 0.75), connected=True)
    _ball(leaves, *crown, leaf * 1.6)
    # Lower side branches between the limbs reach out sideways with leaves at their tips,
    # rounding off the sides of the crown.
    for index in range(limbs):
        level = (index + 0.5) / limbs
        on_trunk = center + (top - center) * (0.3 + 0.15 * level)
        offset = (index + 0.5) * 2 * np.pi / limbs
        angle = style_phase + offset + 0.25 * math.sin(style_phase + offset * 1.3)
        side_reach = length * 0.75 * (1 + 0.1 * math.cos(style_phase + offset * 1.9))
        rise = 0.3 + 0.25 * inclination
        tip = on_trunk + np.array((-side_reach * rise, math.sin(angle) * side_reach,
                                   math.cos(angle) * side_reach)) + shift * 0.4
        tip[0] = min(tip[0], center[0] - leaf * 1.3)   # clusters stay clear of the ground
        _segment(branches, tuple(on_trunk), tuple(tip), max(0.5 * scale, limb * 0.8), connected=True)
        _ball(leaves, *tip, leaf * 1.1)
    return branches, leaves


def make_tree_target(
    genome: TreeGenome,
    size: int = 16,
    environment: EnvironmentSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic semantic tree target from inherited genes.

    Axis order is ``z, y, x`` with gravity toward increasing z. Environment
    parameters influence the target but remain separate from the genome.
    """
    if not isinstance(genome, TreeGenome):
        raise ValueError("genome must be a TreeGenome")
    if size < 12:
        raise ValueError("continuous tree targets require size >= 12")
    environment = environment or EnvironmentSpec()
    # Lengths are fractions of the grid; radii (and their floors) and the base's
    # height above the floor are in voxels at 16^3 and scale with the grid too, so
    # a 32^3 tree is the 16^3 tree in finer detail rather than one with branches
    # half as thick. Smaller grids keep the 16^3 values, since radii under half a
    # voxel would no longer rasterize; targets up to 16^3 are unchanged.
    scale = max(1.0, size / 16)
    # Style variation is a smooth function of the same phase encoded in the
    # model's two style inputs. An unrelated PRNG stream would ask the NCA to
    # infer information that is not present in its genome vector.
    style_phase = genome.style_phase
    trunk = np.zeros((size, size, size), dtype=bool)
    branches = np.zeros_like(trunk)
    leaves = np.zeros_like(trunk)
    roots = np.zeros_like(trunk)
    base_seed = (size - round(3 * scale), size // 2, size // 2)
    center = np.asarray(base_seed, dtype=np.float64)

    resource_scale = 0.72 + 0.14 * environment.water_level + 0.14 * environment.energy
    # Match the actual FP32 wind fields supplied to the model. Raw strength
    # cannot be recovered independently from direction * strength.
    wind_y = float(np.float32(environment.wind_direction_y * environment.wind_strength))
    wind_x = float(np.float32(environment.wind_direction_x * environment.wind_strength))
    wind_strength = min(1.0, math.hypot(wind_y, wind_x))
    height = (
        size * (0.38 + 0.34 * _normalized(genome, "height"))
        * resource_scale * (1 - 0.18 * wind_strength)
    )
    thickness = 0.55 + 1.05 * _normalized(genome, "trunk_thickness") + 0.35 * wind_strength
    tropism = genome.value("light_tropism")
    lean = np.array((
        0.0,
        environment.light_direction_y * tropism * size * 0.12 - wind_y * size * 0.08,
        environment.light_direction_x * tropism * size * 0.12 - wind_x * size * 0.08,
    ))
    top = center + np.array((-height, 0.0, 0.0)) + lean
    # Taper was removed from the genome because its rasterized effect was
    # nearly invisible at 16^3. Keep one stable geometric value instead.
    taper = 0.55
    for fraction in np.linspace(0, 1, max(4, int(height * 2))):
        point = center + (top - center) * fraction
        # A conifer's trunk, visible between its tiers (version 8), narrows to its leader.
        shrink = 0.85 * fraction if genome.family == "conifer" else taper * fraction * 0.72
        _ball(trunk, *point, max(0.55, thickness * (1 - shrink)) * scale)
    _centerline(trunk, center, top)

    density = _normalized(genome, "branch_density")
    branch_count = max(3, round((4 + density * 9) * (0.8 + 0.2 * environment.energy)))
    inclination = genome.value("branch_inclination")
    base_length = (
        size * (0.11 + 0.16 * _normalized(genome, "branch_length"))
        * (0.75 + 0.25 * environment.energy)
    )
    spread = 0.75 + 0.7 * _normalized(genome, "canopy_spread")
    asymmetry = genome.value("asymmetry")
    allocation = _normalized(genome, "root_canopy_allocation")
    family_angle = style_phase % (2 * np.pi)
    if genome.family == "conifer":
        # Needles hide a conifer's branches: its crown is a cone of whorls instead.
        leaves |= _conifer_crown(
            trunk.shape, center, top, genome,
            reach=base_length * 1.25,
            fullness=_normalized(genome, "canopy_spread") * (0.75 + 0.25 * allocation),
            sturdiness=thickness - 0.55,
            shift=np.array((0.0, math.sin(family_angle), math.cos(family_angle))) * asymmetry * size * 0.08,
            scale=scale,
        )
        branch_count = 0
    if genome.family == "branching":
        crown_branches, crown_leaves = _branching_crown(
            trunk.shape, center, top, genome,
            length=base_length * 1.2,
            limb=max(0.5, thickness * 0.55) * scale,
            leaf=max(0.75, thickness * 0.5 + spread * (0.4 + 0.3 * allocation)) * scale,
            shift=np.array((0.0, math.sin(family_angle), math.cos(family_angle))) * asymmetry * size * 0.08,
            scale=scale,
        )
        branches |= crown_branches
        leaves |= crown_leaves
        branch_count = 0
    for index in range(branch_count):
        level = (index + 1) / (branch_count + 1)
        if genome.family == "broad_canopy":
            trunk_fraction = 0.58 + 0.36 * level
            family_scale = 1.25
        elif genome.family == "weeping":
            trunk_fraction = 0.55 + 0.38 * level
            family_scale = 1.12
        else:
            trunk_fraction = 0.32 + 0.62 * level
            family_scale = 1.0
        start = center + (top - center) * trunk_fraction
        branch_offset = index * (2 * np.pi / branch_count)
        angle = family_angle + branch_offset + 0.13 * math.sin(style_phase + branch_offset * 1.7)
        directional = math.atan2(environment.light_direction_y, environment.light_direction_x) if (
            environment.light_direction_y or environment.light_direction_x
        ) else angle
        angle += tropism * 0.22 * math.sin(directional - angle)
        side_bias = 1 + asymmetry * 0.32 * math.cos(angle - family_angle)
        length = base_length * family_scale * side_bias * (1 + 0.12 * math.cos(style_phase + branch_offset * 2.3))
        rise = -length * (0.30 + inclination * 0.32)
        if genome.family == "weeping":
            rise = -length * 0.12
        end = start + np.array((rise, math.sin(angle) * length, math.cos(angle) * length))
        # Give asymmetry a direct signed spatial meaning instead of relying on
        # subtle branch-length weighting that vanished after voxelization.
        end += np.array((0.0, math.sin(family_angle), math.cos(family_angle))) * asymmetry * size * 0.08
        _segment(branches, tuple(start), tuple(end), max(0.5, thickness * 0.55) * scale, connected=True)
        if genome.family == "weeping":
            droop = end + np.array((length * (0.6 + 0.35 * _normalized(genome, "branch_inclination")), 0, 0))
            _segment(branches, tuple(end), tuple(droop), 0.5 * scale, connected=True)
            end = droop
        leaf_radius = max(0.75, thickness * 0.6 + spread * (0.45 + 0.35 * allocation)) * scale
        _ball(leaves, *end, leaf_radius)

    root_count = 3 + round((1 - allocation) * 5)
    root_length = size * (0.07 + (1 - allocation) * 0.10) * (1 + 0.25 * (1 - environment.water_level))
    water_bias = np.array((
        0.0,
        environment.water_direction_y * size * 0.08,
        environment.water_direction_x * size * 0.08,
    ))
    for index in range(root_count):
        angle = family_angle + index * 2 * np.pi / root_count
        end = center + np.array((min(scale, size - 1 - center[0]), math.sin(angle) * root_length, math.cos(angle) * root_length)) + water_bias
        _segment(roots, tuple(center), tuple(end), max(0.5, thickness * 0.48) * scale, connected=True)

    occupancy = trunk | branches | leaves | roots
    context = make_environment_context(environment, size)
    obstacles = context[ENVIRONMENT_CHANNELS.index("obstacles")].numpy() > 0.5
    neighbors = context[ENVIRONMENT_CHANNELS.index("neighbor_occupancy")].numpy() > 0.5
    obstacles[max(0, int(center[0]) - 1) :, max(0, int(center[1]) - 1) : int(center[1]) + 2, max(0, int(center[2]) - 1) : int(center[2]) + 2] = False
    neighbors[max(0, int(center[0]) - 1) :, max(0, int(center[1]) - 1) : int(center[1]) + 2, max(0, int(center[2]) - 1) : int(center[2]) + 2] = False
    occupancy &= ~obstacles & ~neighbors
    occupancy = _seed_component(occupancy, base_seed)
    trunk &= occupancy
    branches &= occupancy
    leaves &= occupancy
    roots &= occupancy
    materials = np.zeros_like(occupancy, dtype=np.int64)
    materials[trunk | roots] = 1
    materials[branches] = 2
    if genome.family == "conifer":
        # The trunk runs up through the crown to the spire, as in a real conifer.
        spire = center[0] - (center[0] - top[0]) * CONIFER_CROWN[1]
        materials[leaves & ~(trunk & (np.arange(size)[:, None, None] >= spire))] = 3
    else:
        materials[leaves] = 3
    return occupancy.astype(np.float32), materials

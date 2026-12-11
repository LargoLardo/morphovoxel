"""Three-dimensional deletion damage."""
from __future__ import annotations

import torch


KINDS = ("sphere", "cuboid", "plane", "top", "core", "branch", "dropout")
SCALES = ("world", "organism")
# Cells at or above this occupancy count as part of the organism (the alive threshold).
ALIVE = 0.1


def damage_3d(
    state: torch.Tensor, severity: float = 0.25, kind: str = "sphere", seed: int = 0, *, scale: str = "world",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Erase all channels in a geometric region.

    With ``scale="world"`` severity is a share of the whole grid, centred on the grid.
    On a tree that fills a few percent of the grid this either misses it or wipes it.
    With ``scale="organism"`` severity is a share of the tree itself: a sphere or cube
    around a random living cell that holds that share of the living cells, the top
    share of the tree's height, or a slab, core or quadrant sized to the tree. All
    states in the batch get one mask (from their combined living cells), so paired
    states stay comparable.
    """
    if not 0 <= severity <= 1 or state.ndim != 5 or kind not in KINDS or scale not in SCALES:
        raise ValueError(f"state must be [B,C,D,H,W], severity in [0,1], kind in {KINDS}, scale in {SCALES}")
    d, h, w = state.shape[-3:]
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=state.device) for n in (d, h, w)), indexing="ij")
    if scale == "organism" and kind != "dropout":
        mask = _organism_mask(state, severity, kind, seed, (zz, yy, xx))
    elif kind == "sphere":
        radius = (severity * d * h * w * 3 / (4 * torch.pi)) ** (1 / 3)
        mask = (zz - d // 2) ** 2 + (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= radius**2
    elif kind == "cuboid":
        side = max(1, round((severity * d * h * w) ** (1 / 3)))
        mask = (abs(zz - d // 2) < side / 2) & (abs(yy - h // 2) < side / 2) & (abs(xx - w // 2) < side / 2)
    elif kind == "plane":
        mask = abs(xx - w // 2) < max(1, round(severity * w / 2))
    elif kind == "top":
        mask = zz < round(severity * d)
    elif kind == "core":
        radius = max(1, (severity * h * w / torch.pi) ** 0.5)
        mask = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= radius**2
    elif kind == "branch":
        mask = (yy < h // 2) & (xx > w // 2) & (zz < round(max(1, severity) * d))
    else:
        # Random dropout already removes the same share of the tree as of the grid.
        mask = torch.rand((d, h, w), generator=torch.Generator(device=state.device).manual_seed(seed), device=state.device) < severity
    return state.masked_fill(mask[None, None], 0), mask


def _organism_mask(state, severity, kind, seed, grid) -> torch.Tensor:
    zz, yy, xx = grid
    living = (state[:, 0] >= ALIVE).any(0)
    cells = torch.nonzero(living).to(torch.float32)
    if not len(cells) or severity == 0:
        return torch.zeros_like(living)
    coordinates = torch.stack((zz, yy, xx), -1).to(torch.float32)
    if kind in {"sphere", "cuboid"}:
        generator = torch.Generator().manual_seed(seed)
        centre = cells[int(torch.randint(len(cells), (1,), generator=generator))]
        wanted = max(1, round(severity * len(cells)))
        if kind == "sphere":
            # Of the balls around the centre, the one holding closest to the wanted cell count.
            to_cells = (cells - centre).norm(dim=1)
            radii = torch.unique(to_cells)
            counts = (to_cells[None] <= radii[:, None]).sum(1)
            radius = radii[(counts - wanted).abs().argmin()]
            return (coordinates - centre).norm(dim=-1) <= radius
        # A box grown one face at a time from the centre (whole cube shells overshoot
        # by tens of cells), stopping at the size closest to the wanted cell count.
        low, high = centre.clone(), centre.clone()
        limit = torch.tensor(living.shape, dtype=torch.float32, device=cells.device) - 1
        box = lambda: (int(((cells >= low) & (cells <= high)).all(1).sum()), low.clone(), high.clone())
        previous = current = box()
        face = int(torch.randint(6, (1,), generator=generator))
        while current[0] < wanted and ((low > 0) | (high < limit)).any():
            axis, grow_up = divmod(face % 6, 2)
            face += 1
            if grow_up and high[axis] < limit[axis]:
                high[axis] += 1
            elif not grow_up and low[axis] > 0:
                low[axis] -= 1
            else:
                continue
            previous, current = current, box()
        _, low, high = min(previous, current, key=lambda option: abs(option[0] - wanted))
        return ((coordinates >= low) & (coordinates <= high)).all(-1)
    top, bottom = cells[:, 0].min(), cells[:, 0].max()  # gravity is +z, so the top has the smallest z
    middle = cells[:, 1:].mean(0)
    if kind == "top":
        return zz < top + max(1, round(severity * float(bottom - top + 1)))
    if kind == "plane":
        width = float(cells[:, 2].max() - cells[:, 2].min() + 1)
        return (xx - middle[1]).abs() < max(1, round(severity * width / 2))
    if kind == "core":
        footprint = len(torch.unique(cells[:, 1] * 4096 + cells[:, 2]))
        radius = max(1.0, (severity * footprint / torch.pi) ** 0.5)
        return (yy - middle[0]) ** 2 + (xx - middle[1]) ** 2 <= radius**2
    # branch: one quadrant of the crown above the tree's middle height
    return (yy < middle[0]) & (xx > middle[1]) & (zz <= (top + bottom) / 2)

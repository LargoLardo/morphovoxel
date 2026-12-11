# Architecture comparison and performance ceilings

December 2026. Every arm grows the weeping tree from `runs/ABL_specialist` for 8,000
updates (seed 0) and is scored on the fixed benchmark (140 growths of 1,024 steps,
protocol and gates unchanged). Unless marked v2, an arm is the ablations' `pair_on`
recipe. `scripts/run_architecture.py` trains and scores every arm and writes the
tables below to `runs/ARCHITECTURE/summary.md`. Single-seed results: intervals are
paired bootstrap 95% intervals over benchmark cases, so they cover case-to-case
spread, not seed-to-seed spread.

## What changed and why

**Diagnosis.** In style 42 the published model's gene-variant trees scored IoU .594,
no better than ignoring the genes and growing the base tree (.618). Gene effects were
barely learned. Two causes stood out:

- **Orientation.** A style's phase turns the branch layout about the trunk, and the
  four fixed training styles and both benchmark styles are quarter turns of each
  other (970806 x 1.618e-6 = pi/2). Cells sense direction through x/y/z gradients,
  so each orientation looked like a different tree and every gene had to be learned
  four times. The base tree scored .94-.98 in style 42 but .52-.57 in style 970806.
  Turning the style-970806 targets back by a quarter turn raises their overlap with
  style 42 from IoU .35 to .64; the rest comes from small per-style angle (+-7 deg)
  and length (+-12%) offsets.
- **Conditioning.** Genes entered only as extra first-layer inputs, which shifts a
  unit's threshold but cannot change how strongly it responds to what the cell sees.

**`steer_style`.** Each cell rotates its x/y gradient features by the style angle it
already receives (the genome's sin/cos pair), reading its neighbourhood in the tree's
own frame. One rule then grows every orientation. For quarter turns this is exact on
the grid: a quarter-turned state with phase +pi/2 steps to the turned state within
float rounding (tested). Cells still see only their neighbours.

**`gene_modulation` (FiLM).** Genes also scale each first-layer unit:
`h = ReLU(pre-activation x (1 + gamma(genes)))`, zero-initialized so training starts at
the specialist.

**`deepen_initialization`.** A second 64-unit layer inserted as the identity, so the
deeper network also starts at the specialist.

## Results

RESULTS_PLACEHOLDER

## Notes on steering for later work

**Rotation is an input, not a training trick.** A steered model reads the style
angle from its genome at every step, so it grows whatever orientation the genome
asks for, during training, in the dashboard and in the benchmark. Today the angle
comes from the style seed (phase = seed x 1.618e-6), which also sets the style's
small per-branch quirks, so there is no separate "rotate" control: one would need an
orientation input kept apart from the style's quirks. Changing the style of a grown
tree would make its cells read in a new frame and remodel; that has not been tested.
The web app cannot run steered models yet (the export refuses them); it needs the
same rotation of x/y gradients in `web/src/nca/cpu.js` and the WGSL kernel.

**Limits of steering.**

- *Several trees in one grid.* Steering is local: each cell turns its own gradient
  arrows by its own genome's angle and never needs to know where the trunk is or how
  many trees there are, so several trees with the same genome anywhere in a grid all
  grow correctly turned. Trees with different genomes in one grid are not possible
  with or without steering: each grid receives one genome, copied to every cell. That
  needs a per-cell genome field, after which steering still works cell by cell.
- *Environment arrows.* The environment inputs include horizontal arrows in grid
  directions (`gravity_y`, `gravity_x`, `wind_y`, `wind_x`). A steered cell would read
  its neighbourhood in the tree's frame but those arrows in the grid's, so a turned
  tree would feel the wind from the wrong side. Scalar inputs (light, water,
  obstacles, neighbour occupancy) are read only as local values and are unaffected.
  Before steering is used with environment context, rotate those four channels by the
  same angle (in the forward pass and in `prepare_conditioning`). Until then the
  models refuse `steer_style` together with environment context.

**Why training still covers rotations.** Steering removes the rotation itself, but a
style is more than a rotation: each one also nudges every branch by about +-7 degrees
and +-12% in length. Even after turning back, style-970806 targets overlap style 42 at
only IoU .64, so the network still learns those quirks from its style inputs and must
see several styles. Rotated examples are also no longer wasted: before steering, a
turned example taught a separate turned copy of each gene that competed for the same
small network; now it is one more example of the same problem, roughly four times the
practice per gene. Off-grid angles (random styles) are only approximately symmetric
on a voxel grid, and training on them absorbs that error. What does become redundant
is extra rotation coverage for its own sake, such as rehearsing the base tree in all
four fixed styles (part of v2).

## Scaling to 32^3

**Why thin branches vanished.** Tree height and branch, root and offset lengths scale
with the grid size, but trunk, branch and leaf radii do not (`targets_3d.py`: radii
come from the genes alone, with floors of 0.5-0.75 voxels). At 32^3 a tree is twice
as long and just as many voxels thick, so its branches are proportionally half as
thick and mostly one voxel wide. Soft Dice and IoU weight voxels equally, so a
one-voxel branch costs little to lose, and one cell dropping below the alive
threshold under stochastic updates cuts it off. Fixes, roughly in order of value:

1. Scale every radius and radius floor with `size / 16`, keeping proportions at any
   resolution. 16^3 targets, and so the benchmark, would be unchanged.
2. Add a thin-structure term, such as a centreline (clDice-style) or skeleton-
   recall loss, so losing a branch costs what it should; the largest-component gate
   already measures the failure.
3. Keep `steer_style` and `gene_modulation`; their effects do not depend on size.

**Why it is slow, and what helps.** A 32^3 grid has 8x the cells, and signals cross it
one cell per step, so growth needs about twice the steps: roughly 16x the work per
update, with smaller batches to fit memory. Levers:

- *Skip empty space.* The share of cells that can change falls with resolution
  (19.8% at 16^3; thin trees fill far less of a 32^3 grid), so sparse computation pays
  off far more than at 16^3, where its ceiling is 1/0.198 = 5x. In PyTorch this means
  processing only active blocks (for example 8^3 tiles that hold living cells).
- *Fewer steps.* Grow coarse at 16^3, upsample, and refine at 32^3; or let cells read a
  pooled coarse channel so signals cross the grid in fewer steps.
- *Reduced precision* gains only about 10% on this GPU (6.1 vs 5.5 TFLOPS).

## Speed ceiling

Measured on this machine (Apple M4 Pro, 16 GPU cores, PyTorch 2.14, MPS):

| Quantity | Value |
| --- | ---: |
| Best matmul throughput, fp32 / fp16 | 5.48 / 6.06 TFLOPS |
| Throughput at the model's own shapes (32,768 cells x 80 -> 64 -> 13, forward + backward) | 0.89 TFLOPS |
| Fixed GPU cost per dispatched operation | 3.1 us |
| CPU time to issue one update's 60-step forward + backward | 18.6 ms |
| Cells a training step can change (realistic batch, 60 steps) | 19.8% |
| Time per update: before / after compiling for Metal | 213 / 94 ms |

**Lower bound on one update.** Exact backpropagation through a mean of 60 steps
(36 growth + 24 persistence) at batch 8 needs, per changeable cell and step, at least
the network's matrix multiplies: 11,904 FLOPs forward and 21,888 backward (weight
gradients, plus the input gradients that carry the signal back through the state).
Over 19.8% of 8 x 16^3 cells and 60 steps that is 13.2 GFLOP, ignoring perception,
masks, losses and the optimizer. At 100% of the best throughput this GPU reaches on
any matmul, that is **2.4 ms**, which assumes a perfect custom kernel that skips every
cell that cannot change.

- 100x over the current code needs 0.94 ms per update: 2.5x below that idealized floor.
- 100x over the original 213 ms needs 2.13 ms: below the idealized floor (2.4 ms
  at the fp32 rate, 2.2 ms even at the fp16 rate).
- At the rate the GPU actually reaches on these small matrices (0.89 TFLOPS), the
  floor is about 15 ms, about 6x faster than today: the realistic ceiling with
  custom fused kernels.
- Within PyTorch, issuing one update's operations takes 18.6 ms of CPU time, so an
  update cannot drop much below about 20 ms however fast the GPU is (about 5x).

The remaining levers change the algorithm rather than its speed: fewer updates,
steps or batch members. The training loss keeps rising as the curriculum widens and
does not plateau, so cutting updates removes training rather than idle time. A
datacenter GPU has roughly 10x this throughput, which is where 100x would come from.

## Accuracy ceiling

Every benchmark metric is a fraction that cannot exceed 1:

| Metric | Published `pair_on` | Best possible | Largest possible gain |
| --- | ---: | ---: | ---: |
| Base-tree IoU | .974 | 1 | 1.03x |
| Material accuracy | .926 | 1 | 1.08x |
| Mean shape IoU | .525 | 1 | 1.9x |
| Live-edit accuracy | .446 | 1 | 2.2x |
| Gene response | .365 | 1 | 2.7x |
| Worst-case IoU | .103 | 1 | 9.7x |

A 100x gain is impossible on every metric. Read as 100x less error, it would need
gene response .994 and mean IoU .995.

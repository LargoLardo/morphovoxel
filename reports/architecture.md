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

| Arm | Weights | Minutes | Gene response | Mean IoU | Worst IoU | Base IoU (style 42) | Max state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current` | 6,029 | 14.2 | 0.335 | 0.499 | 0.018 | 0.938 | 8.2 |
| `modulated` | 7,053 | 15.5 | 0.360 | 0.562 | 0.230 | 0.971 | 11.9 |
| `deeper` | 10,189 | 20.3 | 0.356 | 0.560 | 0.258 | 0.990 | 8.4 |
| `steered` | 6,029 | 16.1 | 0.468 | 0.589 | 0.307 | 0.916 | 7.5 |
| **`steered_modulated`** | 7,053 | 17.6 | 0.450 | **0.641** | **0.409** | **0.990** | 13.9 |
| `v2` | 6,029 | 17.9 | 0.262 | 0.394 | 0.179 | 0.539 | 4.6 |
| `combined` | 7,053 | 26.3 | 0.354 | 0.507 | 0.072 | 0.715 | 4.0 |
| `steered_clip5` | 6,029 | 20.2 | 0.429 | 0.612 | 0.346 | 0.960 | 7.8 |
| `steered_clip20` | 6,029 | 20.1 | 0.436 | 0.622 | 0.367 | 0.909 | 7.2 |
| `steered_pair3` | 6,029 | 19.7 | **0.483** | 0.579 | 0.201 | 0.975 | 8.8 |
| `steered_modulated_clamp` | 7,053 | 23.1 | 0.375 | 0.607 | 0.192 | 0.968 | 4.0 |
| `steered_modulated_fresh` | 7,053 | 18.0 | 0.400 | 0.515 | 0.061 | 0.742 | 13.7 |

No arm left a dead case. Differences from `current`, paired over benchmark cases
(95% intervals):

| Arm | Gene response | Shape IoU |
| --- | ---: | ---: |
| `modulated` | +0.025 [-0.001, +0.053] | +0.062 [+0.049, +0.077] |
| `deeper` | +0.021 [+0.002, +0.042] | +0.060 [+0.050, +0.071] |
| `steered` | +0.133 [+0.094, +0.176] | +0.088 [+0.073, +0.104] |
| `steered_modulated` | +0.115 [+0.073, +0.161] | +0.141 [+0.125, +0.158] |
| `v2` | -0.073 [-0.107, -0.039] | -0.110 [-0.129, -0.090] |
| `combined` | +0.019 [-0.016, +0.056] | +0.006 [-0.017, +0.029] |
| `steered_clip5` | +0.094 [+0.052, +0.141] | +0.112 [+0.097, +0.127] |
| `steered_clip20` | +0.101 [+0.064, +0.142] | +0.121 [+0.105, +0.138] |
| `steered_pair3` | +0.148 [+0.120, +0.178] | +0.080 [+0.065, +0.094] |
| `steered_modulated_clamp` | +0.040 [-0.000, +0.085] | +0.108 [+0.094, +0.121] |
| `steered_modulated_fresh` | +0.065 [+0.032, +0.101] | +0.013 [-0.005, +0.031] |

`runs/ARCHITECTURE/summary.md` also has the response per gene.

- **Steering is the largest single gain**: gene response +0.133 and shape IoU +0.088
  at no extra weights. The asymmetry gene shows why: it pushes the crown sideways in
  a style-dependent direction, and its response rises from 0.09 to 0.53 once cells
  read in the tree's frame.
- **FiLM and the deeper layer** each add about +0.06 IoU on their own. On top of
  steering, FiLM adds IoU (+0.141 against +0.088) and lifts the worst tree from .307
  to .409; its gene response is within noise of steering alone.
- **`steered_modulated` is the best overall** and is what `configs/tree_family_v3.yaml`
  trains: the highest mean and worst IoU, base tree at .990. It does not bound the
  state (max 13.9 over 1,024 steps).
- **v2's regression comes mostly from `fresh_fraction`.** Adding only that change
  (0.25 to 0.0625) to `steered_modulated` drops the base tree from .990 to .742 and
  mean IoU from .641 to .515. The likely cause is that the model then practises
  growing from a single cell a quarter as often, and every benchmark growth starts
  from one. The other five v2 changes have not been tested one at a time.
- **The clamp** keeps every channel within +-4 but costs mean IoU (.641 to .607) and
  gene response (.450 to .375).
- **Gradient clip 5 or 20, and pair weight 3**, trade measures against each other
  within about the noise of `steered`. Pair weight 3 has the highest gene response
  (.483) but a weaker worst tree (.201).

## Notes on steering for later work

**Rotation is an input, not a training trick.** A steered model reads the style
angle from its genome at every step, so it grows whatever orientation the genome
asks for, during training, in the dashboard and in the benchmark. Today the angle
comes from the style seed (phase = seed x 1.618e-6), which also sets the style's
small per-branch quirks. The web app now separates the two: its Facing slider adds
an angle to the steering frame only, and the network's genome input stays the
style's. At 0 degrees it is the trained model. For a quarter turn the update rule
is exactly the turned rule: with the state and update masks turned too, it grows the
turned tree to float rounding (tested in JavaScript; WGSL matches the JavaScript at
any angle). In the app the update masks are still drawn in grid order, so a turned
tree differs in small details, as two growth seeds do. Other angles are close, since
a cube grid is only approximately the same from every angle.

**Who sets the orientation in a game.** Whatever places the tree: a player's facing
when planting, a world generator's random choice, or the block's stored facing. It
is stored with the tree like any block state, and the tree never has to work it
out. Minecraft-style worlds turn things in quarter turns, which steering handles
exactly. Several trees in one world need the per-cell genome described below.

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

A follow-up study trained short weeping specialists at 32^3 (batch 4, 150-300
updates, warm-started unless stated, 8 evaluation seeds) and measured cost, memory
and sparse variants. Two other jobs shared the GPU, so every comparison ran back to
back under the same load. Short runs show early trends, not converged accuracy.
Scripts and logs are in the session's scratch space, not in the repo.

**Why thin branches vanished.** Lengths scale with the grid but radii did not, so at
32^3 a tree was twice as long and just as many voxels thick: one-voxel branch paths
2.6x longer (113 voxels against 44), in a tree filling 0.7% of the grid. One-voxel
branches themselves are not the problem; at 16^3 every branch voxel is one wide and
the model reproduces them at IoU .99. Nor is the loss: per-material `branch_dice`
(weight 2) prices losing every branch at about 2.4 at both 16^3 and 32^3. The long
thin paths fail in growth. After 150 updates on the old targets, half of the
missing branch cells never joined the living region, and the tree split from about 7
pieces at step 48 to 12-18 by step 256 (largest piece .47-.76 of the tree).

**Done in this change:**

1. **Proportional radii (target version 7).** Every radius, radius floor and short
   voxel offset (the base's height above the floor, the spire tip, root depth) scales
   with `size / 16` above 16^3. Smaller grids keep the 16^3 values (radii under half
   a voxel would not rasterize), and 16^3 targets are byte-identical, so the benchmark
   is unchanged (a test pins their digest). Against the 16^3 tree upscaled 2x (27
   genomes), a 32^3 tree had 27% of its volume and overlapped it at IoU .13; it now
   has 94% and IoU .59. The thinnest genome (all genes -1) reaches 61%: at 16^3 its
   0.5-voxel radii rasterize to one-voxel lines, fatter than their radius. In
   training, the tree held together: 3.4 pieces at step 256 (was 12-18), largest piece
   .98, branch recall .71 (was .42-.52), peak IoU .41 (was .18-.20).
2. **`loss_weights.cldice`, untested in training.** A soft-skeleton centreline overlap.
   With radii scaled, the missing thin voxels are mostly living cells left at low
   occupancy (only 12-16% are dead), which an occupancy-level centreline term
   addresses. For typical trees, removing every branch costs 1.5-3x more under it
   than under soft Dice (branches are 15-29% of the volume, 24-63% of the
   centreline); `branch_dice` already prices whole branches, so its added value is on
   partly faded ones. Erosion depth grows with the grid (3 rounds at 16^3, 6 at
   32^3). Off by default; it compiles for Metal training.
3. **Warm start from 16^3 weights.** A specialist accepts `initialize_from_checkpoint`
   from a smaller-grid specialist (same architecture; fresh pool and optimizer). The
   rule does not depend on grid size. At 150 updates: IoU .48-.50 against .14 from
   scratch, which also overgrew 4x.

**Cost, measured.** Per update 5.1x the 16^3 time at the same horizon (842 against
166 ms on the shared GPU) and an estimated 8-10x with horizons doubled. Per
cell-step the GPU is more efficient at 32^3 (41-57 against 84 ns). Memory is the
limit: 590 B per cell-step, so batch 8 at doubled horizons needs about 25 GB, and
about 11 fits Metal's 37.4 GB working set on an idle machine. 8,000 updates (batch
8, doubled horizons) would take roughly 2 hours unshared, against 12.5 minutes at
16^3 (estimate). A full tree is 20-23 cells from the seed (9-13 at 16^3).

**Further levers, ranked by measured effect** (equal training time, about 133 s,
radius-scaled targets):

| Lever | IoU at step 96 | Largest piece, step 256 | Branch recall | Status |
| --- | ---: | ---: | ---: | --- |
| Grow from seed, doubled horizons (growth 48-96, persistence 32-64) | .48 / .50 | .81 / .90 | .74 / .71 | baseline |
| Grow from seed, 16^3 horizons (24-48, 16-32) | .66 | 1.00 | .84 | config only |
| Coarse-to-fine: grow at 16^3, upsample 2x, refine (16-32, 16-32) | .80 / .80 | 1.00 | .91 / .90 | not built |

- *Keep the 16^3 horizons* (`rollout_steps: [24, 48]`, `persistence_steps:
  [16, 32]`): +0.17 IoU at equal time, no code change. Fresh seeds finish growing
  across several updates through the pool. Check long-rollout persistence before
  relying on it.
- *Coarse-to-fine*: the largest gain, +0.31 IoU at equal time and +0.25 at equal
  updates, over two seeds, needing the scale-consistent targets above. But the 32^3
  rule would never grow from one cell: pool seeding, validation, the benchmark, the
  viewer and the web app would all need the two-stage growth. About 2-3 days;
  regeneration and gene edits at 32^3 untested.
- *Gradient checkpointing over steps*: peak memory 9.1 to 2.1 GB at +65-90% time,
  with exactly the same loss and gradients when update masks are drawn up front.
  Makes batch 8-32 practical. About half a day.
- *Active blocks, now `active_blocks: 4`*: the prototype below became an opt-in model
  setting. Each step reads the active count once (one GPU-to-CPU wait) and sizes the
  list to fit, rounded up to a sixteenth of all blocks, so it can never overflow; that
  read costs about 14% of the rollout gain. Two 32^3 weeping-specialist runs from the
  same seed (warm start, 16^3 horizons, batch 4, 450 updates): steady-state time per
  update 371 ms dense against 305 ms with blocks (1.22x), driver memory 6.1 GB against
  3.1-4.1 GB, and the same loss curve (identical for the first updates, then within
  float noise: mean loss 2.673 against 2.655 over updates 151-300). The whole update
  gains less than the rollout alone because losses, the pool and the optimizer step
  do not shrink. The prototype, which sized its list from a dry run:
  each step, list the 4^3 blocks that
  hold living cells on the GPU in a fixed-length list (no CPU wait), compute
  neighbour readings only for listed blocks (torch.compile fuses the stencil into the
  gather), run the network only there, and scatter back. Exact, since cells outside
  the living region have their update zeroed anyway (gradients agree to 3e-7). One
  training update on the idle GPU, the study's 32^3 model and a pool-like batch:

  | 32^3 setting | Dense | 4^3 blocks | Speed | Activation memory |
  | --- | ---: | ---: | ---: | ---: |
  | batch 4, 60 steps | 398 ms | 270 ms | 1.48x | 3.9 to 0.93 GB (0.24x) |
  | batch 8, 60 steps | 797 ms | 602 ms | 1.32x | 7.8 to 1.95 GB (0.25x) |
  | batch 4, 120 steps | 724 ms | 533 ms | 1.36x | 7.8 to 1.87 GB (0.24x) |

  Unfused, the same blocks ran 22-29% slower than dense: copying the whole grid's
  readings into block order cost more than the skipped work. 2^3 blocks save the
  most memory (0.16x) but run 5-13% slower; 8^3 blocks are about as fast as dense at
  0.52x memory. At 16^3 it does not pay (the tree fills 53% of the 4^3 blocks; 0.93x
  speed at 0.6x memory). Compared with gradient checkpointing (4.4x less memory, 65-90%
  slower), blocks give about as much memory back while running faster, and the two
  combine. Not yet covered: the trainer's paired and persistence rollouts, a running
  list-length estimate with a dense rerun on overflow, and other tree families.
- *Not worth it*: the earlier sparse variants (per-cell gathers and halo tiles, 14%
  faster to 280% slower; refreshing the active set less often than every step pads
  it to most of the grid), reduced precision as a speed lever (memory -44%, speed
  unchanged, and bf16 gradients drift over 60 steps, cosine .63 against fp32), and
  wider networks (+34-57% time without faster growth).
- *Untested*: dilated perception or a pooled coarse channel. The trained 16^3 model
  grows 1.6-2x slower than an ideal rule at fire rate .5, which bounds the saving.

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

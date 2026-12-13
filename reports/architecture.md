# Architecture comparison and performance ceilings

December 2026. Every arm grows the weeping tree from `runs/ABL_specialist` for 8,000
updates (seed 0) and is scored on the fixed benchmark (140 growths of 1,024 steps,
protocol 1). Unless marked v2, an arm is the ablations' `pair_on`
recipe. `scripts/run_architecture.py` trains and scores every arm and writes the
tables below to `runs/ARCHITECTURE/summary.md`. Single-seed results: intervals are
paired bootstrap 95% intervals over benchmark cases, so they cover case-to-case
spread, not seed-to-seed spread.

The later sections cover the website models built from these results: [two networks per
tree](#two-networks-per-tree), for live remodelling, and the [final website
models](#final-website-models) (48,000 updates per family), followed by a preliminary
[capacity test](#capacity-memory-channels-and-width-preliminary) and [benchmark protocol
2](#benchmark-protocol-2-no-peak-state-or-occupancy-gate), which drops the peak-state and occupancy gates. The current website models are [version
2](#website-models-version-2-16-channels-two-128-unit-layers).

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

## Two networks per tree

**Result.** One network cannot both grow good trees from a seed and remodel grown trees
when their genes change. Two networks of the same shape can:

- the gene model grows the tree from a seed;
- an edit model takes over the first time genes change on a grown tree.

Together they keep the gene model's fresh growth and remodel slightly better than the edit
model alone, in every family. The website now ships both networks per tree, and switches
between them.

**The problem.** Edit training (`gene_transition`) teaches a network to remodel a grown
tree, but it costs fresh growth (see "Choosing the edit fine-tune" below). Six variants
of the fine-tune tried to remove that cost:

- the learning rate, constant or cosine (and a lower one);
- restarts in variation batches;
- a warmup.

All ended at the same balance. In the 48,000-update models the cost is .07–.29 mean IoU
(table below), and broad canopy's edit model also loses 41 of 140 fresh growths. This is a
capacity limit of a network with 8 memory channels per voxel and about 11,000 weights, not
a tuning problem.

**The idea.** The two jobs happen at different times. A tree is grown from a seed first;
remodelling only starts once someone changes a gene. So each job can have its own network:

- the gene model grows the tree;
- the edit model is swapped in when genes change on a grown tree, inheriting the grown
  state, step count and update order.

Both networks have the same shape, steering and gene scale, so the swap needs no
conversion. The edit model was fine-tuned from the gene model, so it reads the gene
model's hidden channels the same way.

**Measurement.** `final/handoff.py` (scratch) runs `scripts/live_eval.py`'s measurement
unchanged, except for which network runs each phase:
- the gene model grows the fresh trees and the 512-step source tree;
- the edit model runs every step after the edit, and the undo.

Same styles, fire seeds, shared update masks, edits (each shape gene to ±1 and ±.5) and
horizons as the single-network numbers.

Live edit is accuracy on the voxels whose target changes, 1,024 steps after the edit.
Fresh IoU is the benchmark's mean shape IoU:

| Family | Doing nothing | Gene model | Edit model | **Both** | Fresh IoU, both (gene model) | Fresh IoU, edit model | Dead fresh growths, both / edit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weeping | .112 | .157 | .601 | **.608** | **.698** | .530 | 0 / 2 |
| Conifer | .003 | .034 | .742 | **.763** | **.837** | .698 | 0 / 2 |
| Broad canopy | .093 | | .601 | **.623** | **.718** | .432 | 4 / 41 |
| Branching | .091 | .163 | .593 | **.606** | **.664** | .597 | 19 / 4 |

(The 16,000-update weeping prep models showed the same: both .555 live and .652 fresh,
against .532 and .514 for the edit model alone.)

- **The handoff is clean.** With both networks, live edits are .007–.022 better than with
  the edit model growing its own source tree. Undo (genes back to base) is equal or better
  (.66–.89 IoU to the base target).
- **Edits settle fast.** Accuracy reaches its plateau 64–256 steps after the change
  (conifer: .42 at 16 steps, .77 at 64, .76 at 1,024).
- **Conifer passes the .70 live-edit goal on this measure** (.763). The others reach
  about .61. Additions are the hardest part of an edit in weeping and broad canopy (.52
  and .50 of added voxels right, against .63 and .67 of removed ones).
- **Branching is the one family where the edit model's fresh growth dies less** (4 dead
  against 19). Its gene model has a fragile style (17 of 19 deaths in one style and fire
  seed).

**In the app.** `scripts/export_web.py` writes format 3: each family's model may carry
`edit`, a second network that must have the same layers, steering, gene scale and fire
rate (tested). It also carries the two-network live-edit score.

`web/src/main.js` keeps a growth world and an edit world per family. Remodel mode
switches to the edit world with `adopt` (the same handoff used when switching between
the GPU and CPU). Planting a new tree switches back. In Chrome, remodelling a grown
conifer to height +1 continued the step count and grew it from 180 to 357 cells, with no
console errors.

The download grows from about 150 KB to about 470 KB: two networks per family, each with
a second hidden layer.

**Costs and limits.**
- Each tree needs two networks trained and shipped.
- A cut or a regrowth after an edit continues on the edit model, which grows less well
  from scratch. Only planting returns to the gene model.
- The edit model runs only in remodel mode. In regrow mode (the default), every gene
  change regrows the tree from a seed with the gene model.

## Final website models

December 2026. Each family's website model is a gene model trained for 48,000 updates
from its specialist, plus an edit model fine-tuned from it for 4,000 updates (see "Two
networks per tree" above). Scores use the fixed benchmark (protocol unchanged) and the
fixed `scripts/live_eval.py`, on `latest.pt` except for broad canopy (below). The scratch
launchers were `final_models.py gene <family>` and `final_live.py <family>`, run from a
frozen snapshot at f530026.

### Results

Gene models, against the models on the website before them (old → new):

| Family | Gene response | Mean shape IoU | Worst shape IoU | Base IoU (style 42) | Dead growths | Peak state |
| --- | --- | --- | --- | --- | --- | --- |
| Weeping | .450 → **.680** | .642 → **.698** | .409 → **.423** | .990 → **.997** | 0 → 0 | 13.9 → 20.0 |
| Conifer | .589 → **.701** | .807 → **.837** | .634 → .568 | .921 → **.997** | 0 → 0 | 14.4 → 14.5 |
| Broad canopy | .496 → **.713** | .634 → **.718** | .326 → .000 | .989 → **1.000** | 0 → 4 | 18.4 → 21.5 |
| Branching | .531 → **.665** | .668 → .664 | .000 → .000 | .966 → **.996** | 6 → 19 | 13.6 → 21.0 |

The old conifer was a plain cone (target version 6). No model passes the benchmark, which
needs every case to pass every gate. Cases passing each gate, old → new:

| Gate | Needs | Weeping | Conifer | Broad canopy | Branching |
| --- | --- | --- | --- | --- | --- |
| Base IoU, style 42 | ≥ .90 | 2/2 → 2/2 | 1/2 → 2/2 | 2/2 → 2/2 | 2/2 → 2/2 |
| Every other shape IoU | ≥ .70 | 42 → 78 of 138 | 127 → 115 of 138 | 33 → 100 of 138 | 73 → 102 of 138 |
| Gene response | ≥ .70 | 8 → 64 of 128 | 54 → 78 of 128 | 22 → 66 of 128 | 22 → 72 of 128 |
| Material accuracy | ≥ .90 | 139 → 134 of 140 | 140 → 140 | 134 → 132 of 140 | 128 → 120 of 140 |
| Largest connected fraction | ≥ .85 | 116 → 119 of 140 | 140 → 139 of 140 | 139 → 136 of 140 | 119 → 117 of 140 |
| Late drift | ≤ .05 | 138 → 139 of 140 | 140 → 140 | 136 → 135 of 140 | 138 → 140 of 140 |
| Peak state (protocol 1 only) | ≤ 4 | fail → fail | fail → fail | fail → fail | fail → fail |
| Occupancy within 0–1 (protocol 1 only) | every cell | fail → fail | fail → fail | fail → fail | fail → fail |

Gene response fails almost only on half-size edits:

| Edit size | Weeping | Conifer | Broad canopy | Branching |
| --- | --- | --- | --- | --- |
| ±1: response (cases passing) | .80 (28/32) | .92 (32/32) | .83 (26/32) | .77 (26/32) |
| ±.5: response (cases passing) | .56 (4/32) | .48 (7/32) | .60 (7/32) | .56 (10/32) |

Training pairs for the five focused genes always use ±1. The other genes use
in-between values half the time.

- **Broad canopy diverged** after about 35,000 updates. Its loss rose from a median of
  2.5 to 15, and its trees shrank (156 to 69 voxels in validation) and fragmented (largest
  component .97 to .38). The run was stopped at 45,238 updates. Its model is `best.pt` from
  step 28,500, which validation chose before the collapse.
- **The last 20,000 updates bought little.** Varied-tree validation IoU rose about .015
  between 28,000 and 44,000 updates in every family. Validation gene response peaked near
  16,000 updates and stayed flat after that. Future long runs should be about 28,000
  updates, with the learning rate decayed over the last quarter.
- **Dead growths are now the weakest point.** 17 of branching's 19 come from one style and
  fire seed. Broad canopy's 4 all have a thin trunk or sparse branches. Branching
  survivors average .774 IoU (the old model's: .703).

### Choosing the recipe (weeping, 16,000 updates, seed 0)

Before the long runs, each candidate change was trained for 16,000 updates on the
weak-gene recipe (`weakgene_16k_height`). Minutes are wall time. The first run had the
GPU to itself; the other two shared it with four other runs.

| Arm | Minutes | Gene response | Mean IoU | Worst IoU | Base IoU (style 42) | Late drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `weakgene_16k_height` (constant rate) | 25.7 | **.645** | .643 | **.369** | .971 | .0005 |
| `_cos` (cosine to 10%) | 60.2* | .617 | .637 | .333 | **.993** | .0027 |
| `_deep_cos` (+ second hidden layer) | 75.2* | .635 | **.648** | .357 | .978 | .0005 |

\* shared GPU.

| Difference (paired, 95% interval) | Gene response | Shape IoU |
| --- | ---: | ---: |
| cosine − constant | −.028 [−.044, −.012] | −.005 [−.013, +.002] |
| deep + cosine − cosine | +.018 [+.004, +.032] | +.010 [+.003, +.019] |

- **Cosine decay hurts at this length.** The constant-rate model is still improving
  at 16,000 updates, so decaying the rate early gives up gene response.
- **The second hidden layer helps**, by a small, significant margin. The 48,000-update
  models therefore use the deeper network with a constant rate. That combination was
  not trained at 16,000 updates. In hindsight, the constant rate is the likely cause of
  broad canopy's late divergence.

### Choosing the edit fine-tune (from `ARCH_weakgene_16k_height_s0`, 3,000 updates)

Live edit is the share of changed voxels correct 1,024 steps after a gene change on a
512-step tree. Two reference points:

- **Doing nothing** (keeping the old tree) scores .136.
- **Regrowing from a seed** with the new genes scores .684.

| Arm | Live edit | Fresh mean IoU | Gene response | Worst IoU | Base IoU | Undo IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| source, no edit training | .193 | .643 | .645 | .369 | .971 | |
| `gt` (default mix, constant rate) | .532 | **.503** | .534 | .180 | .968 | .634 |
| `gt_cos` (cosine) | .524 | .490 | **.552** | .124 | **.993** | **.684** |
| `gt_old_lowlr` (rate 1e-4, old variation restarts) | .511 | .443 | .518 | .136 | .971 | .557 |
| `gt_vfresh50` (half of variation entries restart) | **.560** | .408 | .522 | .000 | .838 | .508 |
| `gt_warm` (500-update warmup) | .522 | .490 | .498 | **.203** | .886 | .571 |
| `gt_lowlr` (rate 1e-4) | .520 | .481 | **.556** | .154 | .932 | .601 |

- **Edit training is what makes live remodelling work.** It nearly triples live-edit
  accuracy (.19 to .52–.56).
- **It costs fresh growth**, about .14 mean IoU. Two levers were tested and neither
  removes the cost:
  - **More restarts in variation batches.** Fresh growth improves from 1/16 to 1/4
    restarts, but is worse at 1/2. More restarts leave less practice at holding a
    grown shape, and the benchmark scores trees at 1,024 steps.
  - **Warmup.** Every fine-tune loses about a quarter of the base tree's IoU in its
    first 500 updates, then slowly recovers. A warmup only delays that loss to the
    point where the rate reaches its full value. So the loss comes from switching
    task at full rate, not from the fresh optimizer state.
  - **A lower rate (1e-4).** It avoids the early loss (base tree .97 at update 500),
    but fresh growth still declines as the edits are learned, to the same level. The
    cost comes with learning edits in a network this size, not with how the
    fine-tune starts.
- **`gt` is the best balance** and is the final edit recipe, run for 4,000 updates.

## Capacity: memory channels and width (preliminary)

December 2026, after the website models. Does a bigger network get past the limits
above? Three weeping arms were trained from scratch with the same short schedule:

- a 3,000-update specialist;
- 6,000 gene updates (weak-gene recipe, constant rate);
- 1,500 edit updates.

The arms differ only in per-voxel memory (hidden state channels) and hidden width. One
seed each, so these numbers are a direction to test, not a result.

| Arm | Weights | Gene response | Mean IoU | Worst IoU | Base IoU | Dead | Validation: varied IoU / response (last 2,000 updates) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 channels, [64, 64] (website shape) | 11,213 | .322* | .298* | .000* | .434* | 66* | .559 / .650 |
| 16 channels, [64, 64] | 14,293 | .405 | .604 | .315 | .925 | 0 | .610 / .550 |
| **16 channels, [128, 128]** | 36,757 | **.685** | **.708** | **.341** | **.984** | 0 | **.659 / .708** |
| Website weeping model (8 channels, [64, 64], 56,000 updates) | 11,213 | .680 | .698 | .423 | .997 | 0 | |

\* The 8-channel arm's loss spiked in its last 1,000 updates (median 5.4 to 8.4), and the
benchmark scored `latest.pt` at that moment. Its validation, measured throughout, is the
fairer comparison. Validation never promoted a `best.pt`.

- **Width is the big lever.** With 16 channels, going from 64 to 128 hidden units raises
  gene response from .41 to .69 and mean IoU from .60 to .71. After only 9,000 updates
  it matches the website model, which had 56,000 updates, on gene response and mean
  shape (not yet on worst case).
- **Channels alone do not help yet.** At width 64, 16 channels beat 8 on shape in
  validation, but not on gene response. With 128 units and 8 channels untested, it is
  open whether memory adds anything on top of width.
- **Short edit stages lose more fresh growth.** After 1,500 edit updates, the wide arm
  edits at .468 (from .183), but its fresh mean IoU falls from .708 to .546. With two
  networks, fresh growth would stay at .708.
- **Late loss spikes appear in short runs too.** The constant rate spiked the
  8-channel arm and the wide arm (median 3.5 to 9.2 in its last 1,000 updates). A
  decay at the end of every run is needed.

**Cost**, measured on an idle Apple-silicon GPU:

| Arm | Training (updates/s, alone) | WebGPU 16^3 (ms/step) | WebGPU 32^3 | JS CPU 16^3 |
| --- | ---: | ---: | ---: | ---: |
| old website model (8 channels, [64]) | | .18 | .93 | 7.8 |
| 8 channels, [64, 64] | 7.2 | .23 | 1.19 | 14.2 |
| 16 channels, [64, 64] | 6.0 | .43 | 2.11 | 18.1 |
| 16 channels, [128, 128] | 4.0 | .70 | 4.65 | 47.9 |

- **Training.** The wide arm trains 1.8x slower per update, but reached the website
  model's level in about a sixth of the updates. That makes it about 3.5x faster to
  that quality: about 40 minutes against 2.2 hours of solo training.
- **Inference.** WebGPU stays well under a millisecond per step at 16^3. At 32^3 it costs
  4.65 ms per step, against 1.19 ms now. The JavaScript fallback becomes slow (48 ms
  per step).

### Grid: channels, width and layers

All eight combinations of 8 or 16 channels, width 64 or 128, and one or two hidden layers.
Each is weeping, with a 3,000-update specialist, then 6,000 gene updates from the
specialist's `best.pt`. Both stages decay the rate over their last quarter. One seed per
cell, trained with the Metal kernels (below) and no fallbacks.

| Channels | Width × layers | Gene response | Mean IoU | Worst IoU | Base IoU | Dead |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 64 × 1 | .583 | .574 | .000 | .968 | 4 |
| 16 | 64 × 1 | .635 | .650 | .338 | .984 | 0 |
| 8 | 64 × 2 (website shape) | .336 | .321 | .000 | .494 | 68 |
| 16 | 64 × 2 | .492 | .655 | .396 | 1.000 | 0 |
| 8 | 128 × 1 | .629 | .522 | .000 | .987 | 23 |
| 16 | 128 × 1 | .660 | .696 | .000 | 1.000 | 1 |
| 8 | 128 × 2 | .495 | .552 | .000 | .994 | 27 |
| **16** | **128 × 2** | **.688** | .694 | **.434** | .962 | **0** |

- **16 channels beat 8 at every size on shape:** mean IoU +.074, +.338, +.169 and +.139
  (all intervals above zero). On gene response the gain is large with two layers (+.156
  and +.193) and small or unclear with one (+.052, and +.031 [−.018, +.084]). Much of the
  8-channel deficit is dead seeds: 8-channel cells lost 4 to 68 growths, 16-channel cells
  0 or 1. These are 9,000-update results; the 8-channel website models reached .665–.713
  after 48,000.
- **Two layers vs one at 16 channels and width 128:** gene response +.028 [+.011, +.046],
  mostly on half-size edits (.540 against .486), and mean IoU equal (−.002 [−.016, +.015]).
  That is about twice the seed-to-seed difference measured below (.013). At width 64 the
  same comparison went the other way (−.143), on a specialist whose `best.pt` came early,
  so single cells can mislead.
- **Cost of the second layer:** 1.6× the training time (4.5 against 7.1 updates/s with
  the kernels, alone) and 1.9× the browser time (WebGPU .71 against .38 ms per step at
  16^3, 4.67 against 2.53 at 32^3; JS CPU 49 against 24 ms at 16^3).

### Screening the recipe at 16 channels, [128, 128]

Each arm continues the same weeping specialist (3,000 updates) for 6,000 gene updates with
the rate decayed over the last quarter, and changes one thing.

| Arm | Gene response (±1 / ±.5) | Mean IoU | Worst IoU | vs control: response | vs control: IoU |
| --- | --- | ---: | ---: | --- | --- |
| control | .678 (.81 / .54) | .716 | .462 | | |
| control, training seed 1 | .691 (.83 / .55) | .716 | .438 | +.013 [−.001, +.027] | .000 [−.007, +.007] |
| **asymmetry focus weight 2** | **.710 (.86 / .56)** | .723 | .483 | **+.032 [+.015, +.050]** | +.007 [−.000, +.015] |
| in-between values for focused genes, half the time | .683 (.76 / .60) | .659 | .294 | +.005 [−.023, +.034] | −.056 [−.068, −.045] |
| asymmetry focus + in-between values a fifth of the time | .683 (.81 / .56) | .717 | .442 | +.005 [−.013, +.023] | +.001 [−.010, +.012] |
| clamp every channel to ±4, occupancy to 0–1 | .609 (.74 / .47) | .660 | .377 | −.070 [−.102, −.040] | −.054 [−.063, −.046] |

- **Adopt the asymmetry focus.** It is the only arm clearly above the seed-to-seed
  difference. Asymmetry is the most common worst-case shape failure.
- **In-between practice does not fix half-size edits.** At half the time it raises
  half-size response (.60 against .54) but costs .056 mean IoU. At a fifth of the time, on
  top of the asymmetry focus, it does nothing for half-size edits (.56) and loses .027 of
  the focus's gain (−.027 [−.043, −.012]).
- **The clamp costs quality**, and with protocol 2 it no longer buys a gate. A clamp at 20
  was stopped unfinished once the gates it served were dropped.
- **Width and decay fix branching's dead seeds.** The same control on branching (its own
  3,000-update specialist) scored .698 response and .718 mean IoU with no dead growths,
  against .665, .664 and 19 dead for the 48,000-update website model.

### Metal kernels

`MORPHOVOXEL_METAL_FUSED=1` runs the network part of each training step in hand-written
Metal kernels (`morphovoxel/metal_fused.py`, opt-in). They skip empty tiles and fall back to
the standard path on any error. Gradients match the standard path to about 3e-7. Real
trainer, alone on the GPU, 300 updates per run, two to four runs each:

| Shape | Standard (updates/s) | Kernels | Speedup |
| --- | ---: | ---: | ---: |
| 8 channels, [64, 64] (website) | 7.1 | 9.8 | 1.39× |
| 16 channels, [128] | 6.7 | 7.1 | 1.07× |
| 16 channels, [128, 128] | 4.0 | 4.5 | 1.11× |

An isolated test of the update step measured 1.59× for the wide network. Grown trees fill
more of the grid than in that test, leaving fewer empty tiles to skip, and the network
is a smaller share of a real update.

**Next steps:**

1. **Retrain the website models at 16 channels and width 128**, with the asymmetry focus,
   for about 28,000 updates with the rate decayed over the last quarter (branching on
   target version 10). One against two hidden layers is the open choice.
2. **Find another fix for half-size edits.** They remain the main gene-response failure,
   and in-between practice did not help at either dose.
3. **Keep the browser fast:**
   - skip empty space (only living cells and their neighbours change; a tree fills 5–20%
     of the grid);
   - half precision in the shader;
   - distil the big network into a small one if 32^3 needs it.

## Benchmark protocol 2: no peak-state or occupancy gate

Protocol 1 had two gates that every model failed on values the app never shows:

- **peak state:** every value of every case within ±4 for all 1,024 steps;
- **occupancy:** every cell's occupancy within 0–1 at every step.

On 12 December 2026 the project owner decided to drop both, for a pass/fail list that marks
only failures you can see. Protocol 2 keeps the finiteness gate, still reports the peak
(`max_state`) and the share of cells outside 0–1 (`occupancy_violation`), and changes
nothing else: same panel, metrics and other gates. Scores are comparable across the two
protocols; only the pass/fail list loses `state_bounds` and `occupancy_bounds`. The
benchmark's live-edit check and `scripts/live_eval.py` follow the same settings.

The evidence is a 20,000-step run of each website network, about 20× the benchmark. It
uses 8 trees per network: the base genes in 2 styles and 6 random genomes at half range.
Every 1,000 steps it makes a cut like dragging the app's brush across the crown. In the
edit runs, the genes change every 2,500 steps and the edit network takes over at the first
change, as in the app's remodel mode. Peaks are tracked every step, as the benchmark does.

| Network | First 500 steps: hidden / materials / occupancy | Rest of the run: hidden / materials | Non-finite | Trees alive at the end |
| --- | --- | --- | ---: | ---: |
| Weeping, grow | 13.4 / 10.3 / −1.5 to 2.8 | 4.5 / 5.0 | 0 | 6/8 |
| Weeping, grow then edit | 13.4 / 10.3 / −1.5 to 2.8 | 4.8 / 7.1 | 0 | 0/8 |
| Conifer, grow | 13.8 / 10.2 / −1.1 to 2.4 | 3.4 / 5.0 | 0 | 6/8 |
| Conifer, grow then edit | 13.8 / 10.2 / −1.1 to 2.4 | 5.7 / 7.4 | 0 | 4/8 |
| Broad canopy, grow | 14.2 / 12.3 / −1.3 to 2.9 | 4.7 / 9.8 | 0 | 3/8 |
| Broad canopy, grow then edit | 14.2 / 12.3 / −1.3 to 2.9 | 5.2 / 8.8 | 0 | 0/8 |
| Branching, grow | 18.2 / 11.7 / −2.1 to 2.7 | 4.0 / 5.7 | 0 | 7/8 |
| Branching, grow then edit | 18.2 / 11.7 / −2.1 to 2.7 | 4.4 / 5.9 | 0 | 0/8 |

- **The large values are a growth spike.** They happen while a tree grows from its seed,
  then settle near 4 and do not creep. Cuts and gene changes cause smaller bursts, up to
  about 10 in the material channels. The benchmark's peaks of 14.5 to 21.5 come from the
  same spike on extreme genes.
- **Nothing visible depends on the peak.** The app draws a voxel when its occupancy passes
  a threshold, never shows hidden values, and computes in 32-bit floats.
- **Occupancy overshoots for the same reason.** It reaches about −2 to 3 while a tree
  grows from its seed, then drifts 0.1–0.3 outside 0–1 (more after cuts). The network adds
  an update each step and nothing pulls occupancy back into range; the losses only ask
  whether a voxel ends above or below 0.5. The app only compares occupancy with thresholds
  (0.5 to draw a voxel, 0.1 for the faint view and for living cells), so values past 1 act
  as 1 and below 0 as 0. **It would matter for smooth rendering** (surfaces interpolated
  from occupancy) or fading by fullness; then clamp occupancy (`state_clamp`) or penalise
  it in training (`seed_stability_weight` does this for the first growth steps).
- **Trees die from cuts, not instability.** The models were never trained with damage
  (`damage_probability` is 0 in every run), so 19 cuts without regrowth wear trees away,
  and the edit networks grow less well. Regrowth training is deferred.
- **A peak gate at 20 would not help.** Unclamped, it trips on the same harmless spike
  (broad canopy 21.5, branching 21.0); with a clamp at 20 it passes by construction. A
  clamp at 4 cost .070 gene response in screening.

Training is unchanged: the magnitude loss, validation ranking and `state_clamp` still use
the run's `state_limit` (4 by default).

## Website models, version 2 (16 channels, two 128-unit layers)

December 2026, after the [grid](#grid-channels-width-and-layers) and the screening. All
four families with 16 channels and width 128, with one and with two hidden layers: eight
streams trained side by side from a frozen snapshot (7aeb327, scratch launcher
`final28.py`), with the Metal kernels for the gene and edit stages:

- a 5,000-update specialist from scratch;
- 28,000 gene updates from its `best.pt`: the weak-gene recipe plus asymmetry focus
  weight 2, rate held for 21,000 updates and then decayed to 10%;
- 4,000 edit updates (gene transitions, constant rate) from the gene model's `latest.pt`.

Scores are benchmark protocol 2 on `latest.pt`; branching is on target version 10.

### Gene networks

| Family | Layers | Gene response | Mean IoU | Worst IoU | Base IoU | Dead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weeping | 1 | .727 | .659 | .000 | 1.000 | 24 |
| | **2** | **.805** | **.841** | **.525** | 1.000 | 0 |
| Conifer | 1 | collapsed (below) | | | | 140 |
| | **2** | **.775** | **.889** | **.641** | 1.000 | 0 |
| Broad canopy | 1 | .720 | .706 | .000 | 1.000 | 16 |
| | **2** | **.776** | **.823** | **.576** | .996 | 0 |
| Branching | 1 | .725 | .772 | .496 | 1.000 | 0 |
| | **2** | **.741** | .768 | .000 | .990 | 2 |

The previous website models scored .680/.698, .701/.837, .713/.718 and .665/.664 (gene
response / mean IoU; branching on the version 9 tree). **Two layers won in every family,
by far more than the grid's +.028**, and lost almost no growths. The 2-layer networks are
the website's gene networks, except branching's (below).

Cases passing each gate (2 layers; previous website model in brackets):

| Gate | Weeping | Conifer | Broad canopy | Branching |
| --- | --- | --- | --- | --- |
| Gene response ≥ .7 (of 128) | 100 (64) | 82 (78) | 92 (66) | 88 (72) |
| Shape IoU ≥ .7 (of 138) | 121 (78) | 126 (115) | 127 (100) | 110 (102) |
| Material ≥ .9 (of 140) | 140 (134) | 140 (140) | 140 (132) | 125 (120) |
| Largest component ≥ .85 (of 140) | 139 (119) | 140 (139) | 139 (136) | 124 (117) |
| Late drift ≤ .05 (of 140) | 140 (139) | 140 (140) | 140 (135) | 119 (140) |

Full-size edits (±1) score .88–.98 and pass in every case for weeping, conifer and broad
canopy. Half-size edits (±.5) score .57–.67 and pass in 28–56% of cases: still the main
gene-response failure. No family passes every gate; conifer fails only shape (12 cases)
and gene response.

**Still learning at 28,000 updates.** Before the decay, median loss fell 8–10% per 2,000
updates (weeping 2.10, 1.94, 1.76), and validation IoU on varied genomes rose to the end:

| Family | 12–16k | 16–20k | 20–24k | 24–28k |
| --- | ---: | ---: | ---: | ---: |
| Weeping | .608 | .703 | .735 | .762 |
| Conifer | .703 | .782 | .790 | .821 |
| Broad canopy | .706 | .719 | .739 | .770 |
| Branching | .629 | .651 | .679 | .715 |

Unlike the 64-wide models, whose last 20,000 updates bought little, these had not run out
of room: a longer run would probably help.

**The 1-layer conifer never trained.** Its specialist lost every seed by update 400. A batch
with no living cell gets no gradient, and its reseeds died the same way, so the loss sat at
one value for the remaining 4,600 specialist updates and all 28,000 gene and 4,000 edit
updates. It was a dead-seed accident, not a 1-layer limit. The trainer now stops a run once
the whole batch has been dead for 200 updates (`dead_batch_patience`).

**Time.** Eight streams at once ran slower than the grid: the 2-layer gene stages averaged
0.8 updates/s (9.5 hours), the 1-layer ones 1.1.

### Edit networks

Grown by the gene network and remodelled by the edit network (`scripts/live_eval.py`
detail, as in [two networks per tree](#two-networks-per-tree)); previous website pair in
brackets:

| Family | Live edit | Shape after the edit | Undo back to base | Fresh growth IoU |
| --- | --- | --- | --- | --- |
| Weeping | .541 (.608) | .471 (.539) | .480 (.699) | .855 (.709) |
| Conifer | .753 (.763) | .816 (.747) | .945 (.893) | .901 (.843) |
| Broad canopy | .659 (.623) | .606 (.510) | .680 (.660) | .831 (.724) |
| Branching | .517 (.606) | .331 (.611) | .258 (.738) | .790 (.675) |

The gene networks alone barely remodel: live edit .075, .089 and .074 for weeping,
branching and broad canopy, about what leaving the tree alone scores (.067–.072). So every
family keeps an edit network, but weeping's and branching's remodel worse than before.

**Not the learning rate.** The gene stage ends at 10% of the rate and the edit stage
restarts at the full rate with a fresh optimizer, so a rate shock was the first
suspect. Repeating the weeping and branching edit stages with gentler rates did not help:

| Edit stage rate | Weeping: live edit / fresh mean IoU | Branching: live edit / fresh mean IoU |
| --- | --- | --- |
| 3e-4 constant (used) | .546 / .565 | .506 / .377 |
| 1e-4 decayed to 1e-5 | .494 / .662 | .483 / .330 |
| 3e-5 constant | .462 / .670 | .379 / .441 |

(Edit network alone.) Gentler rates keep more fresh growth but learn less remodelling.
An earlier reading that validation collapsed in the edit stage's first 500 updates
compared two different validation panels: the edit stage validates only gene transitions.

**Open hypotheses:**

1. **Too few edit updates for a network three times larger.** Weeping's and branching's
   edit losses stayed flat for all 4,000 updates (about 10 and 11–14); conifer's, which
   matched the previous model, fell from 6.5 to 1.7. A longer edit stage tests this.
2. **A firmer grower is harder to reshape.** The 2-layer trees hold their shape (the gene
   network alone changes almost nothing), and the 1-layer edit networks, from weaker gene
   models, remodelled better (weeping .630, branching .660, edit network alone).
3. **Branching's new tree is the hardest to restructure:** limb count, length and
   asymmetry change its structure, and its gene network is the weakest of the four.

### Branching keeps growing: it ships with one layer

Run to 2,048 steps (twice the benchmark), the 2-layer branching trees do not stay finished.
The base tree matches its target at step 1,024, sprouts about 45 cells near step 1,300 and
reaches 268 cells (target 208, IoU .73) by 2,048; larger-crowned genomes grow faster. The
visible tree sits still while its hidden state climbs steadily (mean |hidden| over living
cells 1.1 at step 128, 2.4 at 1,280; largest 3.8 to 9.9) until a burst of growth fires. It
is growth, not flicker (under one voxel changes per step). Training never shows a tree
much older than about 1,000 steps, so nothing teaches the network to stop counting. The
other 2-layer networks stay put (weeping's hidden state creeps from 3.4 to 5.1 and levels
off; conifer adds a few voxels in one case), and so does the 1-layer branching network.

The website therefore uses the 1-layer branching pair: gene response .725, mean IoU .772,
worst IoU .496, no dead growths and no late drift, against .741, .768, .000, 2 and 21 for
two layers. With both networks it remodels at .671 (shape after the edit .572, undo .717)
against .517 (.331, .258), and grows fresh trees at .781 against .790. The real fix is
training with older trees, or penalising hidden values that keep changing in a finished
tree.

**Cost.** The four pairs are 1.4 MB instead of 470 KB. A WebGPU step at 16^3 takes 0.71 ms
(0.38 for branching) instead of 0.22, and the JavaScript fallback 49 ms instead of 14.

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

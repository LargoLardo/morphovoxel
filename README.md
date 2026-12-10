<h1 align="center">MorphoVoxel</h1>

<p align="center">
  <a href="https://github.com/LargoLardo/voxel_lab/actions/workflows/tests.yml"><img alt="tests" src="https://img.shields.io/github/actions/workflow/status/LargoLardo/voxel_lab/tests.yml?branch=main&label=tests&logo=github"></a>
  <img alt="python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-orange?logo=python&logoColor=white">
  <a href="https://pytorch.org"><img alt="PyTorch 2.2+" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <img alt="runs on CUDA, Apple Metal or CPU" src="https://img.shields.io/badge/runs%20on-CUDA%20%7C%20Apple%20Metal%20%7C%20CPU-blue">
  <a href="#results"><img alt="base tree IoU 0.97" src="https://img.shields.io/badge/base%20tree%20IoU-0.97-brightgreen"></a>
</p>

<p align="center">
  <img src="docs/assets/growth.png" alt="A weeping tree growing from one voxel, shown at steps 0, 4, 8, 12, 16, 24 and 1,024" width="100%">
  <br>
  <sub>A weeping tree growing from a single cell. Trunk and roots are brown, branches tan, leaves green.</sub>
</p>

Can a tree grow from a single cell if every voxel follows the same small rule, and can a
few genes decide what kind of tree it becomes?

MorphoVoxel trains 3D neural cellular automata (NCAs) on a 16×16×16 grid. Each voxel sees
only its 3×3×3 neighbourhood and runs the same small learned network, which adds an update
to its own state. A genome steers the result: a tree family (branching, conifer, broad
canopy or weeping), continuous genes such as height, canopy spread and branch angle, and a
style seed. Genes can also be changed on a fully grown tree, which then remodels itself in
place. A local dashboard trains models, shows growth live, and lets you edit genes on a
tree in 3D. A static [web app](#web-app) lets anyone grow the trained trees in their
browser, on their own GPU.

The short answer: the base weeping tree grows reliably and holds its shape (0.97 IoU after
1,024 steps), but the genes only partly steer it. Trees get about 37% of the voxels a gene
should change right, against a goal of 70%, so the weeping prototype has not yet passed its
benchmark. In the other three families, some seeds die in their first few steps and never
regrow.

## Results

Each weeping arm starts from the same specialist (8,000 updates from scratch) and trains for
another 8,000 updates with three training seeds; `live` continues from each `pair_on` checkpoint. Each final checkpoint is scored
on the fixed benchmark: 140 growths of 1,024 steps each, covering the base tree,
each of the eight shape genes at −1, −0.5, +0.5 and +1, and two combined edits, across two
styles and two random seeds. Values are means over the three seeds. Intervals are paired
bootstrap 95% intervals over benchmark cases and seeds.

| Arm | What changes | Gene response | Mean shape IoU | Base IoU | Live-edit accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `pair_on` | the default recipe | .365 | .525 | .974 | .446 |
| `pair_off` | no paired-gene loss | .223 | .544 | .960 | |
| `voxel_weight` | the paired loss's voxel weighting, without comparing pairs | .376 | .536 | .957 | |
| `rehearsal_off` | no base-rehearsal batches | .435 | .461 | .616 | |
| `live` | `pair_on`, then trained on live gene edits | .400 | .491 | .978 | .567 |

**The paired loss is what teaches the genes, and it works by weighting, not by comparison.**
Training batches hold pairs of trees that differ in one gene, with extra loss on the voxels
where their targets differ. This raises gene response by +0.142 [+0.119, +0.167] over
`pair_off`, at a small cost in shape IoU (−0.019 [−0.025, −0.012]). The voxel weighting alone
accounts for all of it: `voxel_weight` never compares the two members of a pair, yet beats
`pair_off` by +0.153 [+0.130, +0.176], and `pair_on` does no better than it (−0.011 [−0.022,
−0.000]). The gain is largest for genes that change few voxels (Spearman −0.90 between
voxels changed and gain). Canopy spread, which changes 55 voxels, gains +0.35. Height, which
changes 226, gains nothing.

**Base rehearsal is what keeps the original tree.** Without the one-in-four batches that
replay the original tree, gene response rises to .435, but the original tree falls from
.974 to .616 IoU (`pair_on` − `rehearsal_off` on base cases of both styles: +0.221 [+0.139,
+0.300]).

**Training on live edits improves live edits, but not enough yet.** Gene edits made to a
grown tree reach 56.7% accuracy after `live` training, up from 44.6% (+0.122 [+0.090,
+0.157] over 96 edits), and the base tree is unharmed. The goal is 70%.

**The paired loss helps every family, once dead seeds are set aside.** Repeating
`pair_on` against `pair_off` from each family's own specialist raises gene response for
branching by +0.090 [+0.061, +0.118], conifer by +0.105 [+0.086, +0.122] and broad canopy
by +0.141 [+0.118, +0.164], counting cases where both trees survived. Counting dead trees,
conifer `pair_on` looks far worse (−0.228 IoU). That gap comes from two seeds in which 63
and 68 of 140 growths died. Among trees that survived, the cost is −0.031 [−0.043, −0.019].

**Seeds die, and averages hide it.** A seed that loses its last live voxel can never
regrow. Deaths happen in the first few growth steps and depend on which cells the random
update mask fires, so a check that grows each tree once can miss them. Branching runs lost
11 to 84 of their 140 benchmark growths, in both arms. The ablation summary now counts
dead cases separately. The trainer's retention guard now grows each base tree from 64
fresh seeds and rejects checkpoints under which more of them die.

### Where it stands

The weeping prototype passes when every gate below holds, on the benchmark's seeds and again
on its held-out confirmation seeds, and the grown and edited trees also pass a visual check.
The gates are defined in [`morphovoxel/benchmark.py`](morphovoxel/benchmark.py).

Each shape gate must hold in every benchmark case, not just on average. Only the base tree
passes so far. These are the `pair_on` checkpoints, over all three seeds:

| Gate | Needs | Mean | Worst case | |
| --- | --- | ---: | ---: | :---: |
| Original-style base IoU | ≥ .90 | .974 | .956 | ✅ |
| Every other final shape IoU | ≥ .70 | .525 | .103 | ❌ |
| Material accuracy | ≥ .90 | .926 | .105 | ❌ |
| Largest connected fraction | ≥ .85 | .966 | .379 | ❌ |
| Late drift (896 → 1,024 steps) | ≤ .05 | .005 | .246 | ❌ |
| Peak state magnitude | ≤ 4 | 8.0 | 8.6 | ❌ |
| Cells with occupancy outside 0–1 | 0 | .246 | .258 | ❌ |
| Gene response | ≥ .70 | .365 | | ❌ |
| Live-edit accuracy | ≥ .70 | .446 (`live`: .567) | | ❌ |

Full tables, per-seed values and per-gene gains: [reports/ablations.md](reports/ablations.md).

## Quick start

Requires Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
.venv/bin/python -m morphovoxel.ui --open   # dashboard at http://127.0.0.1:8765
```

On Windows, use `.venv\Scripts\python` and backslashes in paths. Run all commands from the repository root.

`device: auto` picks CUDA, then Apple Metal (MPS), then CPU. Metal runs are seeded but not bit-for-bit deterministic, so repeated runs, and runs on different devices, can differ slightly.

## Dashboard

The sidebar has two groups.

- **Train** goes through the four stages in order: specialist, tree family, regeneration and environment. Each stage has its own colour, used on its sidebar number, page heading, run tags and job tags. A stage page has a form for a new run and a list of that stage's runs and jobs. The form is grouped into *What to train* (preset, tree type, curriculum, starting checkpoint), *Run* (name, device, live preview) and *Advanced* (quick settings and the full YAML config, both collapsed). Each run is one row; its settings and the delete action are behind ⋯.
- **Inspect** has three pages:
  - **View Checkpoints** opens a run in a 3D viewer, with controls grouped into *Open*, *Grow* and *Edit*. Play or step growth, compare it with its training target, then choose *Damage / erase* and click or drag on the tree to cut it and watch it regrow. *Edit genes* and *Edit environment* open the Tree Genome Lab and Environment Lab, which edit, validate and archive genomes.
  - **Stability Evaluation** runs a long pass/fail test.
  - **Variant Archive** lists saved genomes.

Explanations sit behind the small **?** next to a label. Hover over it, focus it with the keyboard, or tap it on a phone; Escape closes it. The dashboard follows the system's light or dark theme and works at phone width.

- Every active job has Pause, Resume and Stop. Pause keeps the process in memory; it is not a checkpoint, so shutting down still requires resuming from one.
- On macOS and Linux, restarting the dashboard reconnects running and paused jobs.

## Web app

[`web/`](web/) is a static Vite site that runs the trained trees in the visitor's browser:
pick a tree, change its genes, cut it and watch it grow back. No server does any work. The
weights (about 130 KB) download once, then every step runs on the visitor's GPU through
WebGPU, or in JavaScript where WebGPU is missing. Before using the GPU, the page runs three
steps on both and keeps the CPU if they disagree. Both backends give the same tree for the
same link, and the badge on the tree says which one is running; `?compute=cpu` forces the CPU.

```sh
cd web
npm install
npm run dev        # http://localhost:5173, reloads on save
npm run build      # static files in web/dist
npm run preview    # serve the build at http://localhost:4173
```

The network runs in [`web/src/nca/cpu.js`](web/src/nca/cpu.js) (JavaScript) and
[`web/src/nca/gpu.js`](web/src/nca/gpu.js) (WGSL compute shaders, generated from the layer
shapes). On the GPU, up to 256 steps go out in one submission and the state is read back once.
On an Apple M-series laptop in Chrome, Max speed runs about 6,000 steps a second on the GPU
and 500 on the CPU. Normal speed (24 steps a second) is smooth on either.

`tests/test_web.py` checks that the JavaScript and WGSL steps match PyTorch. The WGSL tests
need Dawn for Node (`npm install --no-save webgpu` in `web/`, about 130 MB, or set `MORPHOVOXEL_WEBGPU` to an
installed `webgpu` package) and are skipped without it.

To publish other runs, rewrite the models file and rebuild:

```sh
.venv/bin/python scripts/export_web.py                              # web/public/models.json from the default runs
.venv/bin/python scripts/export_web.py --model conifer=runs/<run>   # publish a different run for one tree
```

The export takes the checkpoint each run's `benchmark.json` scored, so the scores the site
shows match the models it runs.

### Deploying to Vercel

1. In Vercel, choose **Add New → Project** and import this repository.
2. Set **Root Directory** to `web`. Vercel detects Vite, builds with `npm run build` and
   serves `dist`.
3. Deploy. Each push to `main` deploys again, and each pull request gets a preview.

From the command line instead: `cd web && npx vercel` links the project and makes a preview,
and `npx vercel --prod` publishes it. Any static host works the same way: serve `web/dist`.

## Training pipeline

| Stage | Preset | Starts from |
|---|---|---|
| 1. Specialist: one tree type, learned from scratch | `tree_specialist.yaml` | nothing |
| 2. Tree family: basic families, then gene variation | `tree_family.yaml` | specialist `best.pt` |
| 3. Regeneration: training on damaged mature trees | `tree_regeneration.yaml` | family `best.pt` |
| 4. Environment: randomized light, water, obstacles and wind | `tree_environment.yaml` | regeneration `best.pt` |

```sh
.venv/bin/python -m morphovoxel.train --config configs/tree_specialist.yaml        # one stage
.venv/bin/python scripts/run_full_experiment.py --config configs/full_experiment.yaml   # all four; stops on the first failure
```

- Run stages in order, or point a config at a compatible checkpoint. Mismatched model shapes are rejected, never reinterpreted.
- Set `tree_genome.family` (`branching`, `conifer`, `broad_canopy` or `weeping`) to choose the specialist's tree type.
- `configs/smoke_tree_*.yaml` are tiny CPU checks of the pipeline; they don't produce useful models.

**Handoffs.** `initialize_from_checkpoint` copies weights, converting a specialist if needed, and starts a fresh optimizer, pool and curriculum; use it to switch curricula. `resume` continues the same curriculum with its saved optimizer, pool, random state and progress. The two are mutually exclusive.

**Run names.** Use a new `run_name` for each experiment. An existing run directory can only be reused by resuming a checkpoint from that same run.

**Recovering an interrupted run:** set `resume` to its `checkpoints/latest.pt`, remove the initialization settings, and set `iterations` to the number of additional updates.

### Curricula (`family_curriculum`)

| Value | Teaches |
|---|---|
| `full` (preset default) | basic families for the first 25% of updates, then gene variation |
| `basics` | the four families with neutral genes |
| `variation` | gene and style variation; the gene range widens from ±0.15 to ±1 by 45% of the budget |
| `transition` | switching a grown tree to another family in place |
| `gene_transition` | editing one gene on a grown tree in place, and back |

The input checkpoint sets the scope: a specialist trains only its tree type, and a family checkpoint trains all four. Variation and gene transitions inherit the checkpoint's architecture. A typical chain is specialist → basic families → variation → family transitions → gene transitions → regeneration. Use a new run name for each handoff.

## How training works

- **Paired one-gene examples.** Variation batches hold pairs that share style, environment, damage and random update mask, while exactly one gene differs. An extra loss on the voxels where the pair's targets differ, normalized per pair, makes genes with small visible effects count. `counterfactual_weight` sets its weight.
- **Base rehearsal.** One variation batch in four replays the original tree from its own pool. Gene-transition batches split 25% live edits, 25% continued growth, 25% base rehearsal and 25% earlier variation.
- **Retention guard.** The original tree is measured before training. `best.pt` is promoted only if every base and variation group stays within `transition_retention_tolerance: 0.05` of its starting IoU and material accuracy. Each base tree is also grown from 64 fresh seeds for 32 steps, and no more of them may die than did at the start. Gene-transition candidates must also pass long live-edit sessions: grow for 512 steps, then set each gene to +1, then −1, then back to base, running 1,024 steps after each edit.
- **Checkpoints.** `latest.pt` is saved every `validation_every` updates and at the end. `best.pt` may not exist if no candidate passes. Even when it exists, check that its validation report says `accepted: true` before treating it as stable.

## Useful settings

| Setting | Effect |
|---|---|
| `configs/tree_family_finetune.yaml` | 1,000-update fine-tune at learning rate 1e-4 for a plateaued variation checkpoint |
| `retain_initialized_base: true` | also protects the input checkpoint's base-shape gains |
| `gene_focus_weights: {height: 4, branch_length: 2}` | extra paired examples for chosen genes (integer weights 1–16) |
| `hidden_layers: [32, 32]` | multi-layer update network; overrides `model_width` |
| `gradient_accumulation: true`, `gradient_accumulation_steps: N` | larger effective batch at the same memory |
| `loss_weights: {occupancy_range_peak: 0.1}` | extra penalty on the worst occupancy-range violation |
| `seed_stability_weight`, `seed_stability_steps` | penalize state blow-up in the first growth steps |
| `counterfactual_weight: 0`, `counterfactual_loss_mode: changed_voxels`, `base_rehearsal: false` | ablation switches |

## Evaluation

**Training validation.** Validation grows fixed genome panels for 256 or more steps: boundary, random, interpolated and mutated genomes, plus each shape gene at ±0.75. It then damages the trees and lets them regrow. It checks:
- finite, bounded state; connectedness; drift;
- target IoU and material accuracy; damage recovery;
- `gene_response_accuracy`: accuracy on exactly the voxels that should change between paired genomes.

**Fixed benchmark.** It scores any 16³ single-tree gene checkpoint on 140 rollouts of 1,024 steps each: the base tree, 8 genes at four values and 2 combined edits, across two styles and two random seeds.

```sh
.venv/bin/python -m morphovoxel.benchmark runs/<run>/checkpoints/latest.pt --output runs/<run>/benchmark.json
```

Add `--confirmation` to score the held-out confirmation seeds instead. Use them only for a final claim, never to choose between models.

- `scripts/run_ablations.py` trains and scores the ablation study one run at a time, resuming where it stopped. It writes `runs/ABLATIONS/summary.md` with paired bootstrap confidence intervals and a count of dead seeds. For arms with dead seeds, it also compares only the cases where both trees survived. [reports/ablations.md](reports/ablations.md) is a snapshot of that summary.
- `scripts/render_growth.py runs/<run> out.png` renders a growth strip like the one at the top of this page.
- `scripts/run_v2.py` trains [`configs/tree_family_v2.yaml`](configs/tree_family_v2.yaml) once per tree family, then benchmarks each run. That config is the `pair_on` recipe plus four opt-in fixes aimed at the failing gates: a state penalty on every rollout step (`state_trajectory_weight`), base rehearsal across all fixed styles (`base_rehearsal_style_seeds`), an overgrowth loss relative to the target's size (`loss_weights.relative_volume`), and a longer stretch on the final curriculum mix (`curriculum_hold_iterations`). It has not been run yet. It cannot pass the occupancy gate, which needs a hard clamp in the model.

## GPU guidance

- **Preset sizing:** the full presets use FP32 at 16³. Family training uses batch 8. Regeneration and environment use batch 4 and cap the differentiable horizon at 96 steps, sized for a 6 GB RTX 4050 laptop GPU. Validation runs without gradients.
- **Larger grids and memory errors:** at 24³, start at batch 1–2. On out-of-memory errors, reduce batch size first, then rollout and persistence lengths, then hidden channels or width.
- **Run time:** the full chain takes several hours; plan for an overnight run.
- **CUDA:** install a CUDA PyTorch wheel from the [official selector](https://pytorch.org/get-started/locally/). Check it with `python -c "import torch; print(torch.cuda.is_available())"`.

## Outputs

Each `runs/<name>/` directory holds:
- the exact config;
- versioned checkpoints: `latest.pt`, `best.pt`, `basic_families.pt`;
- loss logs: `logs.csv`, `metrics/per_step.csv`;
- validation results: `metrics/persistence_validation.csv`, `metrics/retention_baseline.json`, `metrics/retention_validation.csv`, `metrics/live_transition_*.json`;
- rollouts, targets and visualizations.

`runs/` is ignored by git, so copy checkpoints separately between machines. Results worth keeping go in `reports/`.

```sh
.venv/bin/python -m morphovoxel.visualize --run-dir runs/<name>   # re-render growth.gif
.venv/bin/python -m morphovoxel.cleanup                           # preview disposable caches and artifacts
.venv/bin/python -m morphovoxel.cleanup --apply                   # delete them
```

Cleanup never touches `.venv`, `runs`, `variant_archive` or `graphify-out`.

## Compatibility

Tree targets are version 5 and genomes are schema version 2. Checkpoints trained on target versions 3–4 still load; resuming them rebuilds their pools and remeasures validation. Older targets and genomes, and mismatched architectures, are rejected.

## Further reading

- [docs/architecture.md](docs/architecture.md): model boundary, curriculum, validation, archive and compatibility details.
- Design references: [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), [Goal-Guided Neural Cellular Automata](https://arxiv.org/abs/2205.06806), [Neural Cellular Automata Manifold](https://openaccess.thecvf.com/content/CVPR2021/html/Hernandez_Neural_Cellular_Automata_Manifold_CVPR_2021_paper.html), [Growing 3D Artefacts and Functional Machines with Neural Cellular Automata](https://arxiv.org/abs/2103.08737).

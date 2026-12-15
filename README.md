<h1 align="center">MorphoVoxel</h1>

<p align="center">
  <a href="https://github.com/LargoLardo/voxel_lab/actions/workflows/tests.yml"><img alt="tests" src="https://img.shields.io/github/actions/workflow/status/LargoLardo/voxel_lab/tests.yml?branch=main&label=tests&logo=github"></a>
  <img alt="python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-orange?logo=python&logoColor=white">
  <a href="https://pytorch.org"><img alt="PyTorch 2.2+" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <img alt="runs on CUDA, Apple Metal or CPU" src="https://img.shields.io/badge/runs%20on-CUDA%20%7C%20Apple%20Metal%20%7C%20CPU-blue">
  <a href="#results"><img alt="gene response 0.72-0.81" src="https://img.shields.io/badge/gene%20response-0.72%E2%80%930.81-brightgreen"></a>
</p>

<p align="center">
  <img src="docs/assets/growth.png" alt="A branching tree growing from one voxel, shown at steps 0, 4, 8, 12, 16, 24 and 1,024" width="100%">
  <br>
  <sub>A branching tree growing from a single cell. Trunk and roots are brown, branches tan, leaves green.</sub>
</p>

Can a tree grow from a single cell if every voxel follows the same small rule, and can a
few genes decide what kind of tree it becomes?

MorphoVoxel trains 3D neural cellular automata (NCAs) on a 16×16×16 grid. Each voxel holds
a small state (occupancy, four material channels and 16 hidden "memory" channels), sees only
its 3×3×3 neighbourhood, and runs the same learned network to update itself. Nothing tells
a cell where it is; the tree emerges from local rules. A genome steers the result: a tree
family (branching, conifer, broad canopy or weeping), nine continuous genes such as height,
branch angle and canopy spread, and a style seed. Genes can also change on a fully grown
tree, which then remodels itself in place.

The repository has three parts: the training code and a fixed benchmark, a local dashboard
for training and inspecting models, and a static [web app](#web-app) that grows the trained
trees in the browser, on the visitor's own GPU.

<p align="center">
  <img src="docs/assets/web.png" alt="The web app with a grown branching tree and its gene sliders" width="90%">
</p>

## Results

The models on the website, against the ones they replaced. Each is scored by the fixed
benchmark: 140 growths of 1,024 steps covering the base tree, each of eight shape genes at
−1, −0.5, +0.5 and +1, and two combined edits, across two styles and two random seeds.

| Family | Gene response | Mean shape IoU | Worst shape IoU | Base IoU | Dead growths | Live edit |
| --- | --- | --- | --- | --- | --- | --- |
| Weeping | .680 → **.805** | .698 → **.841** | .423 → **.525** | .997 → **1.000** | 0 → 0 | .608 → .541 |
| Conifer | .701 → **.775** | .837 → **.889** | .568 → **.641** | .997 → **1.000** | 0 → 0 | .763 → .753 |
| Broad canopy | .713 → **.776** | .718 → **.823** | .000 → **.576** | 1.000 → .996 | 4 → **0** | .623 → **.659** |
| Branching | .665 → **.725** | .664 → **.772** | .000 → **.496** | .996 → **1.000** | 19 → **0** | .606 → **.671** |

- **Gene response** is accuracy on exactly the voxels a gene change should alter. The goal
  is .70 in every case, not on average.
- **Live edit** is the same accuracy 1,024 steps after a gene change on an already grown
  tree, grown by the gene network and remodelled by the edit network (below).
- Branching was redrawn in this round (target version 10), so its row compares two
  different trees.

**What still fails.** No model passes every gate in every case yet.
- **Half-size edits.** Full-size edits (±1) now pass in every case for weeping, conifer
  and broad canopy, and in 88% for branching. Half-size edits (±0.5) pass only 28–56% of
  the time.
- **Some shapes.** 8–19% of the non-base cases score under .70 IoU, depending on the family.
- **Weeping remodels worse than before.** Fresh growth improved a lot, but its edit network
  lost ground.

Conifer is closest to passing: it fails only shape (12 cases) and gene response.

**What it costs.** The four pairs of networks are 1.4 MB, up from 470 KB. With WebGPU a step
takes 0.71 ms at 16³ (0.38 for branching), up from 0.22. That is still far faster than the
app needs. The JavaScript fallback for browsers without WebGPU takes 49 ms per step, up from 14.

The full results, including gate-by-gate counts, are in
[reports/architecture.md](reports/architecture.md#website-models-version-2-16-channels-two-128-unit-layers).

## How it works

**The update rule.** Each step, every cell perceives its neighbourhood through fixed 3×3×3
filters and feeds that, together with the genome, to a small per-cell network. The network
proposes a change to the cell's state, which is applied to a random half of the cells (a
stochastic update, so cells cannot rely on synchronised clocks). Only cells next to living
tissue can change, and cells cut off from all life die. The genome enters twice: as an
input, and as a per-unit scale on the first layer, so genes can switch whole features on or
off. Cells also read their surroundings in a frame turned by the style seed, so one rule
grows every orientation.

**Network size.** The website networks have 16 hidden channels and two 128-unit hidden
layers (one for branching). That is 36,757 weights per network, against 11,213 before.
Capacity turned out to matter more than training length. A 16-channel, 128-wide network
matched the old 48,000-update model in 9,000 updates. At 28,000 updates, two layers gave
higher gene response than one in every family that trained.

**Training stages.** Every family goes through three stages:
1. **Specialist.** 5,000 updates on the base tree from scratch.
2. **Gene stage.** 28,000 updates on varied genomes, with the learning rate held for three
   quarters and then decayed. Without the decay, long runs spiked late, and one diverged.
3. **Edit stage.** 4,000 updates on gene changes applied to grown trees.

**Two networks per tree.** A network trained to grow well barely remodels: its gene network
alone scores .07–.09 on live edits, the same as leaving the tree untouched. A network
fine-tuned to remodel grows worse from a seed. So each tree uses two networks. It grows with
the gene network and switches to the edit network when its genes change. Both run the same
rule on the same state.

**What the ablations showed:**
- **Paired one-gene examples teach the genes.** Training batches hold pairs of trees that
  differ in one gene, with extra loss on the voxels where their targets differ. This raised
  gene response by +0.14. The weighting alone accounts for all of it; comparing the pair
  adds nothing. It matters most for genes that change few voxels.
- **Base rehearsal protects the original tree.** Replaying it in one batch in four keeps its
  IoU at .97. Without that it falls to .62.
- **Seeds die, and averages hide it.** A seed that loses its last living cell in its first
  steps can never regrow. The benchmark counts dead growths separately. The trainer rejects
  checkpoints that lose more fresh seeds, and stops a run outright once every tree in its
  batch has been dead for 200 updates.
- **Trees must be trained to stay finished.** Training never shows a tree much older than
  about 1,000 steps. The two-layer branching network kept a hidden counter running in the
  finished tree, until it set off new growth after about 1,300 steps. The one-layer network
  stays put, so branching ships with it.

Ablation tables are in [reports/ablations.md](reports/ablations.md). Architecture, capacity,
screening and speed studies are in [reports/architecture.md](reports/architecture.md).

## Benchmark

```sh
.venv/bin/python -m morphovoxel.benchmark runs/<run>/checkpoints/latest.pt --output runs/<run>/benchmark.json
```

A model passes when every case passes every gate, not on average:
- base-tree IoU ≥ .90 (style 42) and every other case ≥ .70;
- material accuracy ≥ .90;
- largest connected component ≥ 85% of the tree;
- late drift (steps 896 to 1,024) ≤ .05;
- gene response ≥ .70;
- finite state.

If the fresh growths pass, it also runs long live-edit sessions. `--confirmation` scores
held-out seeds; keep them for a final claim, never for choosing between models.

The benchmark is at **protocol 2**. Protocol 1 also required every state value to stay
within ±4 and occupancy within 0–1. Every model failed both, on values the app never shows.
Over 20,000 steps of growth, cuts and edits, states spike only while a tree grows from its
seed, then settle and stay bounded. Both values are still reported
([details](reports/architecture.md#benchmark-protocol-2-no-peak-state-or-occupancy-gate)).

## Web app

The app in [`web/`](web/) grows the published trees with no server. Pick a tree (branching
is the default) and move the gene sliders. Each change either regrows the tree from a seed
or reshapes the grown tree in place. You can also cut the tree and watch it react, or turn
it with the Facing slider. Every step runs on the visitor's GPU through WebGPU, with a
JavaScript fallback.

```sh
cd web
npm install
npm run dev      # local server with hot reload
npm run build    # static site in web/dist
```

The published weights are `web/public/models.json`. `scripts/export_web.py` rebuilds it from
the runs named at the top of that script. Use `--model FAMILY=RUN` or `--edit FAMILY=RUN` to
swap one in. The export refuses checkpoints that have changed since their benchmark, or that
were benchmarked on an older version of their tree.

## Quick start

Requires Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
.venv/bin/python -m morphovoxel.ui --open   # dashboard at http://127.0.0.1:8765
```

On Windows, use `.venv\Scripts\python`. `device: auto` picks CUDA, then Apple Metal, then
CPU. For CUDA, install a CUDA build of PyTorch from the
[official selector](https://pytorch.org/get-started/locally/).

**The dashboard** trains models stage by stage, with live previews and pause, resume and
stop for each job. It opens any run in a 3D viewer, where you can play growth, compare it
with its target, cut the tree, and edit genes and environment in the Genome and Environment
Labs. It also runs long stability evaluations and keeps an archive of saved genomes.

## Training

```sh
.venv/bin/python -m morphovoxel.train --config configs/tree_specialist.yaml            # one stage
.venv/bin/python scripts/run_full_experiment.py --config configs/full_experiment.yaml   # the preset chain
```

| Preset | Trains | Starts from |
| --- | --- | --- |
| `tree_specialist.yaml` | one tree type from scratch (`tree_genome.family`) | nothing |
| `tree_family.yaml` | the four families, then gene variation | a specialist |
| `tree_regeneration.yaml` | regrowth after damage | a family model |
| `tree_environment.yaml` | randomised light, water, obstacles and wind | a regeneration model |

The website models skip the last two stages. They train a single family's gene model from
its specialist, with the recipe in `scripts/run_architecture.py` plus the settings above.
`configs/smoke_tree_*.yaml` are tiny CPU checks of the pipeline.

**Curricula** (`family_curriculum`):

| Value | Teaches |
| --- | --- |
| `full` | basic families for the first quarter, then gene variation |
| `basics` | the four families with neutral genes |
| `variation` | gene and style variation, widening from ±0.15 to ±1 |
| `transition` | switching a grown tree to another family in place |
| `gene_transition` | editing one gene on a grown tree in place, and back |

**Handoffs.** `initialize_from_checkpoint` copies weights and starts a fresh optimizer, pool
and curriculum; use it to move between stages. `resume` continues the same run with its
saved optimizer, pool and random state. To recover an interrupted run, set `resume` to its
`checkpoints/latest.pt` and `iterations` to the updates still owed. Give every new
experiment its own `run_name`. Mismatched model shapes are rejected, never reinterpreted.

**Checkpoint selection.** `best.pt` is promoted only when the original tree keeps its IoU
and material accuracy within 0.05 of where it started, and no more fresh seeds die than
before. Gene-transition candidates must also survive long live-edit sessions. `best.pt` may
not exist if nothing qualifies.

**Settings worth knowing:**

| Setting | Effect |
| --- | --- |
| `hidden_channels`, `hidden_layers: [128, 128]` | state memory and network size (`hidden_layers` overrides `model_width`) |
| `gene_modulation: true`, `steer_style: true` | genes scale first-layer units; cells read the style-turned frame |
| `scheduler: {kind: cosine, total: 28000, start: 21000, min_factor: 0.1}` | hold the rate, then decay it to 10% over the last quarter |
| `counterfactual_weight`, `gene_focus_weights: {asymmetry: 2}` | paired-gene loss weight; extra pairs for chosen genes |
| `dead_batch_patience` | stop once the whole batch has been dead this many updates (200; 0 disables) |
| `state_clamp: true` | clamp occupancy to 0–1 and other channels to ±`state_limit` every step (the web app cannot run clamped models yet) |
| `active_blocks: 4` | skip empty 4³ blocks during training; faster at 32³, slower at 16³ |
| `damage_probability`, `damage_types` | practise regrowth after cuts (off in the website models) |

**On Apple GPUs**, training compiles the perception and loss kernels with `torch.compile`,
which runs about 2.3× faster (turn it off with `MORPHOVOXEL_MPS_COMPILE=0`).
`MORPHOVOXEL_METAL_FUSED=1` adds hand-written Metal kernels for the network. They are
opt-in: 1.39× faster per update at the old size and 1.11× at the current one, and any error
falls back to the standard path. Metal runs are seeded but not bit-for-bit deterministic.

## Outputs and compatibility

Each `runs/<name>/` holds the exact config, checkpoints (`latest.pt`, `best.pt`), loss logs,
validation results, rollouts and renders. `runs/` is not tracked by git; results worth
keeping go in `reports/`. `scripts/render_growth.py runs/<run> out.png` renders a growth
strip like the one above. `python -m morphovoxel.cleanup` previews disposable artifacts, and
`--apply` deletes them.

Tree targets are version 10: the branching tree was redrawn as a rounded broadleaf, and the
other families are byte-identical to version 9. Genomes are schema version 2. Older
checkpoints still load, and their pools and validation are rebuilt on resume. Tools refuse
or re-score benchmarks measured on an older version of a family's tree. The full version
history is in [docs/architecture.md](docs/architecture.md).

## Further reading

- [reports/architecture.md](reports/architecture.md): the website models, two networks per
  tree, capacity and screening studies, the benchmark change, speed and accuracy ceilings,
  and 32³ experiments.
- [reports/ablations.md](reports/ablations.md): the ablations that chose the training recipe.
- [docs/architecture.md](docs/architecture.md): the model boundary, curricula, validation,
  archive and compatibility.
- Background: [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/),
  [Goal-Guided Neural Cellular Automata](https://arxiv.org/abs/2205.06806),
  [Neural Cellular Automata Manifold](https://openaccess.thecvf.com/content/CVPR2021/html/Hernandez_Neural_Cellular_Automata_Manifold_CVPR_2021_paper.html),
  [Growing 3D Artefacts and Functional Machines with Neural Cellular Automata](https://arxiv.org/abs/2103.08737).

# MorphoVoxel architecture

MorphoVoxel is organized around an organism-design loop rather than a sequence of claims about an experiment:

```mermaid
flowchart LR
    S[Specialist tree] -->|behavior-preserving expansion| F[Continuous tree family]
    F --> R[Regeneration training]
    R --> E[Environment training]
    E --> L[Tree Genome Lab]
    L --> V[Long-horizon validator]
    V -->|accepted only| A[Variant Archive]
    A --> L
```

## The update boundary

Three values must remain separate:

| Value | Lifetime | Representation | Meaning |
| --- | --- | --- | --- |
| Genome | Fixed for one planted organism | Discrete family + 9 bounded genes + fixed style seed | Inherited identity |
| Environment | Changes with place and time | 12 local voxel fields | Conditions sensed before an update |
| Cell state | Changes every NCA step | Occupancy, material logits, optional energy, hidden channels | Body and developmental memory |

The model boundary is:

```text
next_state = NCA(perception(cell_state), organism_genome, local_environment)
```

Local perception uses fixed spatial filters. The family model applies continuous genes through family-specific FiLM modulation and uses a small output head per discrete family; spatial environment values remain fields rather than being hidden inside the genome. The update network proposes a residual delta, stochastic fire-rate masking makes updates asynchronous, and the before/after living-mask intersection clears every channel of cells that are no longer locally alive.

The tree-training state contains occupancy, material, and hidden channels; energy is an environment context channel.

## Specialist and continuous-family models

| Specialist | Continuous family |
| --- | --- |
| No genome input | 15-value model genome: 4-family one-hot, 9 semantic genes, 2 deterministic style features |
| One target and one default tree genome | Many deterministic genome-conditioned targets |
| Easier to stabilize and diagnose | Compact shared rule for variation and interpolation |
| Independent capacity and training schedule | Shared capacity can create interference between organisms |
| Best first step for a new organism | Best after a reliable specialist exists |

`tree_family.yaml` initializes from `runs/tree_specialist/checkpoints/best.pt`. The conversion copies the specialist perception rule into the shared backbone, copies its output rule into all four family heads, and zero-initializes FiLM so every family initially behaves like the specialist. Checkpoint metadata records model kind and input schemas; mismatched tensor shapes are an error.

## The tree genome

A one-hot class label only selects a class; its midpoint has no trained target or meaning. The tree genome therefore retains a discrete family for discontinuous topology (`branching`, `conifer`, `broad_canopy`, or `weeping`) and provides nine continuous genes in `[-1, 1]`:

- height
- trunk thickness
- branch density
- branch inclination
- branch length
- canopy spread
- asymmetry
- light tropism
- root/canopy allocation

The style seed is selected once and deterministically encoded as two model features. It is not the per-step fire-mask seed. Identical genome JSON and target conditions reproduce the same procedural target; simulation fire masks can still produce different rollouts.

Taper was removed because its effect was nearly invisible at the shipped voxel resolution. Light tropism remains in the schema but is fixed at zero during family and regeneration training; it is varied only during directional-light environment training.

Interpolation is defined only between genomes in the same discrete family. Mutation is bounded and can lock selected genes. These operations become meaningful only because training generates the matching procedural target for each sampled genome.

## Target generation and curriculum

The procedural target generator maps `(tree genome, environment specification, world size)` to occupancy and material targets. It is intentionally semantic and deterministic; no VAE is required for this first implementation.

Family training keeps these items paired in every state-pool slot:

- cellular state and age
- semantic genome and exact model vector
- fixed style seed
- target occupancy and materials
- environment specification and local context
- counterfactual family/gene condition and pair identity

Every family batch contains adjacent low/high pairs with the same seed, style, environment, and per-step fire mask while exactly one gene changes. The pool is stratified by family and gene and cycles through conditions, so an easy condition cannot continually evict a hard one. The gene range widens while the environment remains fixed. Continued states are compared directly with their own target after randomized persistence horizons. Dead pairs are reseeded together; mature pairs receive the same damage geometry only when a living remnant survives.

`tree_regeneration.yaml` resumes the full-range family checkpoint and applies damage throughout its curriculum. `tree_environment.yaml` resumes that exact architecture, resets the pool to include light-tropism strata, and introduces randomized environments from the beginning. `resume` is appropriate only when all model dimensions match; specialist-to-family expansion uses `initialize_from_checkpoint` (or the older `initialize_from_specialist`) instead.

## Stability and checkpoint selection

Training loss covers:

- target occupancy and materials
- growth outside the target
- raw occupancy outside `[0, 1]`
- excessive occupancy, material, and hidden-channel magnitude
- soft Dice/IoU and distance-weighted outside growth
- height, width, volume, centroid, and branch-material distribution
- signed low/high counterfactual target change for each gene
- foreground-normalized trunk, branch, and leaf overlap
- counterfactual normalization over only the voxels changed by the paired targets

Family training can accumulate several paired physical batches before each optimizer update. The YAML switch is `gradient_accumulation`; `gradient_accumulation_steps` controls the count. Logged `iterations` remain optimizer updates, so accumulation trades additional batch compute for a more diverse gradient without increasing the retained autograd graph or physical CUDA batch size.
- direct long-horizon continuation error

Finite training loss is necessary but not sufficient. The deterministic validation panel crosses default, boundary/corner, random, interpolated, mutated, and archived genomes with fixed fire-mask seeds and representative environments. Each trial checks state finiteness and magnitude, occupancy-range violations, connectedness, size/shape descriptors, target agreement, drift, and damage recovery.

The full presets use 256-step checkpoint validation plus recovery. `best.pt` advances when the configured worst-case or low-percentile panel score matches or improves, preventing a run whose strict score remains zero from freezing at its first validation window. Its validation must still say `accepted: true` before it is treated as stable. `latest.pt` remains the final optimizer state. Validation uses no gradients, so long horizons add runtime but not backpropagation memory.

## Variant Archive admission

A generated candidate is provisional until validation finishes. The Tree Genome Lab can randomize, mutate, interpolate, lock genes, reproduce JSON, and validate a candidate. Archive admission requires a complete accepted report; the default archive threshold is at least 512 steps and 128 recovery steps.

An archive record stores the semantic genome, environment, style seed, model/checkpoint identity, creation method and parents, validation metrics, morphology descriptors, target/final voxel data, and previews. The manifest is written only after the record is complete. Reloading uses the stored semantic genome rather than trying to infer it from an image.

“Novel” means different from archive entries under configured morphology descriptors. It does not mean biologically novel or guaranteed outside the training set. A bounded mutation at the edge of the trained domain is still out-of-distribution in the statistical sense and may fail. Clamping prevents invalid gene values; validation, not clamping, determines admission.

## Environment conditioning

The 12 local context channels are light, water, energy, substrate, obstacles, neighboring-organism occupancy, three gravity components, and three wind components. They reach the NCA before it proposes growth. A checkpoint without environment inputs follows the explicit zero/default-context compatibility path.

Supplying light or neighbors to an untrained model does not make its response adaptive. Learned tropism or crowding responses require training targets and transitions containing those signals.

## Presets and dependencies

| Preset | Purpose | Prerequisite |
| --- | --- | --- |
| `tree_specialist.yaml` | Default branching-tree specialist | None |
| `tree_family.yaml` | Continuous shared family | Specialist `best.pt` |
| `tree_regeneration.yaml` | Damage-trained family | Family `best.pt` |
| `tree_environment.yaml` | Local-context family | Regeneration `best.pt` |
| `smoke_tree_*.yaml` | Independent CPU plumbing checks | None; output is untrained |

Run all full stages (on Windows, use `.venv\Scripts\python` and backslashes):

```sh
.venv/bin/python scripts/run_full_experiment.py --config configs/full_experiment.yaml
```

For a first useful run, train only the prerequisite specialist:

```sh
.venv/bin/python -m morphovoxel.train --config configs/tree_specialist.yaml
```

Run only the independent smoke checks:

```sh
.venv/bin/python -m morphovoxel.train --config configs/smoke_tree_specialist.yaml
.venv/bin/python -m morphovoxel.train --config configs/smoke_tree_family.yaml
.venv/bin/python -m morphovoxel.train --config configs/smoke_tree_regeneration.yaml
.venv/bin/python -m morphovoxel.train --config configs/smoke_tree_environment.yaml
```

## RTX 4050 Laptop GPU envelope

The full tree presets deliberately begin with FP32, `world_size: 16`, `batch_size: 4` (8 for the family stage), eight hidden channels, and width 64. These are conservative starting settings for a 6 GB RTX 4050 Laptop GPU, not a guarantee for every driver or concurrently loaded application.

The repository's focused CUDA probe used PyTorch 2.13.0+cu126 on an RTX 4050 with 5.997 GiB usable. The redesigned width-64 family model at batch 8 completed 48 growth + 32 persistence steps, structural/counterfactual losses, backward, clipping, and Adam in 1.059 seconds, peaking at 3088.5 MiB allocated / 3276.0 MiB reserved. Although a clean-process batch-4 probe completed 64 + 96 steps, allocator fragmentation made that horizon unreliable in the full regeneration process. The regeneration and environment presets therefore cap the retained differentiable horizon at 96 steps; long 512-step validation remains no-gradient. Those numbers establish a practical preset envelope, not end-to-end training duration, convergence, or morphology quality.

- Keep 256–512-step validation in inference/no-gradient mode.
- At `world_size: 24`, begin with batch size 1 or 2.
- On an out-of-memory error, reduce batch size before model width or state capacity.
- Shorten rollout and persistence ranges if activation memory remains too high.
- Close other GPU-heavy applications and verify that PyTorch sees CUDA.
- Enable mixed precision only after FP32 rollouts remain finite and bounded.

The complete default chain performs 25,000 optimizer iterations before counting the cross-product of genomes, fire seeds, environments, and recovery trials. On an RTX 4050 laptop, treat it as a multi-hour job that may run overnight; cooling, power mode, driver state, and validation-panel size can matter more than nominal GPU model. The `16³` family stage uses batch 8; the longer regeneration/environment horizons use batch 4 to stay within 6 GB. Concurrent GPU applications can still cause an allocation failure. Smoke runs verify installation in seconds or minutes but cannot establish morphology quality.

## Compatibility and current limits

- Tree specialist, single-tree gene, and tree-family checkpoints remain viewable when their recorded dimensions match.
- Old models without context receive no context or an explicit zero/default context path.
- Checkpoint format, model kind, genome/environment schema versions, target generator version, training ranges, validation panel, and best persistence score are stored where applicable.
- Procedural-tree target version 10 redraws the branching tree as a broadleaf with a rounded crown: steep forked limbs and lower side branches carrying leaf clusters over a bare lower trunk. The other families are byte-identical to version 9 (tested). `scripts/export_web.py` and `scripts/run_ablations.py` refuse or re-score branching benchmarks from before version 10, conifer benchmarks from before version 9, and the other families' from before version 5.
- Version 9 spaces the conifer's tiers so the trunk shows between them, keeps the trunk inside the crown, and scales the tiers' minimum thickness with grids above 16³; the other families are byte-identical to version 7 (tested). Version 8 was a development step of the same conifer whose 16³ shape changed under one version number, so its scores are not comparable.
- Version 7 scales radii, and the base's height above the floor, with grids above 16³ (size / 16), so a 32³ tree keeps the 16³ proportions instead of branches half as thick; targets up to 16³ are byte-identical (tested). Version 6 reshaped the conifer into a closed cone of whorls; the other families were unchanged.
- Checkpoints trained on target versions 3–9 still load; resuming them rebuilds their pools and remeasures validation. Validation is version 3: its score is graded instead of being pinned to 0 by any state above the limit, and its regrowth check removes a share of the tree rather than of the grid.
- Procedural-tree target version 5 keeps thin trunks, branches, drooping stems and roots face-connected, so fractional coordinates can no longer cut a stem and let connectivity cleanup delete its foliage. Versions 3 and 4 remain weight-compatible; resuming them rebuilds targets and remeasures retention.
- Procedural-tree target version 4 fixes wind targets to depend on the wind vector visible to the model. Version 3 weights remain loadable with tree-genome schema version 2; training resumes with a rebuilt pool, preserving model/optimizer state, and validation must be rerun. Earlier target/genome layouts remain incompatible.
- Procedural tree targets are stylized voxel organisms, not botanical simulations.
- Interpolation does not cross discrete topology families.
- A family model may trade specialist quality for shared capacity.
- Connected-component measurements are CPU-side and can add validation time.

## Design references

These works guide design choices; MorphoVoxel does not claim to reproduce their results:

- [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) — living masks, state-pool training, and damage/recovery as useful design precedents.
- [Goal-Guided Neural Cellular Automata](https://arxiv.org/abs/2205.06806) — a reference for conditioning one local update rule on an explicit goal.
- [Neural Cellular Automata Manifold](https://openaccess.thecvf.com/content/CVPR2021/html/Hernandez_Neural_Cellular_Automata_Manifold_CVPR_2021_paper.html) — a reference for exploring continuously conditioned NCA behavior.
- [Growing 3D Artefacts and Functional Machines with Neural Cellular Automata](https://arxiv.org/abs/2103.08737) — a reference for extending learned cellular growth into 3D voxel domains.

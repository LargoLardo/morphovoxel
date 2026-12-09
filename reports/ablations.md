# Weeping 16³ ablations

Snapshot of `runs/ABLATIONS/summary.md`, written by
[`scripts/run_ablations.py`](../scripts/run_ablations.py) (its docstring lists every arm).
`runs/` is not tracked, so this copy keeps the numbers in the repository. The headline
findings are in the [README](../README.md#results).

- Every arm is trained with three seeds (the `magnitude_*` arms with one) and scored on the
  fixed benchmark in [`morphovoxel/benchmark.py`](../morphovoxel/benchmark.py): 140 growths of 1,024 steps per checkpoint.
- Table cells are mean ± standard deviation across training seeds.
- `dead_cases` counts benchmark growths that ended with no voxels although the target has
  some. A dead seed never regrows, so it scores zero on every metric. Comparisons
  marked "both alive" leave those cases out of both runs.

| Arm | n | dead_cases | gene_response | mean_iou | worst_iou | base_iou_style42 | max_state | mean_drift | retention_iou_start | retention_iou_end | edit_accuracy | destination_iou | source_iou |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pair_on | 3 | 0.000 ± 0.000 | 0.365 ± 0.014 | 0.525 ± 0.012 | 0.146 ± 0.057 | 0.974 ± 0.008 | 8.024 ± 0.513 | 0.005 ± 0.003 | 1.000 ± 0.000 | 0.972 ± 0.010 | 0.446 ± 0.016 | 0.465 ± 0.020 | 0.536 ± 0.014 |
| pair_off | 3 | 0.000 ± 0.000 | 0.223 ± 0.039 | 0.544 ± 0.021 | 0.157 ± 0.136 | 0.960 ± 0.021 | 8.509 ± 0.475 | 0.008 ± 0.005 | 1.000 ± 0.000 | 0.970 ± 0.020 |  |  |  |
| rehearsal_off | 3 | 0.000 ± 0.000 | 0.435 ± 0.019 | 0.461 ± 0.036 | 0.262 ± 0.017 | 0.616 ± 0.046 | 8.151 ± 0.496 | 0.003 ± 0.002 | 1.000 ± 0.000 | 0.609 ± 0.038 |  |  |  |
| live | 3 | 1.000 ± 1.000 | 0.400 ± 0.019 | 0.491 ± 0.018 | 0.039 ± 0.068 | 0.978 ± 0.011 | 10.207 ± 0.419 | 0.016 ± 0.007 | 0.656 ± 0.010 | 0.644 ± 0.020 | 0.567 ± 0.014 | 0.476 ± 0.024 | 0.511 ± 0.010 |
| magnitude_0.1 | 1 | 0.000 ± 0.000 | 0.360 ± 0.000 | 0.510 ± 0.000 | 0.129 ± 0.000 | 0.990 ± 0.000 | 7.265 ± 0.000 | 0.007 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |  |  |  |
| magnitude_1 | 1 | 0.000 ± 0.000 | 0.352 ± 0.000 | 0.524 ± 0.000 | 0.245 ± 0.000 | 0.984 ± 0.000 | 6.498 ± 0.000 | 0.003 ± 0.000 | 1.000 ± 0.000 | 0.987 ± 0.000 |  |  |  |
| voxel_weight | 3 | 0.000 ± 0.000 | 0.376 ± 0.016 | 0.536 ± 0.020 | 0.220 ± 0.060 | 0.957 ± 0.020 | 8.062 ± 0.089 | 0.006 ± 0.002 | 1.000 ± 0.000 | 0.956 ± 0.016 |  |  |  |
| branching_pair_on | 3 | 54.333 ± 15.885 | 0.259 ± 0.055 | 0.369 ± 0.074 | 0.000 ± 0.000 | 0.625 ± 0.275 | 8.525 ± 0.367 | 0.007 ± 0.004 | 1.000 ± 0.000 | 0.941 ± 0.018 |  |  |  |
| branching_pair_off | 3 | 55.333 ± 38.940 | 0.168 ± 0.088 | 0.387 ± 0.187 | 0.000 ± 0.000 | 0.656 ± 0.291 | 8.969 ± 1.391 | 0.007 ± 0.005 | 1.000 ± 0.000 | 0.985 ± 0.020 |  |  |  |
| conifer_pair_on | 3 | 43.667 ± 37.899 | 0.280 ± 0.099 | 0.431 ± 0.182 | 0.138 ± 0.239 | 0.643 ± 0.291 | 7.966 ± 0.542 | 0.002 ± 0.001 | 1.000 ± 0.000 | 0.325 ± 0.563 |  |  |  |
| conifer_pair_off | 3 | 0.000 ± 0.000 | 0.302 ± 0.012 | 0.657 ± 0.026 | 0.255 ± 0.188 | 0.966 ± 0.019 | 8.158 ± 0.030 | 0.003 ± 0.002 | 1.000 ± 0.000 | 0.965 ± 0.025 |  |  |  |
| broad_canopy_pair_on | 3 | 1.000 ± 1.000 | 0.404 ± 0.012 | 0.514 ± 0.004 | 0.006 ± 0.011 | 0.972 ± 0.006 | 10.217 ± 0.480 | 0.045 ± 0.011 | 1.000 ± 0.000 | 0.961 ± 0.010 |  |  |  |
| broad_canopy_pair_off | 3 | 0.000 ± 0.000 | 0.263 ± 0.016 | 0.557 ± 0.012 | 0.033 ± 0.024 | 0.978 ± 0.020 | 9.357 ± 0.205 | 0.030 ± 0.007 | 1.000 ± 0.000 | 0.979 ± 0.007 |  |  |  |

Paired benchmark-case differences (left − right), bootstrap 95% CI across cases and seeds:

- pair_on − pair_off, gene_response: +0.142 [+0.119, +0.167] over 192 cases, seeds 0, 1, 2
- pair_on − pair_off, iou: -0.019 [-0.025, -0.012] over 420 cases, seeds 0, 1, 2
- pair_on − rehearsal_off, iou: +0.068 [+0.059, +0.078] over 420 cases, seeds 0, 1, 2
- pair_on − rehearsal_off, base iou: +0.221 [+0.139, +0.300] over 12 cases, seeds 0, 1, 2
- pair_on − voxel_weight, gene_response: -0.011 [-0.022, -0.000] over 192 cases, seeds 0, 1, 2
- pair_on − voxel_weight, iou: -0.010 [-0.015, -0.005] over 420 cases, seeds 0, 1, 2
- voxel_weight − pair_off, gene_response: +0.153 [+0.130, +0.176] over 192 cases, seeds 0, 1, 2
- voxel_weight − pair_off, iou: -0.009 [-0.015, -0.002] over 420 cases, seeds 0, 1, 2
- branching_pair_on − branching_pair_off, gene_response: +0.091 [+0.066, +0.117] over 192 cases, seeds 0, 1, 2
- branching_pair_on − branching_pair_off, gene_response, both alive: +0.090 [+0.061, +0.118] over 76 cases, seeds 0, 1, 2
- branching_pair_on − branching_pair_off, iou: -0.018 [-0.045, +0.008] over 420 cases, seeds 0, 1, 2
- branching_pair_on − branching_pair_off, iou, both alive: -0.016 [-0.030, -0.002] over 215 cases, seeds 0, 1, 2
- conifer_pair_on − conifer_pair_off, gene_response: -0.022 [-0.056, +0.011] over 192 cases, seeds 0, 1, 2
- conifer_pair_on − conifer_pair_off, gene_response, both alive: +0.105 [+0.086, +0.122] over 128 cases, seeds 0, 1, 2
- conifer_pair_on − conifer_pair_off, iou: -0.228 [-0.258, -0.199] over 420 cases, seeds 0, 1, 2
- conifer_pair_on − conifer_pair_off, iou, both alive: -0.031 [-0.043, -0.019] over 289 cases, seeds 0, 1, 2
- broad_canopy_pair_on − broad_canopy_pair_off, gene_response: +0.141 [+0.117, +0.164] over 192 cases, seeds 0, 1, 2
- broad_canopy_pair_on − broad_canopy_pair_off, gene_response, both alive: +0.141 [+0.118, +0.164] over 190 cases, seeds 0, 1, 2
- broad_canopy_pair_on − broad_canopy_pair_off, iou: -0.043 [-0.055, -0.030] over 420 cases, seeds 0, 1, 2
- broad_canopy_pair_on − broad_canopy_pair_off, iou, both alive: -0.040 [-0.053, -0.028] over 417 cases, seeds 0, 1, 2
- live − pair_on, edit accuracy: +0.122 [+0.090, +0.157] over 96 edits, seeds 0, 1, 2

Per-gene gain (left − right, mean over shared seeds) against voxels the gene changes:

- pair_on − pair_off (weeping, seeds 0, 1, 2): Spearman -0.90; canopy_spread 55v +0.35, root_canopy_allocation 68v +0.25, branch_inclination 74v +0.27, branch_density 111v +0.04, trunk_thickness 124v +0.18, branch_length 174v +0.06, asymmetry 176v -0.00, height 226v -0.01
- voxel_weight − pair_off (weeping, seeds 0, 1, 2): Spearman -0.95; canopy_spread 55v +0.35, root_canopy_allocation 68v +0.24, branch_inclination 74v +0.27, branch_density 111v +0.12, trunk_thickness 124v +0.19, branch_length 174v +0.09, asymmetry 176v +0.00, height 226v -0.03
- pair_on − voxel_weight (weeping, seeds 0, 1, 2): Spearman -0.10; canopy_spread 55v +0.00, root_canopy_allocation 68v +0.01, branch_inclination 74v -0.00, branch_density 111v -0.08, trunk_thickness 124v -0.00, branch_length 174v -0.03, asymmetry 176v -0.00, height 226v +0.02
- branching_pair_on − branching_pair_off (branching, seeds 0, 1, 2): Spearman -0.79; canopy_spread 53v +0.23, root_canopy_allocation 66v +0.11, branch_density 73v +0.08, trunk_thickness 106v +0.16, branch_length 122v +0.09, branch_inclination 126v -0.01, asymmetry 132v +0.01, height 177v +0.04
- conifer_pair_on − conifer_pair_off (conifer, seeds 0, 1, 2): Spearman -0.71; canopy_spread 49v +0.10, root_canopy_allocation 63v +0.05, branch_density 64v +0.00, trunk_thickness 98v +0.01, branch_inclination 102v -0.12, branch_length 113v -0.05, asymmetry 120v +0.03, height 160v -0.20
- broad_canopy_pair_on − broad_canopy_pair_off (broad_canopy, seeds 0, 1, 2): Spearman -0.76; canopy_spread 59v +0.34, root_canopy_allocation 70v +0.30, branch_density 94v +0.10, trunk_thickness 120v +0.17, branch_length 142v +0.06, asymmetry 144v +0.02, branch_inclination 157v +0.10, height 209v +0.03

Per seed, in seed order:

- pair_on: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.371 / 0.350 / 0.375; mean_iou 0.510 / 0.533 / 0.531; base_iou_style42 0.981 / 0.965 / 0.977; max_state 8.615 / 7.727 / 7.728; edit_accuracy 0.437 / 0.464 / 0.437
- pair_off: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.185 / 0.262 / 0.221; mean_iou 0.541 / 0.525 / 0.566; base_iou_style42 0.975 / 0.936 / 0.971; max_state 8.354 / 9.042 / 8.130
- rehearsal_off: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.413 / 0.445 / 0.446; mean_iou 0.420 / 0.474 / 0.488; base_iou_style42 0.564 / 0.641 / 0.644; max_state 8.316 / 7.594 / 8.544
- live: dead_cases 0.000 / 2.000 / 1.000; gene_response 0.381 / 0.419 / 0.401; mean_iou 0.470 / 0.499 / 0.503; base_iou_style42 0.968 / 0.990 / 0.974; max_state 10.394 / 9.727 / 10.500; edit_accuracy 0.554 / 0.566 / 0.582
- magnitude_0.1: dead_cases 0.000; gene_response 0.360; mean_iou 0.510; base_iou_style42 0.990; max_state 7.265
- magnitude_1: dead_cases 0.000; gene_response 0.352; mean_iou 0.524; base_iou_style42 0.984; max_state 6.498
- voxel_weight: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.372 / 0.362 / 0.394; mean_iou 0.517 / 0.532 / 0.558; base_iou_style42 0.944 / 0.947 / 0.981; max_state 7.993 / 8.162 / 8.029
- branching_pair_on: dead_cases 36.000 / 64.000 / 63.000; gene_response 0.322 / 0.236 / 0.219; mean_iou 0.455 / 0.320 / 0.333; base_iou_style42 0.942 / 0.460 / 0.474; max_state 8.201 / 8.452 / 8.923
- branching_pair_off: dead_cases 11.000 / 71.000 / 84.000; gene_response 0.269 / 0.113 / 0.122; mean_iou 0.599 / 0.315 / 0.247; base_iou_style42 0.992 / 0.496 / 0.481; max_state 7.964 / 8.387 / 10.557
- conifer_pair_on: dead_cases 63.000 / 68.000 / 0.000; gene_response 0.230 / 0.216 / 0.393; mean_iou 0.338 / 0.314 / 0.640; base_iou_style42 0.483 / 0.468 / 0.979; max_state 8.572 / 7.798 / 7.528
- conifer_pair_off: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.291 / 0.314 / 0.300; mean_iou 0.629 / 0.679 / 0.663; base_iou_style42 0.944 / 0.975 / 0.979; max_state 8.144 / 8.193 / 8.138
- broad_canopy_pair_on: dead_cases 1.000 / 0.000 / 2.000; gene_response 0.403 / 0.416 / 0.392; mean_iou 0.517 / 0.515 / 0.509; base_iou_style42 0.969 / 0.979 / 0.969; max_state 10.761 / 9.855 / 10.034
- broad_canopy_pair_off: dead_cases 0.000 / 0.000 / 0.000; gene_response 0.268 / 0.276 / 0.244; mean_iou 0.566 / 0.561 / 0.543; base_iou_style42 0.989 / 0.989 / 0.955; max_state 9.122 / 9.501 / 9.447

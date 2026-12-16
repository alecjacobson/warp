<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Exact predicate timing refresh, December 4, 2026

**Status**: Implemented. This record supplements [Exact geometric predicates in Warp](exact-geometric-predicates.md).

**Issue**: [GH-2524](https://github.com/NVIDIA/warp/issues/2524)

## Motivation

The design document accumulated timings from several implementation stages, toolkits and input sets. This refresh measures one implementation with one method, so that the schedules, precisions, devices and alternatives can be compared with each other.

## Design

Every table reports one complete operation, including its fallback, and [Method and reproduction](#method-and-reproduction) gives the hardware, the caller options and how the outputs were checked.

This run uses the [weighted-circle implementation at `d3c9e59c2`](https://github.com/alecjacobson/warp/commit/d3c9e59c2a9204327cd5662449047937986f4f02). Times cover the completed operation, including its fallback. The [measurement CSV](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/design/exact-predicate-timings.csv) gives absolute times, paired ratios and bootstrap intervals for individual runs. Its ratios always divide the variant time by the named reference time. The [design](exact-geometric-predicates.md#which-other-scalar-signs-benefit-from-an-exponent-test) gives the error bounds and the public API.

## Weighted power-circle result

A mesh validator checks every interior edge of a planar regular triangulation, the dual of the power diagram. It gathers indexed sites and weights, tests the opposite vertex and writes a mask of illegal edges per triangle. Both implementations checked the same 4,660 triangles and 6,980 interior edges. They agreed with exact rational arithmetic on every edge, including after increasing the weights of one eighth of the input sites. The timings cover one validation pass on resident connectivity. Host construction of the initial triangulation is outside the timer.

| Weights | Device | Illegal edges | Previous (µs) | Public (µs) | Public / previous |
| --- | --- | --- | --- | --- | --- |
| regular | cuda:0 | 0 | 20.44 | 15.56 | 0.762 |
| regular | cpu | 0 | 105.37 | 51.06 | 0.497 |
| updated | cuda:0 | 1304 | 20.45 | 13.83 | 0.676 |
| updated | cpu | 1304 | 102.38 | 51.15 | 0.500 |

The following ratios isolate the new public scalar on packed inputs. Three fresh processes each ran 21 paired rounds per device. For the mesh batch, 8,147 of 8,192 calls certified in FP32. The rescaled batch multiplies coordinates by 2⁴⁸ and weights by 2⁹⁶. The large-weight batch multiplies independent weights by 2⁸⁰. Every rotated power-circle tie and every large-weight query reached the previous exact path. In the common-weight control all four weights equal 2⁸⁰ and cancel.

| Weighted FP32 workload | Public / previous, GPU | Public / previous, CPU |
| --- | --- | --- |
| ordinary | 0.737 | 0.486 |
| mesh neighbors | 0.739 | 0.497 |
| 1% residual | 0.963 | 0.796 |
| ties | 1.022 | 1.163 |
| rescaled | 1.027 | 1.183 |
| large weights | 1.025 | 1.184 |
| common weight | 0.744 | 0.488 |

The regression corpus includes four points (1, 2), (−2, 1), (−1, −2) and (2, −1), all divided by 16, with each weight equal to 2²⁰ times its x coordinate. Adding this affine weight preserves the exact tie. The approximate FP32 determinant was positive on both devices, while the public exact sign returned zero under every flag combination.

## Warp scalar, embedded cooperative and two-pass batches

Times are µs per batch. Each four-number cell lists **scalar / embedded cooperative / split with scalar retries / split with cooperative retries**. Both split calls reset the queue, filter all inputs, resolve the queued subset and scatter signs. CUDA used 32 lanes per block for the cooperative work, and a captured graph for each complete schedule. CPU used one pinned core and a block width of one. Residual batches injected 82 hard calls for FP32 or ten for FP64. The CSV also includes all four schedules on easy inputs, 256-item all-residual batches, and CUDA rotated, box and clustered workloads.

| Predicate | Sites | Calls | Easy scalar GPU | Easy scalar CPU | 1% residual GPU | 1% residual CPU |
| --- | --- | --- | --- | --- | --- | --- |
| `orient2d` | FP32 | 8,192 | 8.7 | 18.8 | 10.1 / 11.1 / 12.8 / 13.3 | 27.7 / 92.9 / 58.0 / 58.8 |
| `orient3d` | FP32 | 8,192 | 10.4 | 35.6 | 19.0 / 17.7 / 23.1 / 17.9 | 72.9 / 180.0 / 146.4 / 144.6 |
| `incircle` | FP32 | 8,192 | 10.3 | 29.1 | 32.0 / 26.9 / 34.2 / 22.0 | 119.8 / 203.1 / 170.9 / 161.4 |
| `incircle_weighted` | FP32 | 8,192 | 10.8 | 45.7 | 39.6 / 27.7 / 44.0 / 24.4 | 171.0 / 271.1 / 228.2 / 219.9 |
| `insphere` | FP32 | 8,192 | 14.3 | 178.6 | 312.3 / 138.7 / 366.8 / 67.7 | 996.4 / 1,056.2 / 1,009.4 / 988.8 |
| `insphere_weighted` | FP32 | 8,192 | 15.4 | 194.6 | 413.7 / 125.4 / 479.4 / 80.1 | 1,249.9 / 1,287.2 / 1,247.3 / 1,208.3 |
| `orient2d` | FP64 | 1,024 | 8.8 | 8.2 | 13.8 / 15.5 / 13.3 / 14.6 | 11.6 / 19.1 / 24.1 / 25.2 |
| `orient3d` | FP64 | 1,024 | 9.7 | 10.4 | 23.9 / 23.3 / 25.7 / 20.9 | 22.8 / 35.2 / 40.4 / 41.5 |
| `incircle` | FP64 | 1,024 | 11.5 | 14.1 | 42.9 / 30.6 / 41.1 / 24.4 | 48.8 / 54.8 / 59.0 / 57.0 |
| `incircle_weighted` | FP64 | 1,024 | 12.4 | 19.3 | 48.6 / 33.9 / 51.0 / 26.7 | 65.1 / 71.8 / 75.9 / 73.7 |
| `insphere` | FP64 | 1,024 | 14.2 | 30.5 | 358.1 / 93.0 / 254.5 / 99.5 | 373.9 / 372.7 / 391.3 / 370.5 |
| `insphere_weighted` | FP64 | 1,024 | 15.6 | 32.7 | 982.5 / 102.0 / 703.8 / 108.6 | 472.2 / 466.6 / 492.1 / 451.6 |

## Exponent tests by family

Each cell gives the median paired **candidate / previous scalar time** on **GPU / CPU**. The native column uses the input precision. Widened uses FP64 arithmetic on FP32 sites. Native orientations and FP32 circle tests call the shipped public overload. Other lifted entries time the candidate followed by the complete previous scalar on rejection. Each mesh batch holds 8,192 simplices or neighbor queries. All-tie batches hold 1,024 items.

| Predicate | Sites | Mesh, native GPU / CPU | Mesh, widened GPU / CPU | Ties, native GPU / CPU |
| --- | --- | --- | --- | --- |
| `orient2d` | FP32 | 0.64 / 0.49 | 0.87 / 0.71 | 1.01 / 1.01 |
| `orient2d` | FP64 | 0.85 / 0.65 | — | 0.92 / 1.01 |
| `orient3d` | FP32 | 0.73 / 0.35 | 0.80 / 0.46 | 1.00 / 1.00 |
| `orient3d` | FP64 | 0.82 / 0.45 | — | 1.00 / 0.96 |
| `incircle` | FP32 | 0.77 / 0.40 | 0.82 / 0.61 | 1.02 / 1.06 |
| `incircle` | FP64 | 0.73 / 0.48 | — | 1.09 / 1.08 |
| `incircle_weighted` | FP32 | 0.74 / 0.50 | 0.82 / 0.66 | 1.02 / 1.16 |
| `incircle_weighted` | FP64 | 0.71 / 0.45 | — | 1.10 / 1.06 |
| `insphere` | FP32 | 1.03 / 0.51 | 0.83 / 0.51 | 1.01 / 1.08 |
| `insphere` | FP64 | 0.73 / 0.45 | — | 1.14 / 1.12 |
| `insphere_weighted` | FP32 | 1.02 / 0.57 | 0.82 / 0.59 | 1.01 / 1.11 |
| `insphere_weighted` | FP64 | 0.71 / 0.42 | — | 1.15 / 1.09 |

## Nick Leaf GPU comparison

Warp used NVRTC 13.2 and Nick’s native split driver used NVCC 13.2.78, both targeting SM 120. Both start with resident sites in the same layout and produce `int32` signs. Nick’s time includes packing its columns. Each row used 31 randomized, paired rounds, synchronized after each call. In this comparison the timers include the host launches. Compare alternatives within the row. The CSV also contains the 4-, 32- and 64-lane cooperative retry timings and the native fused and prepacked FP32 variants.

| Predicate | Sites | Input | Calls | Nick split (µs) | Warp split, scalar (µs) | Warp split, 32-lane (µs) | Fastest Warp schedule | Time (µs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `orient2d` | FP32 | 1% residual | 8192 | 28.4 | 29.5 | 31.5 | scalar | 18.1 |
| `orient3d` | FP32 | 1% residual | 8192 | 39.2 | 37.6 | 32.5 | cooperative 32 | 25.0 |
| `incircle` | FP32 | 1% residual | 8192 | 45.2 | 45.5 | 34.6 | cooperative 64 | 29.8 |
| `insphere` | FP32 | 1% residual | 8192 | 81.0 | 375.6 | 77.6 | split cooperative 64 | 68.5 |
| `orient2d` | FP64 | 1% rotated | 2048 | 27.6 | 30.6 | 33.2 | scalar | 21.9 |
| `orient3d` | FP64 | 1% rotated | 2048 | 53.1 | 40.4 | 40.3 | scalar | 34.4 |
| `incircle` | FP64 | 1% rotated | 2048 | 27.8 | 28.4 | 29.6 | cooperative 32 | 20.2 |
| `insphere` | FP64 | 1% rotated | 2048 | 42.2 | 31.1 | 31.1 | cooperative 32 | 24.1 |

Nick’s split driver returned a nonfinite determinant for all 20 minimum-subnormal residuals in each 2,048-item FP64 batch, for all four unweighted predicates. For example, the stored sites (1, 1), (2, 2) and (2⁻¹⁰⁷⁴, 0) have orient2d determinant −2⁻¹⁰⁷⁴. The adapter marks a nonfinite native result as unresolved. The Warp schedules agreed with the independent rational oracle. The CSV includes only timings from qualifying implementations.

Native compiler sensitivity was measured on the same 8,192 FP32 insphere residual mixture. Rebuilding only Nick’s driver with NVCC 13.4.92 gave 64.2 µs. Warp’s 64-lane split retry took 68.1 µs in that paired run, using NVRTC 13.2.

## Native CPU and Warpower comparisons

Median µs for 8,192 FP32 inputs with 82 scattered residuals, or 1,024 FP64 inputs with ten. CPU alternatives share the same pinned core and include any required conversion of the stored sites. The GPU Warpower comparisons include the historical expansion where applicable. CGAL’s weighted comparison uses nonsingular defining simplices.

| Predicate | Sites | Warp CPU | Original C | Revisited | Filter D | Filter C | Integer routing | Nick host | CGAL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `orient2d` | FP32 | 30.0 | 169.0 | 36.4 | 456.2 | 377.1 | 36.6 | 3,133.8 | — |
| `orient3d` | FP32 | 80.9 | 420.7 | 66.6 | 513.0 | 858.4 | 65.7 | 10,772.8 | — |
| `incircle` | FP32 | 129.7 | 339.3 | 86.5 | 427.3 | 657.2 | 82.9 | 12,521.3 | — |
| `incircle_weighted` | FP32 | 172.9 | — | — | — | — | — | — | 362.9 |
| `insphere` | FP32 | 1,059.8 | 647.7 | 224.9 | 685.8 | 1,270.1 | 221.6 | 11,834.0 | — |
| `insphere_weighted` | FP32 | 1,326.0 | — | — | — | — | — | — | 232.9 |
| `orient2d` | FP64 | 12.2 | 10.4 | 18.4 | 50.9 | 40.2 | 14.5 | — | — |
| `orient3d` | FP64 | 23.6 | 19.3 | 55.8 | 111.5 | 97.0 | 51.0 | — | — |
| `incircle` | FP64 | 48.6 | 25.7 | 83.2 | 118.4 | 112.1 | 86.9 | — | — |
| `incircle_weighted` | FP64 | 66.0 | — | — | — | — | — | — | 827.5 |
| `insphere` | FP64 | 394.1 | 65.3 | 221.0 | 312.0 | 345.5 | 259.8 | — | — |
| `insphere_weighted` | FP64 | 522.5 | — | — | — | — | — | — | 874.1 |

Nick’s host scalar also returned a nonfinite determinant on all ten injected FP64 residuals for each unweighted predicate. Those four times are omitted. Revisited, original C and CGAL matched the applicable samples in this CPU run. The native CPU timings used local batch adapters around the comparison libraries. The [native benchmarks](exact-geometric-predicates.md#native-cpu-comparisons) record the source revisions and arithmetic settings.

| Predicate | Warp GPU | Warpower interval + integer | Warpower bounded | Historical expansion |
| --- | --- | --- | --- | --- |
| `orient2d` | 18.5 | 245.3 | — | 916.5 |
| `orient3d` | 25.2 | 270.5 | 258.1 | 2,643.3 |
| `insphere` | 318.7 | 1,325.4 | 1,327.5 | 61,213.0 |
| `insphere_weighted` | 423.4 | 1,410.7 | — | 62,068.7 |

## Application timings

| Application | Device | Batch | Original (µs) | Public scalar (µs) |
| --- | --- | --- | --- | --- |
| Delaunay flips, regular grid | cuda:0 | 8,192 triangles | 50.4 | 46.3 |
| Delaunay flips, regular grid | cpu | 8,192 triangles | 509.0 | 491.8 |
| Delaunay flips, jittered grid | cuda:0 | 8,192 triangles | 87.4 | 68.7 |
| Delaunay flips, jittered grid | cpu | 8,192 triangles | 959.5 | 747.4 |
| Warpower clipping, 1% rotated | cuda:0 | 8,192 queries | 522.2 | 33.5 |
| Warpower clipping, 1% residual | cuda:0 | 8,192 queries | 1,412.2 | 440.8 |
| ffHull hand | cuda:0 | 384 sites | 2,791.3 | 3,633.0 |
| ffHull bunny | cuda:0 | 6,102 sites | 16,405.2 | 16,633.6 |
| ffHull Gaussian, widened FP32 | cuda:0 | 8,192 sites | 5,831.0 | 6,044.2 |
| ffHull Gaussian, original FP64 | cuda:0 | 8,192 sites | 5,861.6 | 5,998.3 |

The Delaunay flipper returns identical triangle indices and flip counts. The ffHull baseline uses its original raw FP64 orientation, and the direct variant calls Warp’s exact FP64 sign. All four hulls matched Qhull’s support vertices. The CSV includes the Warpower clipping cooperative variant, repeated sphere queries, and independent FP64 orientation runs on recorded Warpower cells and FEM containment.

## Caller compiler flags

Median µs per scalar weighted-circle batch. The GPU timings group 16 launches in a graph and divide by 16. Each row compares options on identical operands, and the harness checked every output against the other configurations. The measurement CSV contains this sweep for every predicate, both input precisions, both devices and the embedded cooperative schedule.

| Sites | Device | Inputs | Both off | Fusion only (default) | Fast math only | Both on |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | cuda:0 | easy | 4.17 | 3.92 | 4.13 | 3.92 |
| FP32 | cuda:0 | 1% residual | 33.51 | 32.95 | 33.53 | 32.89 |
| FP32 | cpu | easy | 45.51 | 45.46 | 45.43 | 45.52 |
| FP32 | cpu | 1% residual | 170.78 | 170.96 | 170.88 | 170.65 |
| FP64 | cuda:0 | easy | 6.37 | 5.73 | 6.37 | 5.72 |
| FP64 | cuda:0 | 1% residual | 42.13 | 41.28 | 42.06 | 41.33 |
| FP64 | cpu | easy | 19.36 | 21.48 | 19.19 | 19.93 |
| FP64 | cpu | 1% residual | 67.51 | 67.65 | 69.85 | 69.90 |

## Method and reproduction

The predicate and Delaunay suites passed 158 CPU/CUDA tests. A separate rational-oracle run checked the FP32 weighted-circle public call on 798 adversarial and ordinary cases in all four caller modes on each device. Every schedule comparison also checked the outputs of its alternatives against the scalar on the full batch.

The RTX PRO 6000 Blackwell MIG 1g.24gb was reserved exclusively for timing. The CPU was an AMD EPYC 9B45. Warp batches used `fast_math=False, fuse_fp=True` except in the caller-flag sweep and where a downstream caller supplies its own settings. The flag sweep timed all four combinations on each device, both precisions and all six families, with 16 launches per sample. The CSV reports per-launch medians. See the [benchmark design](exact-geometric-predicates.md#benchmarking) for compiler and precondition details on the CPU alternatives.

The cgroup had a four-core quota. Its additional CPU throttling totaled 220.9 ms across the 92 timed processes, including their setup and correctness checks.

The schedule sweep used 21 paired rounds for easy and 1% batches and 11 for all-residual batches. The cross-family exponent sweep, power-edge validation and unweighted Delaunay calls each ran in three fresh processes. Tables report the median of their process medians. The exponent sweep used eight launches per CUDA graph replay. Applications and native comparisons use their own launch boundaries. The CSV preserves process-level medians and within-process paired 95% bootstrap intervals. Values near parity should be read with those intervals.

The benchmark harnesses and measurement CSVs are not part of the Warp repository. They are kept on the development branch at [alecjacobson/warp@9a90af93c](https://github.com/alecjacobson/warp/tree/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments), and the `tools.experiments` commands below run from a checkout of that commit. Use a CUDA 13+ kernel cache and the machine GPU lock. Pass `--device cpu` for the CPU runs and omit `--graph` on CPU. For FP64 schedule runs substitute `--dtype float64 --count 1024`. The [native split adapter](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/compare_mesh_insphere.py) takes a local mesh-experiments checkout. The [Warpower comparison](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/compare_warpower_predicates.py) imports its checkout through `PYTHONPATH`.

```bash
gpu_run shared uv run --with scipy -m tools.experiments.benchmark_predicate_exponent_filters --device cuda:0 --verify
gpu_run exclusive uv run --with scipy -m tools.experiments.benchmark_predicate_exponent_filters --device cuda:0 --power-edges --verify
gpu_run exclusive uv run --with scipy -m tools.experiments.benchmark_predicate_exponent_filters --device cuda:0 --mesh
gpu_run exclusive uv run -m tools.experiments.benchmark_predicates --device cuda:0 --dtype float32 --count 8192 --hard 0 .01 --shape residual --repeats 21 --graph
gpu_run exclusive uv run -m tools.experiments.benchmark_predicates --device cuda:0 --dtype float32 --count 8192 --hard 0 .01 --shape residual --repeats 21 --compare-flags
gpu_run exclusive uv run -m tools.experiments.compare_mesh_insphere --mesh-experiments /path/to/mesh-experiments --nvcc "$HOME/.local/opt/cuda-13.2/bin/nvcc" --predicate insphere --count 8192 --hard .01 --shape residual --repeats 31 --verify
```

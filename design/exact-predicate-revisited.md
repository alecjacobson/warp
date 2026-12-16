<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Replaying Shewchuk Revisited in Warp

**Status**: Implemented. This record supplements [Exact geometric predicates in Warp](exact-geometric-predicates.md).

**Issue**: [GH-2524](https://github.com/NVIDIA/warp/issues/2524)

## Motivation

The exact predicates need inputs that reach every stage of the sign computation, an oracle for each call, and an independent implementation to time against. Shewchuk Revisited supplies binary64 inputs for `orient2d`, `orient3d`, `incircle` and `insphere`. Its exact integer determinant gives a per-call oracle, including exact zero. A Warp experiment reads the original operands and replays each predicate's calls in order, preserving duplicates. The normal Warp test suite also includes two self-contained cancellation cases per overload, in opposite point orders. [Pinned upstream tree][upstream] · [Warp replay](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/revisited/replay.py) · [Unit tests](../warp/tests/geometry/test_predicates.py)

## Design

The replay stays outside the Warp test suite, which borrows only a few self-contained cases from it. The sections below say which upstream inputs were taken, how each Warp call form was checked against the upstream oracle, and how the original call streams were timed.

### Which inputs are worth borrowing?

| Upstream source | What it adds to Warp |
| --- | --- |
| [202 saved fuzz seeds][seeds] | Small, stable regressions for false first-filter signs, exponent-guard boundaries, exact zeros, integer limb widths and nonfinite inputs. Each file encodes one predicate ID and the little-endian coordinate bits. |
| [Fixed error-bound and equality cases][bounds] | 25 cases chosen for extreme rounding error or a wrong approximate sign, plus six cases at equality in a particular reference filter. These test whether Warp certifies the correct sign regardless of the stage Warp reaches. |
| [106 deterministic generators][generators] | Adjacent floats at stage transitions, near-degenerate and exact lattice configurations, widely separated exponents and point permutations. The upstream differential tool emits hexadecimal coordinates and an exact sign for every row. |
| [Synthetic benchmark streams][workloads] | Mixtures with known composition and cases selected by the stage reached in the 1996 reference. The opt-in slivers stress a wide exponent span. A stage name describes the reference computation. Warp's queue count is measured separately. |
| [Delaunay call streams][streams] | Predicate arguments from incremental 2D and 3D triangulations. Integer grids, rotated grids, clustered inputs, and points near a common circle or sphere give different patterns of retries within a batch. |

The experiment reads or builds against a checkout at `aad6d927f96e3ce6d57184bf7f771096170da927`. That revision has a public-domain notice in the 1996 reference and lacks a repository-wide license file. The generators and fixtures stay in the upstream checkout. Only Warp's adapter, self-contained test constructions and measurements are stored here. [Reference notice][notice] · [Upstream tree][upstream]

### Correctness

For binary64, the replay reads Revisited's big-integer oracle sign on exported rows. For saved fuzz seeds it evaluates Warp's independent Python rational determinant. For binary32, it rounds the operands first, then computes a fresh rational sign. A row with any nonfinite coordinate goes through the public filter's `INVALID` contract. The replay checks the sign of every certified case and exercises scalar, embedded cooperative, split with scalar retries, and split with cooperative retries on every finite row. [Revisited oracle][oracle] · [Warp rational oracle](../warp/tests/geometry/_predicate_reference.py)

All certified signs and all four complete schedules matched the oracle on CPU and CUDA. Each count below is the number of inputs per device. The 128-case generator setting samples each of the same 106 generators as the quick tier, with fewer draws for the expensive families. Its rows overlap the quick tier.

| Unweighted set | Source rows | Finite FP64 signs | Finite FP32 signs checked | Signs changed by the FP32 cast |
| --- | ---: | ---: | ---: | ---: |
| Full quick tier | 920,000 | 920,000 | — | — |
| 128-case generator setting | 11,776 | 11,776 | 9,322 | 4,235 |
| All saved fuzz seeds | 202 | 198 | 103 | 71 |
| All fixed filter cases | 31 | 31 | 31 | 12 |

The full quick tier contains 273,444 exact zeros. As a negative control, the public FP64 `*_approx` calls gave 173,214 wrong signs on CPU and 247,488 on CUDA on the same operands. Warp's filter queued 655,592 and 655,596 calls respectively. Four original fuzz seeds contained nonfinite coordinates. Casting to FP32 caused overflow in another 95 seeds and 2,454 generated rows. All returned `INVALID` from the filter.

The optional weighted replay sets each power weight to the site's stored x coordinate. Subtracting the x column from the lift leaves the determinant unchanged, so both lifted predicates have a known weighted answer even at exact ties. This extends the upstream cases to nonuniform weights. In the seeds, fixed cases and 128-case generator sample, all 5,992 finite binary64 and 4,777 finite binary32 weighted signs passed on both devices. Independent power weights and one-ulp weight perturbations remain covered by Warp's [weighted tests and application timings](exact-predicate-timings.md#weighted-power-circle-result).

### Timing the original call streams

Warp ran 60,069 binary64 rows per device from five synthetic workloads and ten Delaunay triangulations, including a separate 1,024-call prefix per predicate from the sphere triangulation. Of those rows, 55,973 also had finite FP32 projections. The other 4,096 came from the shifted wide-sliver workload. The [measurement CSV](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/design/exact-predicate-revisited.csv) gives all four schedules for both precisions on CPU and CUDA, source-operand hashes and paired scalar/split-cooperative ratios. Empty timings indicate zero finite calls.

The table gives median **microseconds per FP64 batch on CUDA**. The grids, clusters and uniform triangulations used 64 sites. The circle and sphere used 512 sites. Each full trace includes every recorded call of its predicate, including exact ties.

| Workload | Predicate | Calls | Queued | Scalar | Embedded cooperative | Split, scalar retry | Split, cooperative retry |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform 3D | insphere | 1,135 | 0 | 14.5 | 12.0 | 16.2 | 16.1 |
| Integer grid 3D | insphere | 746 | 0 | 23.0 | 16.5 | 25.4 | 25.4 |
| Rotated grid 3D | insphere | 1,128 | 565 | 1,843.9 | 5,578.1 | 1,823.0 | 673.6 |
| Clusters 3D | insphere | 1,058 | 415 | 1,832.0 | 4,713.5 | 1,765.9 | 463.8 |
| Synthetic stage D | insphere | 1,024 | 1,024 | 2,567.3 | 3,118.5 | 2,576.8 | 516.9 |
| Rounded sphere, prefix | insphere | 1,024 | 1,024 | 1,821.5 | 6,446.4 | 1,825.1 | 919.5 |
| Rounded sphere, full | insphere | 8,656 | 8,656 | 2,406.0 | 6,964.5 | 2,410.9 | 7,433.7 |
| Rounded circle, full | incircle | 1,975 | 1,975 | 122.3 | 748.7 | 132.6 | 216.6 |

The integer-grid filter certified all 256 cospherical ties. All 8,656 rounded-sphere queries had nonzero exact determinants and went to the retry queue. On the first 1,024 sphere queries, split cooperative was 1.98× faster than scalar (paired 95% interval 1.98–1.99×). On the full trace, scalar was 3.09× faster. This runner assigns at most 256 cooperative retry groups to `insphere`. The ranking applies to that launch policy and batch size. On the FP32 projection of the full sphere, 4,265 signs changed and every query certified. The binary64 trace is the one that reproduces upstream's triangulation decisions.

Each device used the same contiguous stored operands and default Warp caller flags. Timings are medians of 11 paired rounds on warmed kernels and resident data, with host synchronization after every schedule. They include queue reset, filtering, retries and scatter. Generation, oracle evaluation, transfers and mesh construction precede timing. CUDA used graph replay with 32 lanes on the RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb and NVRTC 13.2. CPU used one pinned AMD EPYC 9B45 core and a tile width of one. The four-core cgroup recorded zero throttled time during the timed runs. The exporter was built with GCC 11.4. These timings measure Warp schedules on Revisited's inputs. [Timing harness](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/benchmark_predicates.py)

### Reproduction

The benchmark harnesses and measurement CSVs are not part of the Warp repository. They are kept on the development branch at [alecjacobson/warp@9a90af93c](https://github.com/alecjacobson/warp/tree/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments), and the `tools.experiments` commands below run from a checkout of that commit. Set `run_dir` to an empty directory. The exporter uses the upstream generator, stage classifier and triangulator directly. Building it requires CMake and a C++20 compiler. The upstream `differential` executable already exports its correctness corpus.

```bash
run_dir=$(mktemp -d)
git clone https://github.com/alecjacobson/shewchuk-revisited.git "$run_dir/source"
git -C "$run_dir/source" checkout --detach aad6d927f96e3ce6d57184bf7f771096170da927
cmake -S tools/experiments/revisited -B "$run_dir/build" \
    -DREVISITED_SOURCE="$run_dir/source" -DCMAKE_BUILD_TYPE=Release
cmake --build "$run_dir/build" --target export_revisited differential -j4
exporter="$run_dir/build/export_revisited"
differential="$run_dir/build/revisited/tests/differential"
mkdir "$run_dir/samples"
"$differential" --dump-sample --tier quick > "$run_dir/samples/quick"
"$differential" --dump-sample --cases-per-generator 128 > "$run_dir/samples/generators"
"$exporter" filter_cases > "$run_dir/samples/filter_cases"
for dataset in uniform mix_easy mix_surface stage_D sliver_widest_shifted; do
    "$exporter" "$dataset" 1024 > "$run_dir/samples/$dataset"
done
for dim in 2 3; do
    for family in uniform grid rotated_grid clusters; do
        dataset=delaunay${dim}d_$family
        "$exporter" "$dataset" 32768 0 .0001 > "$run_dir/samples/$dataset"
    done
done
"$exporter" delaunay2d_circle 1000000 0 .01024 > "$run_dir/samples/delaunay2d_circle"
"$exporter" delaunay3d_sphere 1000000 0 .1024 > "$run_dir/samples/delaunay3d_sphere"
"$exporter" delaunay3d_sphere 1024 0 .1024 > "$run_dir/samples/delaunay3d_sphere_prefix1024"
```

The workload arguments are the per-predicate call limit, stream seed (default zero) and Delaunay point-count scale. Each JSON result includes a SHA-256 over the original little-endian binary64 operands in call order. Use the machine's `gpu_run` wrapper and a CUDA 13+ Warp build. Pass `--device cpu` for the host run and `--dtype float32` for the projection.

```bash
gpu_run shared uv run -m tools.experiments.revisited.replay "$run_dir/samples/quick"
gpu_run shared uv run -m tools.experiments.revisited.replay --affine-weights \
    "$run_dir/source/tests/fuzz/corpus" "$run_dir/samples/filter_cases" "$run_dir/samples/generators"
gpu_run exclusive uv run -m tools.experiments.revisited.replay --repeats 11 "$run_dir/samples/delaunay3d_sphere"
```

[upstream]: https://github.com/alecjacobson/shewchuk-revisited/tree/aad6d927f96e3ce6d57184bf7f771096170da927
[seeds]: https://github.com/alecjacobson/shewchuk-revisited/tree/aad6d927f96e3ce6d57184bf7f771096170da927/tests/fuzz/corpus
[bounds]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/tests/filter_extremes.h
[generators]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/tests/generators.cpp
[workloads]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/bench/workloads.cpp
[streams]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/bench/delaunay_stream.cpp
[notice]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/reference/predicates.c#L9-L14
[oracle]: https://github.com/alecjacobson/shewchuk-revisited/blob/aad6d927f96e3ce6d57184bf7f771096170da927/tests/oracle.h

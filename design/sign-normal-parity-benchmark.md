# Normal versus parity signing: paired GPU benchmark

Measured on 2026-12-04, on branch `ajacobson/sign-normal-with-topology` at `7ff5eae4f` plus the benchmark tools in this change. Native query implementations were unchanged.

## Findings

The surprising ordering survives a fresh, paired benchmark: over all 4,963 meshes, `sign_normal` takes **4.4% longer in aggregate** than default one-ray `sign_parity` (2.8934 versus 2.7706 seconds summed across mesh medians). Parity wins on **3,619/4,963 meshes (72.9%)**; the median per-mesh normal/parity ratio is **1.080**. An independent, stratified 128-mesh repeat preserves the winner on every mesh.

Query location changes the ordering. On the same 128 meshes, normal used 22.0% less aggregate query time near the surface, while parity won for the original bounding-box queries. There is no reliable triangle-count threshold that selects the faster method across shapes.

![Paired normal/parity timings across the corpus, query locations, mesh resolutions, and separated slabs](sign-normal-parity-benchmark.svg)

All ratios in the figure are **normal time / one-ray parity time**. Above one favors parity; below one favors normal. Panel A shows counts of meshes per hexagon and size-bin medians. Panel B shows medians, interquartile boxes, and 1.5-IQR whiskers, with outliers omitted from that panel only. Panels C and D report repeated timing medians for controlled geometry.

## Measurement protocol

- Full corpus: all 4,963 retained solid, non-self-intersecting, vertex- and edge-manifold Thingi10K meshes, with their original 10,000 uniformly sampled bounding-box queries. Points and vertices are converted once to FP32 at the original scale. No meshes are selected using their timing results.
- Both methods run in the same process on the same `wp.Mesh`, BVH, points, query radius, and stream. Each writes the same five arrays: distance, sign, face index, closest point, and validity. Mesh creation, file reads, JIT compilation, transfers, validation, and refitting are excluded from query time.
- Primary queries use the public defaults compiled into the kernel: normal epsilon `1e-3`, parity one ray and perturbation scale `0.1`. The query radius is twice the bounding-box diagonal. CUDA block size is 256. The primary mesh uses the CUDA default LBVH with four primitives per leaf and no winding-number storage.
- Each method receives three warmup launches and a warmed calibration graph. A timed graph repeats a query 4–256 times, targeting at least approximately 2 ms for the fastest method, subject to those limits. Every reported sample is a CUDA-event measurement divided by the graph's launch count.
- Eight timing rounds are organized into four pairs. Within each pair, method order is randomized and then reversed. In the two-method primary comparison, each method therefore runs equally often first and second. The controlled synthetic sweeps use twelve rounds. Repeated launches share resident inputs; these are warmed throughput measurements, not first-call latency or cold-cache measurements.
- Per-mesh results are medians across timing rounds. The aggregate ratio divides the sums of per-mesh median times; the median ratio gives each mesh equal weight. Individual query points are not treated as independent timing replicates.
- A second campaign uses one seeded random mesh from each of 128 equal-count strata sorted by triangle count. Its uniform-query measurements independently repeat identical FP32 inputs with a new timing-order seed. It also tests near-surface, inside-only, and outside-only queries on those same meshes.
- Near-surface queries sample triangle area uniformly and offset half the points to each side by `1e-4 * bounding_box_diagonal`. Inside/outside cohorts use the saved winding reference and sample with replacement to keep each batch at 10,000 points. All 128 meshes have both cohorts.

The eight-mesh pilot additionally compares runtime-valued query parameters with compile-time defaults. Runtime ray counts can cost more than a compile-time one-ray specialization, especially on small meshes. The primary comparison uses the default specialization for both methods; the historical full-corpus controls passed parameters at runtime.

## Full corpus and resolution

| Triangles | Meshes | Aggregate normal / parity | Median mesh ratio | Meshes favoring parity |
| --- | ---: | ---: | ---: | ---: |
| Fewer than 100 | 239 | 1.165 | 1.174 | 204 |
| 100–999 | 1,355 | 1.217 | 1.200 | 1,229 |
| 1,000–9,999 | 2,129 | 1.060 | 1.071 | 1,479 |
| 10,000–99,999 | 1,035 | 1.009 | 1.009 | 569 |
| 100,000 or more | 205 | 1.034 | 1.036 | 138 |

Larger real meshes tend to make this comparison closer, but the relationship is not monotonic. Triangle count has a Spearman correlation of −0.471 with the time ratio. Component count (−0.089) and genus (−0.005) have little marginal association; mean dihedral angle (+0.421) and median triangle aspect ratio (+0.264) have stronger associations. These are observational correlations across different shapes, not isolated causes. The controlled cube sweep below shows that increasing resolution on one fixed shape can move the ratio in the opposite direction.

Within the primary run, the median relative timing spread, `(p90 - p10) / median`, is 0.18%; its 95th percentile across mesh/method combinations is 0.41%. For 4,927 meshes, the middle 80% of paired timing ratios stay on the same side of one. These empirical ranges describe repeatability, not confidence intervals. The independent 128-mesh repeat keeps all 128 winners, with a median relative ratio change of +0.027% and a 95th-percentile absolute change of 2.36%.

Both methods return a valid closest-point result for all 49.63 million primary query points; every additional cohort and control also has zero invalid queries. This checks benchmark execution, not sign correctness, which is covered by the separate robustness study. All 21 synthetic meshes pass checks for positive triangle areas, two oppositely oriented faces per edge, expected Euler characteristic, and positive signed volume.

These fresh measurements supersede the earlier cached-control estimate for this specific normal/parity comparison. The previous 8.8% aggregate slowdown came from single-launch host wall times, a fixed method order, winding-enabled meshes, runtime-valued parameters, and a different revision. The new experiment changes several of those conditions, so it does not assign the difference between the two estimates to one cause.

## Query location

The following rows use the same 128 selected meshes and 10,000 queries per mesh:

| Query distribution | Aggregate normal / parity | Median mesh ratio | Meshes favoring normal |
| --- | ---: | ---: | ---: |
| Original bounding-box uniform | 1.057 | 1.095 | 34 / 128 |
| Near surface | 0.780 | 0.881 | 90 / 128 |
| Inside only | 0.970 | 0.995 | 64 / 128 |
| Outside only, within the bounding box | 1.075 | 1.111 | 37 / 128 |

The speed advantage of parity in volume samples does not carry over to area-sampled near-surface queries in this experiment. This is a performance finding, not a change to either method's validity assumptions or numerical robustness.

Three-ray parity is substantially more expensive than one-ray parity. On this 128-mesh sample, the median normal / three-ray-parity ratio is 0.687 for bounding-box queries and 0.361 near the surface. The default one-ray comparison must not be presented as a comparison against every parity configuration.

## Controlled geometry

### Resolution without changing the cube's shape

The cube sweep subdivides its six planar sides, preserving shared vertex indices, orientation, and the exact same geometric surface. Every resolution uses identical bounding-box query coordinates, verified by FP32 input hashes. Triangle counts range from 12 to 786,432.

At 786,432 triangles, normal takes 0.878 ms and parity 0.395 ms per 10,000 volume queries: parity is 2.22 times faster. For near-surface queries on the same mesh, normal takes 0.0753 ms and parity 0.1380 ms: normal is 1.83 times faster. Surface samples follow the same area-uniform distribution at each resolution, but their individual coordinates change with tessellation.

The torus sweep ranges from 64 to 262,144 triangles. At the finest resolution, normal and parity take 4.573 and 4.399 ms on bounding-box queries, respectively. Near the surface they take 0.1065 and 0.5022 ms, making normal 4.71 times faster. Unlike the cube, the triangulated torus approximates a curved surface more closely as resolution increases.

### Complexity at fixed triangle count

The slab sweep holds the total at 49,152 triangles while increasing the number of disjoint closed slabs from 1 to 256. The slabs lie within a unit cube and are arranged along the x axis, so rays can cross many of them. Total enclosed volume stays at 0.6. Their thickness, spacing, outer x extent, triangle aspect ratios, and per-slab tessellation change; this illustrates layout dependence rather than isolating one abstract topological invariant. Bounding-box samples follow each configuration's own bounding box.

For bounding-box queries, the normal/parity ratio falls from 1.61 with one slab to 0.0453 with 256 slabs. At the latter setting, normal takes 0.0580 ms and parity 1.2792 ms. Constant total triangle count plainly does not imply constant relative query cost.

## Why the ordering changes

The implementations do different work beyond their closest-point search. Normal signing computes distances with square roots, admits candidates within an epsilon-expanded distance, and classifies and accumulates normals for qualifying candidates encountered during traversal. Parity uses a strict squared-distance nearest search, then counts ray intersections. See [normal signing](../warp/native/mesh.h) and the parity traversal in the same file.

For a planar surface and a query at distance `d`, a distance tolerance `delta` admits points roughly within a tangential radius satisfying `r² <= 2*d*delta + delta²`. With triangle spacing `h` and `delta` proportional to `epsilon*h`, the number of triangles in that region can grow approximately with `epsilon*d/h`. Refining a flat mesh can therefore increase normal-accumulation work even though its absolute epsilon shrinks. Moving queries close to the surface reduces that region. This is a geometric estimate of the tolerance region, not a measured count of visited BVH nodes.

As a diagnostic, setting normal's epsilon to zero nearly halves its time on the finest cube's volume queries (0.878 to 0.449 ms), but changes the near-surface time much less (0.0753 to 0.0702 ms). This is consistent with the tolerance-region explanation. Epsilon also participates in feature classification, and setting it to zero changes signs on real meshes; it is not a proposed correctness-preserving optimization.

Conversely, parity's extra traversal can dominate when a ray crosses many surfaces, while a nearby closest point lets normal signing finish cheaply. This explains why near-surface and separated-slab workloads can favor normal so strongly. BVH traversal counts were not instrumented, so attribution among traversal, arithmetic, and memory costs remains an inference supported by the controlled experiments.

## Sensitivity and limits

These controls use the same 32 meshes, chosen as every fourth member of the stratified 128-mesh sample. Compare them with their matched baseline, not the full-corpus aggregate:

| Configuration | Queries per mesh | Aggregate normal / parity | Median mesh ratio |
| --- | ---: | ---: | ---: |
| Baseline: LBVH, winding storage disabled | 10,000 | 1.020 | 1.065 |
| Winding storage enabled | 10,000 | 1.022 | 1.061 |
| Larger query batch, LBVH | 100,000 | 1.002 | 1.105 |
| SAH BVH construction | 10,000 | 1.066 | 1.112 |

Winding storage changes little here. Increasing the batch size brings the aggregate close to a tie, while individual ratios move in both directions; the median mesh ratio remains above one. The larger batches resample the original 10,000 points with replacement. They also have more timing variation: the median relative spread is 1.32%, with a 95th percentile of 3.89%. At block size 256, 10,000 queries launch only 40 blocks on this 94-SM device, while 100,000 queries launch 391 blocks. Increased parallelism is a plausible contributor to the batch-size effect; occupancy was not profiled.

SAH reduces both methods' aggregate absolute times on this subset, but changes some individual ratios substantially: the 95th-percentile absolute relative ratio change is 29.9%. BVH construction is therefore another relevant workload choice.

Hardware: NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb, 94 SMs; CUDA toolkit 12.9.1, driver 595.58. Every GPU campaign uses the machine-wide cooperative exclusive lock, including initialization, warmup, and cleanup, released between bounded batches. Activity checks inside each exclusive window found no visible competing process. MIG process visibility is restricted, so those checks cannot establish hardware-wide isolation.

CPU quota is four cores (`cpu.max = 400000 100000`). Across the 41 non-pilot benchmark windows, cgroup counters advance by six throttled periods and 0.254 seconds of throttled time; six windows are affected. The measured processing loops total 701 seconds. These are container-wide counters, not benchmark-exclusive CPU attribution. Query times use GPU events and exclude CPU setup, but the cooperative GPU lock does not reserve CPU resources.

The results cover one GPU configuration and fixed query radii. Small-radius contact queries, cold caches, other BVH leaf sizes, and other GPU architectures can change the ordering. The synthetic and query-location experiments show why a universal speed ranking would be misleading even before changing hardware. This experiment does not retime topology signing or mesh refitting.

## Reproduction and retained data

The measurement runner is [benchmark_mesh_sign_methods.py](../tools/benchmark_mesh_sign_methods.py); the analysis and plotting script is [analyze_mesh_sign_benchmark.py](../tools/analyze_mesh_sign_benchmark.py). Use an existing `pseudonormal-tests` corpus; no downloads are performed. Run each GPU command under an exclusive GPU allocation or the machine's GPU lock wrapper.

```bash
# Repeat for offsets 0, 256, ..., 4864; use a fresh output directory per batch.
uv run --no-sync tools/benchmark_mesh_sign_methods.py \
  --corpus /path/to/pseudonormal-tests \
  --output outputs/sign-normal-topology/sign-comparison/full/batch-0000 \
  --offset 0 --limit 256 --methods normal_const parity_const

uv run --no-sync tools/benchmark_mesh_sign_methods.py \
  --mode synthetic \
  --output outputs/sign-normal-topology/sign-comparison/synthetic \
  --methods normal_const parity_const unsigned normal_zero parity3 \
  --query-sets uniform surface --rounds 12

uv run --no-sync tools/analyze_mesh_sign_benchmark.py \
  --input outputs/sign-normal-topology/sign-comparison \
  --metadata /path/to/pseudonormal-tests/results/full-4963/selected_metadata.csv \
  --figure design/sign-normal-parity-benchmark.svg \
  --summary-csv design/sign-normal-parity-per-mesh.csv \
  --sweep-csv design/sign-normal-parity-sweeps.csv
```

The analysis command also requires the cohort and sensitivity campaigns described above. Their mesh IDs and all additional measurement medians are in [the sweep summary](sign-normal-parity-sweeps.csv), grouped by its `study` column. To reproduce those campaigns, pass the corresponding IDs with `--file-ids` and these options:

| Study | Batch size in meshes | Additional options |
| --- | ---: | --- |
| `cohorts` | 16 | `--methods normal_const parity_const unsigned normal_zero parity3 --query-sets uniform surface inside outside --seed 20261205` |
| `winding` | 8 | `--methods normal_const parity_const --winding --seed 20261206` |
| `large_batch` | 8 | `--methods normal_const parity_const --samples 100000 --seed 20261206` |
| `sah` | 8 | `--methods normal_const parity_const --constructor sah --seed 20261206` |

Use distinct directories under `<input>/<study>/batch-*`, with the same `--corpus` as the primary run. Each mesh seeds its random generator independently, so partitioning the selected IDs into batches does not change its generated queries. The initial stratified selection used NumPy's default random generator with seed 20261204; the checked-in IDs make repeating that selection unnecessary.

Complete arguments, source hashes, CPU counters, raw paired timing samples, and input hashes are retained under `outputs/sign-normal-topology/sign-comparison/`. Those raw files are Git-ignored. The [per-mesh summary](sign-normal-parity-per-mesh.csv), [sweep summary](sign-normal-parity-sweeps.csv), and [figure](sign-normal-parity-benchmark.svg) are included in the branch.

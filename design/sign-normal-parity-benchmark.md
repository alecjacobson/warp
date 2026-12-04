# Normal, parity, and topology signing: paired GPU benchmark

Measured on 2026-12-04, on branch `ajacobson/sign-normal-with-topology` at `5c1b37879` plus the benchmark-tool changes in this update. The native queries and the array-based pure Warp pseudonormal implementation are unchanged.

## Findings

With all three methods measured together, **topology signing is 1.403× faster than normal and 1.344× faster than one-ray parity in aggregate**. It is the fastest of the three on **4,956/4,963 meshes**. The normal/parity ordering remains workload-dependent: normal takes 4.4% longer in aggregate on the primary bounding-box queries.

Parity wins on six four-triangle meshes and one 452-triangle mesh with three connected components (ID 170134). The tetrahedron differences are at most 8.6%, or 0.49 microseconds per 10,000-query batch. On mesh 170134, topology takes 7.5% longer than parity, a difference of 4.81 microseconds. Topology is faster than the existing normal query on every mesh.

| Method | Summed query time | Time / topology time |
| --- | --- | --- |
| `sign_normal` | 2.895165 s | 1.403× |
| `sign_parity` (one ray) | 2.772287 s | 1.344× |
| `sign_normal_with_topology` | 2.063143 s | 1.000× |

![Paired timings for all three signing methods across the corpus, query locations, resolutions, and separated slabs](sign-normal-parity-benchmark.svg)

Figure ratios use **method time / one-ray parity time**. Below one favors the plotted method; above one favors parity. Panels A and B show mesh counts per hexagon and size-bin medians. Panel C compares normal (orange) and topology (green) on the same query cohorts; boxes show interquartile ranges and 1.5-IQR whiskers, with outliers omitted from that panel only. Panels D–F use solid lines for bounding-box samples and dashed lines for near-surface samples. Parity is the dotted reference at one throughout.

## Measurement protocol

- Full corpus: all 4,963 retained solid, non-self-intersecting, vertex- and edge-manifold Thingi10K meshes, with their original 10,000 uniformly sampled bounding-box queries. Vertices and query points are converted once to FP32 at the original scale. Mesh selection is independent of timing results.
- All three methods run in the same process on the same `wp.Mesh`, BVH, points, query radius, and stream. Each writes the same five arrays: distance, sign, face index, closest point, and validity. The mesh enables `support_sign_normal_with_topology=True`, so topology is constructed once and shared across all queries. Mesh and adjacency construction, input loading, JIT compilation, transfers, validation, and refitting are excluded from query time.
- Normal uses its public default epsilon `1e-3`; parity uses its public defaults of one ray and perturbation scale `0.1`, compiled into the query kernel. Topology uses the public `wp.mesh_query_point_sign_normal_with_topology` wrapper and its array-taking pure Warp pseudonormal function. Query radius is twice the bounding-box diagonal, block size is 256, and the primary mesh uses CUDA's default LBVH with four primitives per leaf and winding storage disabled.
- Each method receives three warmup launches and a warmed calibration graph. A timed graph repeats a query 4–256 times, targeting approximately 2 ms or more for the fastest method, subject to those limits. Each sample is a CUDA-event measurement divided by the graph's launch count.
- Twelve timing rounds form six pairs. Each pair randomizes method order and then reverses it, balancing earlier versus later execution. Repeated launches share resident inputs; these are warmed throughput measurements, not first-call latency or cold-cache measurements.
- Per-mesh results are medians across rounds. Aggregate ratios divide sums of per-mesh median times; median ratios give each mesh equal weight. Query points are not treated as independent timing replicates.
- The independent repeat and query-location campaign uses the same previously selected 128 meshes: one seeded random mesh from each equal-count stratum sorted by triangle count. Its bounding-box inputs are identical to the primary run, verified by FP32 hashes. Timing order uses a different seed.
- The cohort and synthetic campaigns additionally time unsigned queries, zero-epsilon normal queries, and three-ray parity. Automatic graph lengths can therefore differ from the primary comparison, because calibration uses the fastest included method.
- Near-surface queries sample triangle area uniformly and offset half the points to each side by `1e-4 * bounding_box_diagonal`. Inside/outside cohorts use saved winding-reference classifications and sample with replacement to keep each batch at 10,000 queries. All 128 meshes have both cohorts.
- Query generation and timing order use separate random generators, so adding methods or changing timing rounds cannot change generated queries. This change means that some generated cohorts differ from the earlier two-method study; the retained full-corpus bounding-box inputs are identical. All three methods within each new case receive exactly the same inputs.

All methods are freshly timed in this campaign. The earlier two-method study and historical topology measurements are retained separately; none are substituted into the new comparisons.

## Full corpus and resolution

| Triangles | Meshes | Normal / parity | Normal / topology | Parity / topology |
| --- | --- | --- | --- | --- |
| <100 | 239 | 1.165 | 1.771 | 1.520 |
| 100–999 | 1355 | 1.216 | 1.819 | 1.496 |
| 1,000–9,999 | 2129 | 1.060 | 1.525 | 1.439 |
| 10,000–99,999 | 1035 | 1.009 | 1.328 | 1.315 |
| ≥100,000 | 205 | 1.034 | 1.279 | 1.237 |

Each ratio above uses summed median times within its triangle-count bin.

Triangle count has a Spearman correlation of -0.470 with normal/parity time and +0.418 with topology/parity time. For topology/parity, component count has correlation -0.003 and genus -0.060. These are marginal associations across different meshes, not isolated causal effects.

There is no universal triangle-count threshold for the fastest method. The real-mesh comparison mixes shapes and tessellations; the controlled cube sweep below isolates resolution while preserving the surface.

## Query location

Each row uses the same 128 selected meshes and 10,000 queries per mesh. Speedups divide the indicated control's summed median times by topology's summed median times:

| Query distribution | Normal / parity | Normal / topology | Parity / topology | Topology fastest |
| --- | --- | --- | --- | --- |
| Bounding-box uniform | 1.058 | 1.435× | 1.356× | 128 / 128 |
| Near surface | 0.776 | 1.627× | 2.097× | 128 / 128 |
| Inside only | 0.966 | 1.433× | 1.482× | 128 / 128 |
| Outside only | 1.081 | 1.472× | 1.361× | 128 / 128 |

For near-surface queries, normal uses 22.4% less aggregate time than parity, while topology is 1.63× faster than normal and 2.10× faster than parity. Mesh cleanliness alone does not select the fastest query; query distribution matters.

Three-ray parity is included as a diagnostic in the cohort and synthetic campaigns. The primary comparison is explicitly against default one-ray parity, not every parity configuration. Epsilon-zero normal queries are also diagnostic; they can change signs and are not a correctness-preserving optimization.

## Controlled geometry

The cube sweep subdivides six planar sides with shared indices and consistent orientation, preserving the exact unit-cube surface. It ranges from 12 to 786,432 triangles. Identical bounding-box coordinates are used at every resolution, verified by FP32 hashes. Near-surface points follow the same area distribution but their individual coordinates change with tessellation.

The torus sweep ranges from 64 to 262,144 triangles, with major radius 1 and minor radius 0.35. Unlike the cube, increasing resolution improves the approximation to a curved surface.

The slab sweep holds total triangle count at 49,152 and enclosed volume at 0.6 while increasing the number of disjoint closed slabs from 1 to 256. Slabs lie inside a unit cube along the x axis. Thickness, spacing, outer x extent, triangle aspect ratios, and per-slab tessellation change; this illustrates layout dependence, not the isolated effect of an abstract topological invariant. Volume queries use each configuration's own bounding box.

Milliseconds per 10,000 queries:

| Mesh | Queries | Normal | Parity | Topology |
| --- | --- | --- | --- | --- |
| Cube, 786,432 faces | BBox | 0.8779 | 0.3944 | 0.3161 |
| Cube, 786,432 faces | Near surface | 0.0800 | 0.1514 | 0.0577 |
| Torus, 262,144 faces | BBox | 4.5695 | 4.3945 | 3.6679 |
| Torus, 262,144 faces | Near surface | 0.1093 | 0.5138 | 0.0874 |
| 1 slab, 49,152 faces | BBox | 0.3900 | 0.2419 | 0.1884 |
| 1 slab, 49,152 faces | Near surface | 0.0624 | 0.1159 | 0.0456 |
| 256 slabs, 49,152 faces | BBox | 0.0574 | 1.2839 | 0.0364 |
| 256 slabs, 49,152 faces | Near surface | 0.0470 | 1.3097 | 0.0352 |

On the finest cube's volume queries, topology is 2.78× faster than normal and 1.25× faster than parity. At 256 slabs, it is 1.58× faster than normal and 35.31× faster than parity. The large slab speedup is specific to this arrangement; it is not a full-corpus expectation.

The geometry generators are unchanged from the two-method study, where all 21 meshes passed checks for positive triangle areas, two oppositely oriented faces per edge, expected Euler characteristic, and positive signed volume.

## Why the ordering changes

Normal signing computes distances with square roots, admits candidates within an epsilon-expanded distance, and classifies and accumulates normals for qualifying candidates encountered during traversal. Parity uses a strict squared-distance nearest search and then counts ray intersections. Topology uses a strict closest-feature search and accumulates only the incident normals for that selected face, edge, or vertex. See [the native searches](../warp/native/mesh.h) and [the pure Warp pseudonormal function](../warp/_src/geometry/pseudonormal.py).

For a planar surface and a query at distance `d`, distance slack `delta` admits a tangential region approximately satisfying `r² <= 2*d*delta + delta²`. With triangle spacing `h` and `delta` proportional to `epsilon*h`, the number of triangles in that region can grow approximately with `epsilon*d/h`. Thus refining a flat surface can increase normal-accumulation work for distant queries even though its absolute epsilon shrinks. Topology avoids this tolerance region; nearby queries also reduce the region for the existing normal method.

Conversely, parity's extra traversal can dominate when rays cross many surfaces, while a nearby closest feature keeps both normal methods cheap. These are explanations supported by the controlled experiments; BVH traversal counts and occupancy were not instrumented, so the measurements do not isolate arithmetic, traversal, and memory costs.

## Sensitivity, repeatability, and validity

The following controls use the same 32 meshes, every fourth member of the preselected 128-mesh sample. Compare with this matched baseline rather than the full corpus:

| Configuration | Queries per mesh | Normal / parity | Normal / topology | Parity / topology |
| --- | --- | --- | --- | --- |
| LBVH baseline | 10,000 | 1.022 | 1.463× | 1.432× |
| Winding storage enabled | 10,000 | 1.023 | 1.463× | 1.431× |
| Larger batch, LBVH | 100,000 | 1.009 | 1.449× | 1.435× |
| SAH construction | 10,000 | 1.067 | 1.493× | 1.399× |

Topology's aggregate advantage persists in all three controls. The 100,000-query batches resample the saved 10,000 points with replacement. At block size 256 they launch 391 blocks instead of 40 on this 94-SM GPU, so increased parallelism is a plausible contributor to the batch-size effect. Their median relative timing spread for topology is 1.25%, with a 95th percentile of 2.70%.

For primary topology timings, the median relative spread `(p90 - p10) / median` is 0.21%; its 95th percentile across meshes is 0.44%. The middle 80% of paired timing ratios favor topology on 4,963 meshes versus normal and 4,956 versus parity. These empirical ranges describe repeatability, not confidence intervals.

The independent 128-mesh repeat preserves the topology/normal winner on 128/128 meshes and the topology/parity winner on 128/128. The respective 95th-percentile absolute relative ratio changes are 1.96% and 2.07%.

Out of 49.63 million primary queries per method, invalid-result counts are **normal: 0; parity: 0; topology: 5**. The additional cohorts and controls contain 0 invalid results across the three primary methods. Restricting the primary aggregate to the 4,962 meshes with all queries valid gives topology speedups of 1.403× versus normal and 1.344× versus parity. All five primary invalid results occur on mesh 423825, matching the earlier robustness study's count for that mesh.

Valid queries are not a proof of correct signs. The separate full-corpus robustness study remains applicable because the query implementations are unchanged. This timing study does not retest libigl or winding-reference accuracy. Topology explicitly returns an invalid result for undefined pseudonormals; such cases are retained in the timings and reported rather than silently excluded.

## Hardware and scope

NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb, 94 SMs; CUDA toolkit 12.9.1, driver 595.58. Each GPU batch holds the machine-wide cooperative exclusive lock through initialization, warmup, timing, and cleanup, releasing it between bounded batches. Activity checks inside the exclusive windows found no visible competing process. MIG process visibility is restricted, so these checks cannot establish hardware-wide isolation.

CPU quota is four cores (`cpu.max = 400000 100000`). Across 41 non-pilot windows, cgroup counters advance by 4 throttled periods and 0.098 seconds of throttled time. Processing loops total 1274 seconds. These are container-wide counters, not benchmark-exclusive CPU attribution. GPU-event query times exclude CPU setup; the cooperative GPU lock does not reserve CPU resources.

These results cover one GPU configuration and fixed query radii. Small-radius contact queries, cold caches, other leaf sizes, and other GPU architectures can change the ordering. Adjacency allocation and construction are additional costs outside the query measurements. **Refit timings are not updated by this study.**

## Reproduction and retained data

Use [benchmark_mesh_sign_methods.py](../tools/benchmark_mesh_sign_methods.py) with an existing `pseudonormal-tests` corpus; it performs no downloads. Run GPU commands under an exclusive GPU allocation or the machine's lock wrapper. Use fresh output directories.

```bash
# Repeat for offsets 0, 256, ..., 4864.
uv run --no-sync tools/benchmark_mesh_sign_methods.py \
  --corpus /path/to/pseudonormal-tests \
  --output outputs/sign-normal-topology/sign-comparison-three/full/batch-0000 \
  --offset 0 --limit 256 --rounds 12 \
  --methods normal_const parity_const topology

uv run --no-sync tools/benchmark_mesh_sign_methods.py \
  --mode synthetic \
  --output outputs/sign-normal-topology/sign-comparison-three/synthetic \
  --methods normal_const parity_const unsigned normal_zero parity3 topology \
  --query-sets uniform surface --rounds 12

uv run --no-sync tools/analyze_mesh_sign_benchmark.py \
  --input outputs/sign-normal-topology/sign-comparison-three \
  --metadata /path/to/pseudonormal-tests/results/full-4963/selected_metadata.csv \
  --figure design/sign-normal-parity-benchmark.svg \
  --summary-csv design/sign-normal-parity-per-mesh.csv \
  --sweep-csv design/sign-normal-parity-sweeps.csv
```

The analysis also requires the cohort and sensitivity campaigns. Their IDs and medians are in [the sweep summary](sign-normal-parity-sweeps.csv), grouped by `study`. Pass the corresponding IDs via `--file-ids`, always use `--rounds 12`, and add:

| Study | Meshes per batch | Additional options |
| --- | ---: | --- |
| `cohorts` | 16 | `--methods normal_const parity_const unsigned normal_zero parity3 topology --query-sets uniform surface inside outside --seed 20261205` |
| `winding` | 8 | `--methods normal_const parity_const topology --winding --seed 20261206` |
| `large_batch` | 8 | `--methods normal_const parity_const topology --samples 100000 --seed 20261206` |
| `sah` | 8 | `--methods normal_const parity_const topology --constructor sah --seed 20261206` |

Use `<input>/<study>/batch-*` output directories. Random generators are seeded per mesh, so partitioning IDs into batches does not change generated queries. The original selection used NumPy's default random generator with seed 20261204; the checked-in IDs make repeating that selection unnecessary.

Complete arguments, source hashes, CPU counters, raw paired timing samples, diagnostics, and input hashes are retained under `outputs/sign-normal-topology/sign-comparison-three/`. The earlier two-method campaign remains under `outputs/sign-normal-topology/sign-comparison/`. Raw artifacts are Git-ignored; the [per-mesh CSV](sign-normal-parity-per-mesh.csv), [sweep CSV](sign-normal-parity-sweeps.csv), and [figure](sign-normal-parity-benchmark.svg) are included in the branch.

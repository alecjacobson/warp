# Signed closest-point queries using topology

**Status**: Implemented and validated on CPU and CUDA; residual FP32 limitations remain

**Issue**: [GH-1836](https://github.com/NVIDIA/warp/issues/1836)

## Motivation

The existing normal-sign query gathers normals using a distance tolerance. Distinct closest features can have similar distances, so this can accumulate faces that do not meet at the returned point. Reconstructing the feature from rounded Cartesian coordinates also introduces classification errors. The [pseudonormal experiments](https://github.com/alecjacobson/pseudonormal-tests) distinguish these failures from invalid corner-angle weights and from the remaining numerical limitations of FP32 nearest-point searches.

## Design

Construct a mesh with `support_sign_normal_with_topology=True`, then call `wp.mesh_query_point_sign_normal_with_topology(id, point, max_dist)` inside a kernel. The result has the existing `MeshQueryPoint` interface. Existing constructors and sign methods retain their behavior.

Construction calls `tri_tri_adjacency` with the known vertex count, without host synchronization. The mesh owns a flat adjacency array with three int32 neighbors per face (12 bytes per triangle). Native descriptors borrow this array just as they borrow points and indices. Indices must encode a consistently oriented vertex- and edge-manifold mesh. Shared positions with different indices are not welded. These are caller preconditions, not a mesh validation service.

`Mesh.refit(*, rebuild_topology=False)` updates BVH bounds and any winding-number data while preserving adjacency for the common position-only case. After in-place index edits, including face or corner reordering, callers must use `refit(rebuild_topology=True)` to rebuild adjacency as well. Array sizes must stay fixed. A copy into the original adjacency allocation keeps its address stable for captured queries. Assigning new points automatically refits the BVH without rebuilding adjacency; index edits still require an explicit topology rebuild. Meshes without topology support ignore the flag. Normals are never cached, so deformations are reflected immediately after refit. CPU and CUDA capture/replay work.

APIC serialization saves adjacency as a graph-owned memory region and restores its descriptor when reconstructing each mesh. Format 21 adds an optional adjacency-region ID; the loader also accepts format 20 mesh records with no adjacency. The saved adjacency adds 12 bytes per triangle, with no change to query arithmetic or launches. Refits and mesh points/velocities assignments inside a graph remain restricted to in-process replay; saving rejects these updates on both CPU and CUDA. Perform mesh preparation before capture for a serializable query graph.

The native BVH traversal minimizes squared distance and retains the winning face, Cartesian closest point, and all three barycentric coordinates together. The triangle-region calculation preserves exact zero coordinates on edges and vertices; it does not classify a reconstructed Cartesian point. Triangles with zero computed squared area are excluded, including underflow. Thin triangles are retained without a geometric sliver threshold. Sliver triangles can cause cancellation in the FP32 closest-feature calculation and produce incorrect signs even on otherwise valid closed meshes. Matching libigl's FP32 behavior does not guarantee correct signs for these cases. This is floating-point feature classification, not an exact predicate or a guarantee under degeneracy.

The actual pseudonormal test is the pure Warp function `wp.geometry.pseudonormal_test(points, indices, triangle_neighbors, face, bary, offset)`. Its arrays use the mesh's existing one-dimensional storage layout, with flattened triangle indices and opposite-edge adjacency. The function can also be called without constructing a `Mesh`. A small public Warp wrapper passes this function to a private native query template as a statically known callable; the native traversal supplies its existing array descriptors. Warp's existing callable dependency tracking includes its source in the module cache key. No code-generation changes, device function-pointer dispatch, extra kernel launch, or Python work per query are needed.

The low-level function supports both `vec3`/`float32` and `vec3d`/`float64`, with matching precision required for positions, barycentrics, and offset. The overloads specialize one inlined implementation at compile time. `wp.Mesh` queries remain FP32. The [precision report](pseudonormal-precision.md) documents complete FP64 sign agreement with libigl on the retained 49.63 million samples and verifies unchanged FP32 code generation and performance.

The test uses one unit normal for a face, the sum of the incident unit normals for an edge, and a corner-angle-weighted sum around a vertex. A vertex fan is traversed in both directions if a boundary is encountered. Corner angles use `atan2(length(cross(a,b)), dot(a,b))`, avoiding the domain error of an unclamped `acos`. Normals and angles are computed on demand. A zero or nonfinite normal emits a diagnostic and returns no valid signed query. Open surfaces yield an oriented local side; global containment requires a closed nonintersecting surface.

The native adjoint propagates barycentric derivatives with respect to the query point using the existing closest-triangle derivative. The sign and feature selection are discrete. Tests cover face, edge, and vertex regions away from transitions.

## Validation

Measured on 2026-12-04 using Warp base commit `4dc03c37297885b7848139803892ed40a66bc6e9` plus this change. The corpus contains 4,963 solid, vertex- and edge-manifold Thingi10K models and 10,000 saved samples per model: 49,630,000 query points. Vertices and queries are rounded once to FP32 at their original scale. Signs are compared to the corpus's saved rounded winding reference. Scoring excludes samples with original double distance at most `1e-5 * bounding_box_diagonal`, identically for every method. The winding reference is a numerical reference, not an exact predicate.

| Method | Wrong finite signs | Undefined normals | Wrong sign or undefined normal |
| --- | ---: | ---: | ---: |
| Existing Warp `sign_normal` | 12,016 | Not separately reported | 12,016 |
| libigl FP32 with closest-feature transport | 73 | 90 | 163 |
| Warp `sign_normal_with_topology` | 79 | 5 | 84 |

The libigl saved sign mismatch count is 158: 73 finite errors and 85 arbitrary signs on undefined normals. Five other undefined normals happen to have the reference sign. The new query reports undefined normals as `result=False`, and all five are counted as failures. Those five queries select face 318 of model 423825, also selected by libigl with a nonfinite normal.

Three full-corpus runs reproduced the 84 failures, spread across 19 models. Compared to the old query, 11,995 failures are repaired, 21 remain, and 63 failures occur on formerly correct samples. Counting every sample, including those excluded by the surface-distance cutoff, gives 111 failures. This is comparable finite-sign robustness to libigl FP32, with fewer undefined normals; it is not a claim of uniformly superior finite-sign accuracy. The remaining 79 finite errors have not all been individually diagnosed. Closest-point distances remain subject to FP32 error: the largest observed absolute distance discrepancy divided by the bounding-box diagonal was `7.6284e-4`, also present in the cached libigl FP32 result for that model.

The baselines come from `pseudonormal-tests/results/pr2586-warp-cutoff-1e-5-4963`. Its libigl core is `e810369e42090e66fc805370f9969771e93b431f`; the queried algorithms agree with local main `625e4341c085f338758a2bb529f1c335add89831` (the inspected AABB difference adds static instantiations). Its Warp baseline is `915c3d4f56432e557339752eb619a7930c813d66`; the legacy normal query body is unchanged in this checkout. New-query accuracy is freshly measured; baseline signs are reused from the saved controls.

### Query performance

Device: NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb, 94 SMs, CUDA toolkit 12.9.1, driver 595.58. Eight meshes span face-count quantiles. Each method processes the same 10,000 saved points with `max_dist = 2 * bounding_box_diagonal`, writes the same result fields, and uses its default options. Parity uses one ray. After three warmups, each of seven CUDA-event measurements times a graph containing 20 launches; the table reports the median per launch. Compilation, transfers, construction, and refit are excluded.

| Model | Triangles | Topology (ms) | Normal (ms) | Parity (ms) | Normal / topology | Parity / topology |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 93109 | 4 | 0.006150 | 0.006621 | 0.005789 | 1.08 | 0.94 |
| 68372 | 228 | 0.064933 | 0.096258 | 0.094299 | 1.48 | 1.45 |
| 237626 | 704 | 0.081061 | 0.139550 | 0.121254 | 1.72 | 1.50 |
| 98763 | 2,364 | 0.172363 | 0.300917 | 0.261261 | 1.75 | 1.52 |
| 472169 | 9,996 | 0.361728 | 0.545222 | 0.500866 | 1.51 | 1.38 |
| 78251 | 35,802 | 1.241058 | 1.501758 | 1.524992 | 1.21 | 1.23 |
| 274379 | 191,204 | 1.935939 | 2.562466 | 2.346733 | 1.32 | 1.21 |
| 226633 | 2,451,710 | 12.774030 | 15.760121 | 15.111519 | 1.23 | 1.18 |

The measured nontrivial cases are 1.21–1.75 times faster than normal signing and 1.18–1.52 times faster than parity. On the tetrahedron, parity is about 6% faster, a difference of 0.36 microseconds per batch. These results support retaining the pure Warp implementation. They do not establish a large speedup over parity for every workload; both methods still pay for a nearest-point search. CPU correctness is covered, but this table makes no CPU performance claim.

A subsequent [paired three-method study](sign-normal-parity-benchmark.md) measures the final array-based topology query alongside freshly timed normal and parity controls on all 4,963 meshes. It also covers resolution, query-location, surface-layout, batch-size, and BVH-construction sweeps. Use that study for the current full-corpus query comparison; construction and refit costs remain separate.

A machine-wide exclusive cooperative GPU lock was held through initialization, warmup, timing, and cleanup. Inside that window, `nvidia-smi pmon` showed no visible other activity, but compute-process queries returned insufficient permissions. The MIG container cannot establish hardware-wide isolation. CPU quota was four cores (`400000 100000`); `nr_throttled` stayed at 21,863 and `throttled_usec` at 1,257,152,138 throughout the final timing window.

### Construction and refit cost

Median elapsed host wall time in milliseconds, including synchronization, from five repetitions after one warmup. These earlier measurements rebuilt adjacency on every topology refit, corresponding to the current `refit(rebuild_topology=True)` path. They do not measure the new default position-only path, which preserves adjacency.

| Triangles | Plain build | Topology build | Plain refit | Topology refit with rebuilding |
| --- | ---: | ---: | ---: | ---: |
| 4 | 0.1651 | 0.2994 | 0.0272 | 0.1687 |
| 228 | 0.1008 | 0.2190 | 0.0358 | 0.1586 |
| 704 | 0.1083 | 0.2251 | 0.0376 | 0.1682 |
| 2,364 | 0.2120 | 0.3251 | 0.0468 | 0.1940 |
| 9,996 | 0.2062 | 0.4251 | 0.0461 | 0.3110 |
| 35,802 | 0.2284 | 0.3503 | 0.0500 | 0.1877 |
| 191,204 | 0.4269 | 0.5535 | 0.0819 | 0.2438 |
| 2,451,710 | 4.2110 | 5.3792 | 0.9267 | 2.5299 |

The largest mesh retains 29.4 MB of adjacency. Construction and explicit topology rebuilding also allocate temporary adjacency work arrays; 12 bytes per face describes retained storage, not peak allocation.

### Passing arrays directly

The core test now accepts `points`, `indices`, and `triangle_neighbors` directly, replacing its mesh-handle argument. The native query supplies array descriptors that it already owns; it neither copies array contents nor performs an additional lookup. Both the core test and its face-normal helper remain force-inlined.

Compared against commit `c688f0b119fcf657204ab2a71a006e790a87b19f` using the same eight meshes and timing procedure:

| Triangles | Handle interface (ms) | Array interface (ms) | Change |
| --- | ---: | ---: | ---: |
| 4 | 0.006118 | 0.005906 | -3.48% |
| 228 | 0.064979 | 0.064907 | -0.11% |
| 704 | 0.081309 | 0.081139 | -0.21% |
| 2,364 | 0.177166 | 0.174099 | -1.73% |
| 9,996 | 0.355318 | 0.357978 | +0.75% |
| 35,802 | 1.242197 | 1.241955 | -0.02% |
| 191,204 | 1.933869 | 1.933309 | -0.03% |
| 2,451,710 | 12.771767 | 12.743855 | -0.22% |

There is no material measured regression at the default block size. The largest slowdown, 0.75%, coincided with a 0.80% slowdown in unchanged parity queries; the 1.73% improvement coincided with roughly 1.4% improvements in both controls. These are sequential before/after measurements, not a precise confidence bound on the API's isolated cost. Cooperative exclusive GPU locks were held, with the same MIG visibility limitations described above. CPU throttling counters did not advance in either measurement window.

CUDA 12.9.1 `ptxas` reports 65 registers per thread for the handle version and 75 for the array version, both with a 128-byte traversal stack and no register spills. Thus the estimate is approximately zero query-time cost for the measured workload, with a possible occupancy cost in different kernels or launch configurations. The comparison does not establish standalone-helper or CPU performance.

The first after-change timing attempt reused an old cached kernel and was discarded. Passing the callback directly as a native builtin argument did not register its implementation as a hash dependency. The wrapper now binds the function to a local before passing it, using Warp's existing local-function dependency tracking. A CPU subprocess regression changes only the callback's return value while keeping the query kernel and wrapper fixed, verifying that cached code is invalidated. All 15 focused tests pass; removing the local binding makes the cache test fail by returning the previous callback's sign. The updated array example runs without constructing a mesh, and a fresh full-corpus run reproduced all 84 failures; all 39 saved failure-sample files also match the previous implementation, including samples excluded by the distance cutoff.

The array-interface measurements and compiler comparison are retained locally under `outputs/sign-normal-topology/array-interface`, with valid measurements in `before` and `after-fresh` and accuracy results in `validation`.

### Checks and reproduction

The native CPU/CUDA build succeeded. All 84 tests in the following modules passed across the available CPU and CUDA devices:

```bash
uv run --no-sync -m unittest -v \
  warp.tests.geometry.test_mesh_query_point_topology \
  warp.tests.geometry.test_mesh_query_point \
  warp.tests.geometry.test_mesh \
  warp.tests.geometry.test_delaunay
```

Coverage includes a regression that the existing sign query fails, all feature regions, closed and boundary fans, index edits and position edits in captured refits, thin and collapsed faces, strict radii, missing adjacency, undefined normals, empty meshes, and barycentric adjoints. APIC coverage now checks topology queries after loading in a fresh process on CPU and CUDA, previous-format mesh records, malformed adjacency regions, and rejection of serialized mesh updates. The new topology save/load tests fail at the old adjacency rejection; the CUDA update-rejection tests fail without the added recording guards. Both public API examples also executed successfully on CPU and CUDA. After making topology rebuilding explicit, all 44 mesh/topology tests passed on CPU and CUDA; adjacency-preservation assertions were verified to fail when either the default refit or the points setter resumed rebuilding automatically. The runtime guide's latest Sphinx doctest run passed all 28 tests. The earlier full documentation build and doctest shards completed; the HTML build emitted 1,238 warnings, including missing generated geometry stubs and unresolved references. The direct API-example checks compensate for those examples not being collected through missing stubs; that documentation build was not warning-free.

Use the existing corpus and a fresh output directory:

```bash
uv run --no-sync python tools/benchmark_mesh_query_point_topology.py \
  --corpus /path/to/pseudonormal-tests \
  --output outputs/topology-validation

uv run --no-sync python tools/benchmark_mesh_query_point_topology.py \
  --corpus /path/to/pseudonormal-tests \
  --output outputs/topology-performance --performance \
  --file-ids 93109 68372 237626 98763 472169 78251 274379 226633
```

On shared GPU machines, wrap correctness runs in the machine's shared GPU lock and performance runs in its exclusive lock. The harness requires the saved mesh cache, original samples, and comparison controls; it does not download data or build libigl. It writes source hashes, per-model results, failure samples, aggregate counts, and individual timing samples. Local artifacts from this run are retained under `outputs/sign-normal-topology/validation` and `outputs/sign-normal-topology/performance-reproducible`; they are excluded from Git.

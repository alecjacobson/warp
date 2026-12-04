<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Add topology-based normal signing [GH-1836]

## Context

The existing `mesh_query_point_sign_normal()` accumulates pseudonormals using a geometric tolerance. Nearby faces that do not meet at the closest feature can contribute, causing incorrect signs. This adds an opt-in query that selects incident faces through mesh topology and preserves the closest feature during the nearest-point search.

Related issue: [NVIDIA/warp#1836](https://github.com/NVIDIA/warp/issues/1836). Robustness cases and reference results come from [pseudonormal-tests](https://github.com/alecjacobson/pseudonormal-tests).

## What does this change?

### Public signatures

The two new kernel-callable functions are in `warp.geometry`. The closest-point query is also exported at the root as `wp.mesh_query_point_sign_normal_with_topology`. Signatures below show the inferred return types; function bodies are omitted.

```python
@wp.func(inline=True)
def mesh_query_point_sign_normal_with_topology(
    id: wp.uint64,
    point: wp.vec3,
    max_dist: float,
) -> wp.MeshQueryPoint: ...


@wp.func(inline=True)
def mesh_pseudonormal_test(
    points: wp.array[wp.vec3],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: wp.vec3,
    offset: wp.vec3,
) -> float: ...
```

`Mesh` gains the optional `support_sign_normal_with_topology: bool = False` constructor argument. Enable it to use the new query. The returned `MeshQueryPoint` exposes `result`, `sign`, `face`, `u`, and `v`; check `result` before using its closest-point fields. A valid sign is −1 inside and +1 outside. The search uses a strict `max_dist` bound.

### Signed closest-point query

```python
import warp as wp


@wp.kernel
def classify_points_kernel(
    mesh_id: wp.handle,
    query_points: wp.array[wp.vec3],
    signs: wp.array[float],
):
    i = wp.tid()
    query = wp.mesh_query_point_sign_normal_with_topology(mesh_id, query_points[i], 10.0)
    if query.result:
        signs[i] = query.sign
    else:
        signs[i] = wp.nan


points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=wp.vec3)
indices = wp.array([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3], dtype=wp.int32)
mesh = wp.Mesh(points, indices, support_sign_normal_with_topology=True)
query_points = wp.array([[0.1, 0.1, 0.1], [2, 2, 2]], dtype=wp.vec3)
signs = wp.empty(2, dtype=float)
wp.launch(classify_points_kernel, 2, inputs=[mesh.id, query_points, signs])
print(signs.numpy())  # [-1.  1.]
```

`Mesh.refit(self, *, rebuild_topology: bool = False)` preserves adjacency unless explicitly requested. Use the following calls after updating a mesh:

```python
mesh.points.assign(new_positions)
mesh.refit()  # Position-only update: reuse adjacency.

mesh.indices.assign(new_indices)
mesh.refit(rebuild_topology=True)  # Index edits: also rebuild adjacency.

mesh.points = new_points  # Automatically refit the BVH, preserving adjacency.
```

Keep vertex and triangle counts fixed. Index edits include reordering faces or corners. Assigning points does not replace the explicit topology rebuild required after index edits. Bounds and any winding-number data are refreshed regardless of `rebuild_topology`; meshes without topology support ignore the flag. Keep the mesh alive while its ID is in use.

### Pseudonormal test with arrays directly

Call the core function inside a kernel with vertex positions, flattened triangle indices, and flattened adjacency; no mesh handle is required. The existing `tri_tri_adjacency` helper produces adjacency across the edge opposite each triangle corner, with −1 for a boundary.

```python
import warp as wp
import warp.geometry


@wp.kernel
def classify_feature_kernel(
    points: wp.array[wp.vec3],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    signs: wp.array[float],
):
    # Closest feature: face 0, with closest point (0.25, 0.25, 0).
    bary = wp.vec3(0.5, 0.25, 0.25)
    offset = wp.vec3(0.0, 0.0, 1.0)  # Query point minus closest point.
    signs[0] = wp.geometry.mesh_pseudonormal_test(points, indices, triangle_neighbors, 0, bary, offset)


points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
indices = wp.array([0, 1, 2], dtype=wp.int32)
triangle_neighbors = wp.geometry.tri_tri_adjacency(
    indices.reshape((-1, 3)),
    vertex_count=len(points),
    return_neighbor_edge_indices=False,
).flatten()
signs = wp.empty(1, dtype=float)
wp.launch(classify_feature_kernel, 1, inputs=[points, indices, triangle_neighbors, signs])
print(signs.numpy())  # [1.] — the oriented positive side of this open triangle.
```

Supply the barycentric coordinates from the closest-point calculation, preserving exact zeros that identify edges and vertices; do not reconstruct feature membership from rounded coordinates. `offset` is the query point minus that closest point. The function returns −1 or +1, or NaN with a diagnostic for an undefined pseudonormal, mismatched adjacency length, or an untraversable fan. Both integer arrays are one-dimensional `int32` arrays of length `3 * num_triangles`.

### Implementation

- Build and retain adjacency with `wp.geometry.tri_tri_adjacency` at mesh construction; refresh it with `refit(rebuild_topology=True)` after in-place index changes. Ordinary refits and points assignment preserve adjacency. Retained adjacency costs 12 bytes per triangle.
- Carry the closest face, Cartesian point, and barycentric coordinates with exact feature zeros through the native BVH traversal. Accumulate only the incident faces of the selected face, edge, or vertex, without a geometric epsilon.
- Compute unit normals and vertex corner angles on demand in the pure, inlined Warp function `wp.geometry.mesh_pseudonormal_test(points, indices, triangle_neighbors, face, bary, offset)`. The native query invokes it as a statically known callable; it is also usable without a `Mesh`.
- Preserve existing query APIs and propagate barycentric derivatives with respect to the query point. Sign and feature selection are discrete. Include the callback implementation in the kernel cache key.

## Validation

### Robustness and regression coverage

Evaluated all **4,963 solid, vertex- and edge-manifold Thingi10K meshes**, with **10,000 saved query points per mesh: 49,630,000 samples**. Inputs are rounded once to FP32. The numerical reference is the saved rounded winding classification. Scoring excludes points whose original double-precision distance is at most `1e-5 * bounding_box_diagonal`, consistently across methods.

| Method | Wrong finite signs | Undefined normals | Wrong sign or undefined normal |
| --- | ---: | ---: | ---: |
| Existing `sign_normal` | 12,016 | Not separately reported | 12,016 |
| libigl FP32 with closest-feature transport | 73 | 90 | 163 |
| `sign_normal_with_topology` | 79 | 5 | 84 |

This provides comparable finite-sign robustness to libigl FP32 and substantially fewer failures than the existing normal query. It does not eliminate FP32 errors: the 84 failures span 19 models, and 63 occur on samples the old query classified correctly. Undefined pseudonormals return `result=False` instead of a valid sign. Without the surface-distance cutoff, the new query has 111 failures.

A focused regression reproduces a sign error in the existing query and passes with topology signing. The final array API reproduced the same full-corpus accuracy, including identical saved failure samples. A separate regression verifies that changing only the pseudonormal callback invalidates cached kernels; removing the dependency binding makes that test return the stale sign.

### Complete corpus topology timing against historical controls

Per-mesh timing coverage includes all **4,963 meshes and 49.63 million queries per method**. The following totals are sums of query intervals, excluding mesh construction and transfers:

| Method | Measurement | Summed query time | Time relative to topology |
| --- | --- | ---: | ---: |
| `sign_normal_with_topology` | Fresh full-corpus run | 2.316759 s | 1.000× |
| `sign_normal` | Cached control | 3.312964 s | 1.430× |
| `sign_parity` | Cached control, one ray | 3.044009 s | 1.314× |

Topology is faster on **4,958/4,963 meshes versus normal** and **4,936/4,963 versus parity**. Median per-mesh speedup ratios are **1.670×** and **1.421×**, respectively; these differ from the ratios of summed times because the latter weight meshes by query cost.

The full-corpus run was measured at [`c688f0b11`](https://github.com/alecjacobson/warp/commit/c688f0b119fcf657204ab2a71a006e790a87b19f), before the core function switched to array arguments. The final implementation at [`d829c104a`](https://github.com/alecjacobson/warp/commit/d829c104a6da92acbb414ceb5238ef96069657ee) received a separate full-corpus accuracy run and an eight-mesh timing comparison: seven nontrivial cases changed by −1.73% to +0.75%, largely tracking unchanged controls. The final array API has not received another full-corpus timing run.

Timing protocol matches the historical controls: one launch per mesh, measured with `perf_counter` around launch and device synchronization. Both paths write distance, sign, face, closest position, and validity into five separate arrays. Compilation, input loading, conversion, transfers, mesh construction, output allocation, and validation are excluded. Meshes enable winding support to match the controls, with topology support additionally enabled for the new query. Query radius is twice the original bounding-box diagonal.

Only topology was freshly timed across the corpus; normal and parity results were reused from `pseudonormal-tests/results/pr2586-warp-cutoff-1e-5-4963`. Measurements therefore span different times and Warp revisions. These are comparisons to historical controls, with no confidence interval claimed. They are distinct from the earlier repeated CUDA-event/graph measurements on eight meshes, which found topology 1.21–1.75× faster than normal and 1.18–1.52× faster than parity on seven nontrivial cases; parity was slightly faster on the tetrahedron.

### Fresh paired normal/parity comparison

A separate benchmark at `7ff5eae4f` checks the surprising ordering of the two existing methods. It uses identical meshes and FP32 queries, public default parameters compiled into each kernel, warmed CUDA graphs, CUDA-event timing, and eight rounds in randomized/reversed method order. The primary mesh uses LBVH without winding storage. Across all **4,963 meshes**, summed per-mesh medians are **2.8934 s for normal** and **2.7706 s for one-ray parity**: normal takes **4.4% longer**, and parity wins on **3,619 meshes**. The median per-mesh ratio is **1.080**. An independent 128-mesh repeat preserves every winner.

The ranking depends on the workload. On the same stratified 128 meshes, normal uses **22.0% less aggregate time near the surface**, winning on 90 meshes, while bounding-box samples favor parity on 94. A fixed-shape cube sweep reaches **2.22× faster parity** for volume queries at 786,432 triangles, but **1.83× faster normal** near its surface. A fixed-triangle-count slab sweep also reverses the ranking as surface layout changes. Triangle count or mesh cleanliness alone does not determine the faster method. A matched 32-mesh control with 100,000 queries per mesh brings the aggregate close to a tie; BVH construction also changes some individual ratios substantially.

The [benchmark report](design/sign-normal-parity-benchmark.md) includes the [figure](design/sign-normal-parity-benchmark.svg), per-mesh data, methodology, repeatability, resolution and complexity sweeps, and batch/BVH controls. These fresh measurements supersede the historical normal/parity estimate for this protocol. They do **not** retime topology signing or refitting and must not be combined with the topology timing table above to calculate new speedups.

### Related-code audit and other checks

- Initial implementation: all 84 CPU/CUDA geometry tests passed across mesh queries, mesh operations, and triangle adjacency. Final array API: all 15 focused tests passed. Coverage includes face/edge/vertex selection, closed and boundary fans, thin and collapsed faces, strict query radii, missing adjacency, undefined normals, empty meshes, gradients, and captured refits with index and position edits.
- With the explicit topology-rebuild API, all 44 mesh/topology tests passed on CPU and CUDA, including graph replay and points assignment. The adjacency-preservation assertions fail when either automatic rebuild is restored. All 28 runtime-guide doctests passed.
- CPU/CUDA builds, both public API examples on both devices, and pre-commit checks passed. The earlier full documentation build completed with 1,238 warnings, including missing generated geometry stubs and unresolved references; it was not warning-free.
- Related APIs retain their existing behavior. Ordinary graph capture/replay works. APIC graph serialization explicitly rejects meshes with topology support.
- Performance measurements use focused benchmarks, not new ASV coverage. Hardware: NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb, 94 SMs, Linux x86-64, CUDA toolkit 12.9.1, driver 595.58. No performance claim is made for CPU or other GPU architectures.
- The topology full-corpus timing process held the machine-wide cooperative exclusive GPU lock. GPU process visibility is restricted in this MIG environment, so hardware-wide isolation cannot be established. CPU quota was four cores; throttling counters did not advance during that run. The fresh normal/parity study used the same lock; its report records CPU throttling separately.

## Costs and remaining limitations

Triangles must be consistently oriented and vertex- and edge-manifold, sharing indices at shared vertices. Closed, non-self-intersecting surfaces are required for inside/outside classification; open surfaces provide an oriented local side. Topology selection does not make the FP32 closest-point calculation exact, and the remaining finite sign failures have not all been individually diagnosed.

Position-only refits and points assignment reuse adjacency. The earlier construction benchmark rebuilt adjacency on every refit, corresponding to the current `refit(rebuild_topology=True)` path. On its 2.45-million-triangle mesh, retained adjacency is 29.4 MB; median build time increased from 4.211 to 5.379 ms and refit with rebuilding from 0.927 to 2.530 ms. These measurements do not time the new default refit path. Temporary adjacency-construction storage adds to the retained footprint when building or rebuilding topology. The full-corpus run's winding-enabled setup had unexplained outliers, up to 2.591 s per mesh; those are outside the query timing totals.

APIC serialization support, broader GPU performance validation, and diagnosis of residual FP32 failures remain outside this change. The measured improvement over parity is useful but does not establish a large speedup for every workload.

Implementation details and the focused benchmark commands are in [the design report](design/sign-normal-with-topology.md). Full-corpus CSVs, source hashes, environment records, and the matching runner are retained locally under `outputs/sign-normal-topology/full-timing-topology-only/`; those raw artifacts are Git-ignored and are not included in this branch.

## Checklist

- [x] Changes address the topology-based signing problem described above.
- [x] Tests cover changed behavior, error paths, and edge cases on CPU and CUDA.
- [ ] Performance has been validated on additional GPU architectures; measurements currently cover one Blackwell MIG device.
- [x] Public API documentation, examples, and a design report are included.
- [x] The user-facing change is recorded in `changelog/1836.added.md`.

Drafted by Codex.

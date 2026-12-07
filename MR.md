<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Add topology-based normal signing [GH-1836]

This is a temporary file for preparing and reviewing the merge request. It can be removed when the change is merged into `main`; preserve the relevant contents in the MR description.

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
def pseudonormal_test(
    points: wp.array[wp.vec3],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: wp.vec3,
    offset: wp.vec3,
) -> float: ...


@wp.func(inline=True)
def pseudonormal_test(
    points: wp.array[wp.vec3d],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: wp.vec3d,
    offset: wp.vec3d,
) -> wp.float64: ...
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

Keep vertex and triangle counts fixed. `mesh.indices` is read-only: edit its contents in place or construct a new mesh to use a different array. This keeps the original buffer alive without copying it or adding device memory. Index edits include reordering faces or corners. Assigning points does not replace the explicit topology rebuild required after index edits. Bounds and any winding-number data are refreshed regardless of `rebuild_topology`; meshes without topology support ignore the flag. Keep the mesh alive while its ID is in use.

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
    signs[0] = wp.geometry.pseudonormal_test(points, indices, triangle_neighbors, 0, bary, offset)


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

For FP64, pass `wp.array[wp.vec3d]` positions and `wp.vec3d` barycentrics and offset; the result is `wp.float64`. Normals, angles, accumulation, and the final dot product use that precision. All vector inputs must agree in precision. For example, inside a kernel whose arrays have those types:

```python
bary = wp.vec3d(0.5, 0.25, 0.25)
offset = wp.vec3d(0.0, 0.0, 1.0)
signs_double[0] = wp.geometry.pseudonormal_test(points_double, indices, triangle_neighbors, 0, bary, offset)
```

This overload takes a closest feature supplied by the caller. `wp.Mesh` and the native closest-point query remain FP32. Both overloads specialize the same inlined implementation at compile time.

The FP64 helper matches libigl FP64 on **all 49,630,000 original samples across 4,963 Thingi10K meshes**, with zero undefined results, using libigl's saved FP64 closest features. Both methods retain the same 62 disagreements with the winding reference beyond `1e-5 * bbox_diagonal` (73 without a cutoff). This comparison isolates the pseudonormal test; it does not add an FP64 BVH search.

FP32 before/after comparisons show identical normalized PTX instructions and unchanged register usage for both the full query (75 registers) and standalone helper (42). Across 32 full-query cases the median paired time change is +0.009%, and across 18 standalone cases it is +0.002%, consistent with no performance regression. See the [precision validation and performance report](design/pseudonormal-precision.md) for methodology, per-case data, and limitations.

### Implementation

- Build and retain adjacency with `wp.geometry.tri_tri_adjacency` at mesh construction; refresh it with `refit(rebuild_topology=True)` after in-place index changes. Ordinary refits and points assignment preserve adjacency. Retained adjacency costs 12 bytes per triangle.
- Carry the closest face, Cartesian point, and barycentric coordinates with exact feature zeros through the native BVH traversal. Accumulate only the incident faces of the selected face, edge, or vertex, without a geometric epsilon.
- Compute unit normals and vertex corner angles on demand in the pure, inlined Warp function `wp.geometry.pseudonormal_test(points, indices, triangle_neighbors, face, bary, offset)`. The native query invokes it as a statically known callable; it is also usable without a `Mesh`.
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

### Paired query timings across the complete corpus

All three methods are freshly measured on **4,963 Thingi10K meshes and 49.63 million query points per method**. These are real, closed manifold meshes with 4–2,451,710 triangles. Each mesh receives 10,000 uniformly sampled bounding-box volume queries with a search radius of twice its bounding-box diagonal. Each case uses the same topology-enabled mesh, LBVH, FP32 query points, radius, stream, and five output arrays. Twelve CUDA-event timing rounds use warmed graphs and randomized/reversed method order. Public query defaults are compiled into the kernels; winding storage is disabled. Mesh and adjacency construction, transfers, compilation, validation, and refitting are excluded. The following totals sum per-mesh timing medians:

| Method | Summed query time | Time / topology time |
| --- | --- | --- |
| `sign_normal` | 2.895165 s | 1.403× |
| `sign_parity` (one ray) | 2.772287 s | 1.344× |
| `sign_normal_with_topology` | 2.063143 s | 1.000× |

Topology is faster on **4,963/4,963 meshes versus normal** and **4,956/4,963 versus parity**, and fastest among all three on **4,956 meshes**. Median per-mesh speedups are **1.584×** and **1.447×**, respectively. These differ from ratios of summed times because the latter weight meshes by query cost.

The seven parity wins comprise six tetrahedra and a 452-triangle mesh with three connected components. The latter takes 7.5% longer with topology, a difference of 4.81 microseconds per 10,000-query batch.

**Query distribution reverses the normal/parity ordering on the same meshes.** A matched, stratified 128-mesh sample holds the mesh set, query kernels, 10,000-query batch size, and search radius fixed while changing query placement. Near-surface points are sampled by triangle area and offset to either side by `1e-4 * bbox_diagonal`:

| Query distribution | Normal time / parity time | Normal time / topology time | Parity time / topology time |
| --- | ---: | ---: | ---: |
| Bounding-box volume | 1.058× | 1.435× | 1.356× |
| Near surface | 0.776× | 1.627× | 2.097× |

Normal takes **5.8% more time than parity** for the volume queries, but **22.4% less time** near the surface. Topology is fastest on all 128 meshes under both distributions. These results establish distribution dependence without changing to synthetic geometry or Newton kernels.

The controlled cube, torus, and fixed-triangle-count slab sweeps also show dependence on resolution and surface layout. Topology's aggregate advantage persists in the 32-mesh controls with winding storage, 100,000-query batches, and SAH construction. The independent 128-mesh repeat preserves the topology/normal winner on 128 meshes and the topology/parity winner on 128.

Out of 49.63 million primary queries per method, invalid-result counts are **normal: 0; parity: 0; topology: 5**. The additional cohorts and controls contain 0 invalid results across the three primary methods. Restricting the primary aggregate to the 4,962 meshes with all queries valid gives topology speedups of 1.403× versus normal and 1.344× versus parity. All five primary invalid results occur on mesh 423825, matching the earlier robustness study's count for that mesh.

This campaign uses the final array-based query at `5c1b37879`, with benchmark-only changes. It supersedes the earlier topology comparison against cached controls and the two-method normal/parity study for this protocol. Historical measurements remain retained separately; they are not mixed into these totals. **Refit timings are not updated.**

The [benchmark report](design/sign-normal-parity-benchmark.md) includes the [six-panel figure](design/sign-normal-parity-benchmark.svg), per-mesh data, repeatability, validity, controlled sweeps, CPU counters, and reproduction commands.

### Newton call sites and kernel comparison

Newton at `45916101008ed9c39637c09f84c911bcfd506465` already selects parity for watertight runtime meshes and normal for open meshes. Normal also supports explicit normal-based SDF baking; the default bake uses parity or winding. Replacing normal with parity is generally not a valid optimization for its open-surface semantics.

The Newton experiments use four synthetic geometries—an open flat sheet, an open folded sheet, a closed cube, and a closed torus—at two resolutions, spanning 512–262,144 triangles. Contact batches contain 1,024 or 16,384 area-weighted surface samples offset to either side by `0.001 * bbox_diagonal`; mixed batches place half the samples at an offset of `0.004 * bbox_diagonal`. The initial search radius is `0.002 * bbox_diagonal`, with larger-radius retries where the Newton path provides recovery. Timings include the surrounding contact or sampling work in the measured Newton kernels. These controlled synthetic measurements are complemented by the actual-example study below.

Topology signing is fastest in all **104 Newton kernel cases**, repeated independently with the same result. For the open meshes where runtime normal is currently selected, aggregate speedups over normal are **1.38× for particle contacts**, **1.05× for the full-surface vertex pass**, and **1.43× for mesh distance/gradient sampling**. Parity takes 1.49×, 1.27×, and 1.61× as long as normal in those respective groups. Coarse SDF grid sampling restores parity's advantage over normal; topology remains faster than both.

The contact results agree with the matched Thingi10K near-surface experiment. A plausible mechanism is that distant queries admit more nearly equidistant candidate triangles into normal's tolerance-based accumulation, while successful parity queries still require a ray-intersection traversal. Newton's tighter initial radius, different geometry, and surrounding kernel work introduce additional effects that these measurements do not isolate. The two studies therefore support workload-dependent ordering; their aggregate speedups should not be treated as directly interchangeable.

These are kernel timings with controlled inputs, not whole-simulation speedups. Newton's geometric watertightness check does not guarantee the shared indexed connectivity required by topology signing, and integration must retain its open-boundary corrections. The [Newton report](design/newton-mesh-sign-benchmark.md) records call sites, closed-mesh controls, numerical differences, integration constraints, and the [208-row timing table](design/newton-mesh-sign-timings.csv). Newton patches are confined to a disposable benchmark checkout.

### Actual Newton examples and simulation checks

Six real examples were run with their original assets and with topology signing substituted. Runtime timings use identical saved baseline states; each variant also runs the full evolving simulation and its original checks. Times are GPU milliseconds, and speedups apply to the indicated work rather than the whole simulation.

| Example | Timed work | Before (ms) | Topology (ms) | Speedup | Simulation result |
| --- | --- | ---: | ---: | ---: | --- |
| Bear/cloth bags, parity baseline | Collision pass | 0.2093 | 0.1816 | 1.15× | Both pass 300 frames, including lifting all six bodies. |
| Bear/rigid container | Collision pass, control | 0.1497 | 0.1495 | ≈1.00× | Both pass 300 frames; actual trace uses triangle collisions, with no signed query calls. |
| Style3D avatar, normal baseline | Collision pass | 0.2500 | 0.1965 | 1.27× | Both pass 100 frames; 0.70 mm maximum final cloth-vertex displacement between variants in the matched repeat. |
| Mesh gripper, parity baseline | Collision pass | 0.1565 | 0.1539 | 1.02× | Both pass all 360 frames of gripping, lifting, and holding. |
| RJ45, winding baseline | Instrumented GPU SDF construction | 44.29 | 3.064 | 14.5× | Stability checks pass, but scripted insertion stops 4.22 mm earlier and changes latch deflection. **Unsuitable as a drop-in switch.** |
| Nut/bolt, winding/parity baseline | Instrumented GPU SDF construction | 2098.9 | 163.35 | 12.9× | Built-in checks pass, but sampled mesh penetration increases from under 0.01 mm to 0.90 mm at 120 frames; excess penetration persists at 240 frames. **Unsuitable as a drop-in switch.** |
| Bolt only, nut retains winding | Bolt GPU SDF construction | 105.2 | 66.74 | 1.58× | Original collision-edge filtering retained; nonfinite state by frame 160. **Unsuitable as a drop-in switch.** |
| Welded bolt only, nut retains winding | Bolt GPU SDF construction | 104.9 | 68.08 | 1.54× | Both pass 120/240 frames; sampled penetration stays below 0.008 mm and final body positions differ by at most 0.041 mm. |

The actual particle-contact kernels improve by **1.87× for bear/cloth** and **1.35× for Style3D**; surrounding collision and solver work dilute those gains. Style3D's whole step remains about 49 ms in both variants. Warm `Mesh.build_sdf()` wall times improve less than the GPU kernel sums: roughly 58.4→16.0 ms for RJ45 and 2458→417 ms for nut/bolt.

The earlier substitutions on all SDF meshes select Newton's normal-bake edge policy as well as topology signing. Imported shading seams leave tens of thousands of indexed boundary edges on the nut/bolt, even though the bolt passes Newton's geometric watertightness check. Those earlier comparisons use the imported geometry without repair. These results support an opt-in change for suitable indexed meshes, not replacing Newton's default policy for arbitrary imported assets. Style3D's tested trajectory passes, but its avatar also has inconsistent edge orientations, so that result does not certify all queries on the asset.

The bolt-only follow-up keeps the nut on winding and leaves runtime queries unchanged. It fails with both the original solid-SDF edge filtering and Newton's normal-SDF edge policy; both fresh baselines pass 120/240 frames with sampled penetration below 0.003 mm. The imported bolt has 26,892 indexed boundary edges, so automatic selection of parity is insufficient to establish eligibility for topology signing. Its faster bake saves about 38.5 ms; with the unchanged nut taking about 1,950 ms, this would reduce combined GPU bake cost by only about 1.9% at fixed nut cost. Measured combined differences are comparable to run-to-run variation in that unchanged winding bake. The [follow-up report](design/newton-example-sign-benchmark.md#bolt-only-follow-up) and [timings](design/newton-bolt-only-sign-timings.csv) record the failed runs and both edge policies.

Welding only the bolt's exactly coincident vertices fixes the observed instability in the tested configuration. The [welded follow-up](design/newton-example-sign-benchmark.md#welded-bolt-original-policies-retained) preserves every triangle coordinate and order, the nut's original geometry/winding bake, runtime queries, and original solid-SDF edge filtering. Both 120/240-frame runs pass, with sampled penetration below 0.008 mm and final body positions within 0.041 mm of their baselines. Bolt baking improves by 1.54× on the GPU and 1.17× in wall time (293.0→250.1 ms), with an additional one-time CPU welding cost of about 11.7 ms. The unchanged nut dominates preparation, so the combined GPU bake saving is only about 1.8% at fixed nut cost; this does not establish a whole-demo speedup.

Separate matched-state checks show the welded variant's physics graph taking 1.3–5.1% more time; an instrumented evolving run measures a 1.8% increase. These additional 240-frame runs pass the original checks, but the small possible runtime cost remains a qualification on the bake-time improvement.

The [full-example report](design/newton-example-sign-benchmark.md) includes the [individual timing data](design/newton-example-sign-timings.csv), pinned assets, repeated-run methodology, scripted insertion, penetration checks, and reproduction commands. Both variants run the example's actual stepping/rendering methods with a null viewer. Performance runs hold the exclusive cooperative GPU lock; GPU process visibility is restricted by MIG, and some CPU throttling was observed. No production Newton files are changed.

### Related-code audit and other checks

- Initial implementation: all 84 CPU/CUDA geometry tests passed across mesh queries, mesh operations, and triangle adjacency. Final array API: all 15 focused tests passed. Coverage includes face/edge/vertex selection, closed and boundary fans, thin and collapsed faces, strict query radii, missing adjacency, undefined normals, empty meshes, gradients, and captured refits with index and position edits.
- With the explicit topology-rebuild API, all 44 mesh/topology tests passed on CPU and CUDA, including graph replay and points assignment. The adjacency-preservation assertions fail when either automatic rebuild is restored. All 28 runtime-guide doctests passed.
- CPU/CUDA builds, both public API examples on both devices, and pre-commit checks passed. The earlier full documentation build completed with 1,238 warnings, including missing generated geometry stubs and unresolved references; it was not warning-free.
- Ordinary graph capture/replay works. APIC graph serialization preserves triangle adjacency and supports topology queries after loading on CPU and CUDA. Format 21 adds adjacency; the reader also accepts format 20 meshes without adjacency. Graphs containing mesh refits or points/velocities assignments remain limited to in-process replay; saving now rejects these operations on CUDA as well as CPU instead of omitting the CUDA updates.
- APIC validation covers fresh-process topology replay on CPU/CUDA, previous-format loading, malformed adjacency, in-process refit replay with APIC enabled, and mesh-update rejection. The mesh, topology, APIC, and in-memory-loader suites pass across 358 distinct tests (one skipped); all 28 runtime-guide doctests pass. The new save/load regression fails at the former adjacency rejection, and the CUDA update-rejection regressions fail without the recording guards.
- Performance measurements use focused benchmarks, not new ASV coverage. Hardware: NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb, 94 SMs, Linux x86-64, CUDA toolkit 12.9.1, driver 595.58. No performance claim is made for CPU or other GPU architectures.
- Each timing batch held the machine-wide cooperative exclusive GPU lock. GPU process visibility is restricted in this MIG environment, so hardware-wide isolation cannot be established. CPU quota and throttling are recorded in the benchmark report.

### Review-fix validation

The edge classifier now treats a nonpositive barycentric coordinate consistently when counting and selecting the closest feature. This fixes small negative roundoff such as `(0.5, -1e-9, 0.5)` without adding an epsilon. Regression coverage exercises all three edges in FP32 and FP64. Both that regression and the read-only `Mesh.indices` regression failed before their fixes; the 48 mesh/topology tests pass on CPU and CUDA.

Against commit `8625ebaf6`, full-query results are unchanged on all 4,963 retained Thingi10K meshes and 49,630,000 query points, including the existing five invalid results and 84 failures after the `1e-5 * bbox_diagonal` cutoff. The FP64 helper also remains unchanged and agrees with every retained libigl FP64 sign using shared closest features, with no undefined results.

Paired CUDA-event measurements use the same old/new inputs in one process, warmup and calibrated CUDA graphs, and 12 balanced rounds per case:

| Workload | Cases | Median paired time change | Per-case range |
| --- | ---: | ---: | ---: |
| Retained 128-mesh cohort, 10,000 uniform points | 128 | +0.001% | −0.156% to +0.122% |
| Same cohort, 10,000 near-surface points | 128 | +0.012% | −0.156% to +0.155% |
| Cube/torus proximity queries, 1,024/16,384 points | 24 | −0.022% | −0.099% to +0.048% |
| Standalone FP32 helper, face/edge/vertex features | 18 | +0.055% | −0.143% to +0.194% |
| Standalone FP64 helper, face/edge/vertex features | 18 | +0.001% | −1.241% to +0.286% |

These changes show no material performance regression. Full-query register/local-memory usage remains 75 registers / 128 bytes; standalone FP32 remains 42 / 0, and FP64 remains 66 / 0. The proximity cases use the query directly, not complete Newton kernels. All timing batches held the exclusive cooperative GPU lock; process visibility remains restricted by MIG. CPU quota was four cores and throttling counters did not advance. Reproduction scripts, source snapshots, per-case timings, and the aggregate `summary.json` are retained under `outputs/sign-normal-topology/review-fixes/`.

## Costs and remaining limitations

Triangles must be consistently oriented and vertex- and edge-manifold, sharing indices at shared vertices. Closed, non-self-intersecting surfaces are required for inside/outside classification; open surfaces provide an oriented local side. Topology selection does not make the FP32 closest-point calculation exact. Sliver triangles can cause cancellation in closest-feature selection and return incorrect signs even on otherwise valid closed meshes; matching libigl's FP32 behavior does not guarantee correct signs for these cases. The remaining finite sign failures have not all been individually diagnosed.

Position-only refits and points assignment reuse adjacency. The earlier construction benchmark rebuilt adjacency on every refit, corresponding to the current `refit(rebuild_topology=True)` path. On its 2.45-million-triangle mesh, retained adjacency is 29.4 MB; median build time increased from 4.211 to 5.379 ms and refit with rebuilding from 0.927 to 2.530 ms. These measurements do not time the new default refit path. Temporary adjacency-construction storage adds to the retained footprint when building or rebuilding topology. The full-corpus run's winding-enabled setup had unexplained outliers, up to 2.591 s per mesh; those are outside the query timing totals.

Serialized topology meshes store the additional 12 bytes per triangle of adjacency and require a format-21-capable loader. Serialization of mesh updates, broader GPU performance validation, and diagnosis of residual FP32 failures remain outside this change. The measured improvement over parity is useful but does not establish a large speedup for every workload.

Implementation details and the focused benchmark commands are in [the design report](design/sign-normal-with-topology.md). The current paired timing campaign is retained locally under `outputs/sign-normal-topology/sign-comparison-three/`; historical topology timings remain under `outputs/sign-normal-topology/full-timing-topology-only/`. Raw artifacts are Git-ignored; the paired per-mesh and sweep CSV summaries are included in the branch.

## Checklist

- [x] Changes address the topology-based signing problem described above.
- [x] Tests cover changed behavior, error paths, and edge cases on CPU and CUDA.
- [ ] Performance has been validated on additional GPU architectures; measurements currently cover one Blackwell MIG device.
- [x] Public API documentation, examples, and a design report are included.
- [x] The user-facing change is recorded in `changelog/1836.added.md`.

Drafted by Codex.

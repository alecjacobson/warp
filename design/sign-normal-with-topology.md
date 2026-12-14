# Signed closest-point queries using topology

**Status**: Implemented

**Issue**: [GH-1836](https://github.com/NVIDIA/warp/issues/1836)

## Motivation

`wp.mesh_query_point_sign_normal()` sums the normals of every face whose distance is within a tolerance of the closest distance. Faces that do not meet at the closest point can fall inside that tolerance, and the sum then gives the wrong sign, even for a clean tetrahedron. The pseudonormal test of Bærentzen and Aanæs needs only the faces incident to the closest face, edge, or vertex. Selecting them through mesh connectivity removes the tolerance.

## Design

### Approach

- **Opt-in.** `wp.Mesh(..., support_sign_normal_with_topology=True)` builds triangle adjacency with `wp.geometry.tri_tri_adjacency()`. `wp.geometry.mesh_query_point_sign_normal_with_topology(id, point, max_dist)` returns the existing `MeshQueryPoint`. Existing constructors and sign queries keep their behavior.
- **Adjacency.** The mesh owns a flat array of three `int32` neighbors per triangle (12 bytes per triangle), which the native descriptor borrows like points and indices. Indices must describe a consistently oriented, vertex- and edge-manifold mesh. Coincident vertices with different indices are not welded, and these preconditions are not validated.
- **Refit.** `Mesh.refit()` keeps adjacency, which is all a position update needs. After in-place index edits, `refit(rebuild_topology=True)` rebuilds adjacency into the same allocation, so captured graphs keep reading it. `Mesh.indices` is read-only because the native mesh and the rebuild both read the original buffer.
- **Closest feature.** The BVH traversal keeps the closest face together with the feature that the triangle region test reports for it, a `wp.geometry.TriangleFeature` value, so the feature is never reconstructed from rounded coordinates. The offset to the query point is formed from differences to the face's first vertex, which keeps the distance and the sign independent of where the mesh sits. Triangles with zero computed area are skipped. There is no sliver threshold.
- **Pseudonormal test.** `wp.geometry.pseudonormal_sign(points, indices, triangle_neighbors, face, feature, offset)` is a Warp function that also works without a `Mesh`. It uses the face normal for a face, the sum of the two unit normals for an edge, and the corner-angle-weighted sum over the fan for a vertex, walking both ways from a boundary. Angles use `atan2(length(cross(a, b)), dot(a, b))`, which has no domain error. A zero or nonfinite pseudonormal yields NaN, which the mesh query returns as the sign together with the closest point. Overloads cover `vec3`/`float32` and `vec3d`/`float64`. `wp.Mesh` queries stay single precision, so the double-precision overload needs a closest feature supplied by the caller.
- **Native boundary.** The public wrapper passes `pseudonormal_sign` to a hidden native query template as a statically known callable. This needs no code-generation change, function pointer, or extra launch. The wrapper binds the function to a local first, which is what puts its source into the module hash.
- **Autodiff.** The adjoint propagates the barycentric coordinates' derivatives with respect to the query point through the existing closest-triangle adjoint. The sign and the feature selection are discrete.
- **API capture.** Format 21 adds an optional adjacency region to the mesh record. Earlier formats must be recaptured: their saved kernels were compiled against the previous `Mesh` layout, and development builds on either side of this change share a version string. Mesh refits and assignments to mesh points or velocities inside a graph remain replay-only, and saving rejects them on CPU and CUDA.

### Alternatives Considered

- **Tuning the tolerance of the existing query.** A parameter sweep in [pseudonormal-tests](https://github.com/alecjacobson/pseudonormal-tests) left about 70% of its failures at the best setting.
- **Caching edge and vertex normals.** They would need recomputing on every refit. Normals are computed at query time instead, so a deformed mesh needs only the BVH refit.

## Validation

Measured on an NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb slice with CUDA 12.9.1, on 4,963 solid, manifold Thingi10K meshes with 10,000 query points each (49.63 million samples). The reports, per-mesh data, and scripts are kept with the development branch at [alecjacobson/warp@0fa1baec9](https://github.com/alecjacobson/warp/tree/0fa1baec9506951b3cc2c7016264969697ffbd10/design).

Signs are compared with a winding-number reference after rounding inputs once to single precision, excluding samples closer to the surface than `1e-5` of the bounding-box diagonal:

| Method | Wrong finite signs | Undefined normals | Total |
| --- | ---: | ---: | ---: |
| Existing `sign_normal` | 12,016 | not reported separately | 12,016 |
| libigl, single precision, with closest-feature transport | 73 | 90 | 163 |
| `sign_normal_with_topology` | 79 | 5 | 84 |

The 84 failures span 19 meshes, and 63 of them are samples the existing query classifies correctly. The double-precision `pseudonormal_sign` agrees with libigl in double precision on every sample when both are given the same closest features.

Query time, summed over per-mesh medians of 12 CUDA-event rounds, with uniformly sampled bounding-box queries:

| Method | Summed query time | Relative to topology |
| --- | ---: | ---: |
| `sign_normal` | 2.895 s | 1.403 |
| `sign_parity` (one ray) | 2.772 s | 1.344 |
| `sign_normal_with_topology` | 2.063 s | 1.000 |

Topology signing is faster than normal signing on all 4,963 meshes and faster than parity on 4,956. On a 2.45-million-triangle mesh, adjacency adds 29.4 MB, construction goes from 4.21 ms to 5.38 ms, and a refit that rebuilds adjacency takes 2.53 ms against 0.93 ms without. These are timings of one device and say nothing about CPU performance.

## Limitations

Single-precision closest-feature selection is not exact. Sliver triangles can cancel in the region test and select the wrong feature, so signs can be wrong even on a valid closed mesh. Open surfaces give the local oriented side only. Inside/outside classification needs a closed surface without self-intersections.

## Testing Strategy

`warp/tests/geometry/test_mesh_query_point_topology.py` runs on CPU and CUDA. It covers a point that the existing query signs wrongly, face, edge and vertex regions, closed and boundary fans, both precisions, position and index edits with captured refits, thin and collapsed triangles, strict radii, missing adjacency, undefined normals, empty meshes, gradients, and kernel-cache invalidation when only the pseudonormal function changes. `warp/tests/test_apic_mesh.py` covers saving and loading topology meshes, the previous record format, and malformed adjacency regions.

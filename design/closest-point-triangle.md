# Point–triangle closest point and feature classification

**Status**: In Progress

**Issue**: [GH-2150](https://github.com/NVIDIA/warp/issues/2150)

## Motivation

Newton's mesh contacts use a pure Warp point–triangle query that returns both
barycentrics and a vertex/edge/face identifier. Warp's native mesh-query helper
returns two barycentric weights, but is not a standalone public Warp function.
A public pure Warp query should provide the same useful information, support
both precisions and automatic differentiation, and improve behavior on thin,
collapsed, very small, and very large triangles.

## Design

`closest_point_point_tri(p, v0, v1, v2)` returns `(bary, distance_squared)`.
The name, argument order, and parameter names follow `closest_point_seg_tri` and
`intersect_seg_tri`. `tri_feature(bary)` returns the `TriangleFeature` of the
point that barycentric coordinates name. `TriangleFeature` is an `IntEnum` with
vertices `VERTEX_0`, `VERTEX_1`, and `VERTEX_2` numbered 0–2, edges `EDGE_01`,
`EDGE_02`, and `EDGE_12` numbered 3–5, and `FACE` numbered 6. These values match
Newton's feature constants, which name the vertices A, B, and C. `INVALID`,
numbered -1, is the result for coordinates with no positive weight.

The feature is not a third return value because the coordinates already carry
it. Every region writes an exact zero for each vertex it does not involve, and
`tri_feature` only reads that pattern. One function therefore serves both
`closest_point_point_tri` and `closest_point_seg_tri`. In exchange, the
coordinates must reach `tri_feature` unchanged: rebuilding a weight from the
other two, or narrowing the scalar type, can change the pattern. Inferring a
feature from the native helper's two weights goes wrong in exactly this way.

The feature names the relative interior of the returned barycentric support.
Exactly zero weights identify the lower-dimensional features; there is no
geometric tolerance that erases small positive weights. Degenerate triangles
can have several representations of the same point. Their selected feature
is deterministic for a fixed input order, not invariant under vertex
permutations. A shared vertex ID/topological adjacency model is irrelevant to
this one-triangle query.

Well-shaped triangles use the established dot-product region determinants.
On slivers, cross-product region tests avoid subtracting nearly equal Gram
products. The vertex B, vertex C and edge BC tests project directly onto BC
instead of differencing the AB and AC projections, which cancel when BC is
short. The shape threshold selects arithmetic; it never discards a feature. Fixed
power-of-two scaling reduces underflow/overflow without introducing rounding
from arbitrary normalization. The face projection is tested before endpoint
regions, so underflow in endpoint dot products does not misclassify a face
interior on a very thin triangle. On slivers, a dot projection recovers the
coordinate along the longer edge to avoid inconsistent independently rounded
area weights. Region selection produces unnormalized nonnegative weights;
all regions share a single reciprocal. The largest final weight is recovered
by partition of unity, preserving small weights and exact boundary zeros.
A positive weight that the shared reciprocal would underflow to zero is kept at
the smallest positive value, so normalization cannot erase part of the selected
feature. Weights are rebuilt as whole vectors or scalars rather than assigned by
component: with Warp's default in-place component assignment, the adjoint is
wrong when the assigned value reads the same vector.

Gradients follow the selected continuous branch. Integer features, transitions,
and nonunique minima do not have unique geometric derivatives. Representability
of intermediate calculations still matters; this is not an exact-predicate API.

## Validation

The unit tests enumerate convex-hull active sets using exact rational arithmetic
on the *quantized* input floats, independently of the region-test implementation.
They check witnesses, distances, nonnegative barycentrics, partition of unity,
feature consistency, and the exact feature for nondegenerate inputs. Fixtures
cover all features, permutations, coplanarity, one-ULP boundary offsets, exact
oblique edge projections, degenerate triangles, scales from 1e-15 to 1e15,
rotated slivers, translation, finite-difference gradients in all seven regions
(with each weight in turn recomputed by partition of unity, and on a sliver),
and the squared-distance envelope gradient at multiple scales on CPU and CUDA.
Further tests cover an edge weight that normalization would underflow,
`tri_feature` on every support and on coordinates with no positive weight, and
`tri_feature` applied to `closest_point_seg_tri` results.

`asv/benchmarks/closest_point_tri.py` compares against the actual native
`wp::closest_point_to_triangle` header and a verbatim copy of Newton's helper
at `f39d8199f18d5117f9dd8073c1eb71c9a196f020`. The Newton helper is unchanged at
`a1903cdc48f349d0de7d5e19f1838e736c4d1cf3`. Timings use GPU events captured inside the graph to exclude host scheduling
gaps. Record cgroup CPU quota and throttling before and after each run. Use
exclusive GPU admission and inspect activity inside the lock before measurement.
Timings exclude compilation, transfers, and BVH traversal; all implementations write the same outputs. Native feature
IDs are inferred from its returned weights, since it does not provide one, and
are reported as `inferred_feature_mismatches`.
This inference can expose rounding in the reconstructed third weight and must
not be described as a native feature-ID API failure.

The benchmark can omit feature output to verify that native timing does not
benefit the new query by imposing extra classification work. No timing assertions
are used in unit tests. Accuracy is reported separately for each implementation
against the rational oracle, including nonfinite results and feature mismatches.

## Performance status

The strict goal of being at least as fast on every workload remains open.
In the first measurement, on an RTX PRO 6000 Blackwell MIG 1g.24gb slice, the
three-run medians at 262,144 float32 queries were approximately at parity on
ordinary workloads, but thin triangles took about 4.2% longer than Newton and
degenerate triangles about 2.9% longer. Thin-triangle feature classification and
extreme-scale behavior improve substantially. At 1,048,576 queries all measured
workloads were within 0.15% of both references. These are machine-specific
observations, not performance guarantees.

The [measurement report and raw results](https://github.com/alecjacobson/warp/blob/alecjacobson/closest-points-reports/reports/closest-points/point-triangle.md)
of that first measurement live on the separate reports branch, keeping
measurement artifacts out of this feature branch. The report also documents
residual classification errors for inputs within rounding distance of a
boundary; this API is not an exact predicate.

A later run measured the query after the gradient and short-edge fixes, the
move of the feature into `tri_feature`, and the weight floor, on a MIG 2g.48gb
slice of the same GPU model. Ordinary workloads stayed within about 2% of
Newton in either direction. Thin triangles took about 5.5% longer than Newton
and degenerate triangles about 4.5% longer. Accuracy and feature counts against
the rational oracle were unchanged from the first measurement.

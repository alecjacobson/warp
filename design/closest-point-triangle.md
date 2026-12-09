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

`closest_point_point_tri(p, v0, v1, v2)` returns
`(bary, distance_squared, feature)`. The name, argument order, and parameter
names follow `closest_point_seg_tri` and `intersect_seg_tri`. `bary` holds the
barycentric weights of `v1` and `v2`, so the closest point is
`v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))`. `feature` is a
`TriangleFeature`, an `IntEnum` with vertices `VERTEX_0`, `VERTEX_1`, and
`VERTEX_2` numbered 0–2, edges `EDGE_01`, `EDGE_02`, and `EDGE_12` numbered 3–5,
and `FACE` numbered 6. These values match Newton's feature constants, which name
the vertices A, B, and C.

The feature is a return value because every region of the query knows which
feature it is, and the coordinates cannot be relied on to carry it. An earlier
revision returned three weights and read the feature from their exact zeros
with a separate `tri_feature(bary)`. That encoding had to be protected: a floor
kept a positive weight from underflowing to zero, the largest weight was rebuilt
by partition of unity so that no small weight was erased, and the coordinates
had to reach `tri_feature` unchanged. Inferring a feature from the native
helper's two weights goes wrong in exactly this way. Returning the feature
removes the floor, the rebuilt weight and the contract. Two weights are returned
because they are the two the squared distance already needs. The third,
`1 - bary[0] - bary[1]`, can round to zero or just below it and must not be used
to infer the feature.

The feature names the region the query selected. Only three positive area
weights are the open face; a point exactly on its boundary is assigned to the
vertex or edge region that holds it, so boundary points get the
lower-dimensional feature without a geometric tolerance. A weight of `v1` or
`v2` is exactly zero where the feature does not involve that vertex. The
converse does not hold: a weight of the returned feature can round to zero.
Degenerate triangles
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
from arbitrary normalization. Its thresholds follow the exponent range of the
precision: triangles outside 1e-4 to 1e4 are rescaled in float32, and outside
1e-32 to 1e32 in float64. A small triangle is scaled up only while its products
with the query point's offsets are small as well, because a far query point
makes those products large on its own and scaling them up would overflow. The
face projection is tested before endpoint
regions, so underflow in endpoint dot products does not misclassify a face
interior on a very thin triangle. On slivers, a dot projection recovers the
coordinate along the longer edge to avoid inconsistent independently rounded
area weights. Region selection produces unnormalized nonnegative weights and
the feature; all regions share a single reciprocal, applied to the two returned
weights. If rounding leaves a point outside the face and outside every vertex
and edge region, the query keeps the nonnegative part of the area weights and
reads the feature from their support. Weights are rebuilt as whole vectors
rather than assigned by component: Warp's gradients are valid only if each
component of a local vector is assigned once.

Gradients follow the selected continuous branch. Integer features, transitions,
and nonunique minima do not have unique geometric derivatives. Representability
of intermediate calculations still matters; this is not an exact-predicate API.

One limit is known and documented in the docstring. A query point farther than
about 1e7 triangle sizes in float32 has offsets to the three vertices that agree
to within rounding, so the area weights are differences of nearly equal
products. On CPU those differences were exactly zero in every case tried, and
the vertex and edge tests then decide correctly. On CUDA they keep a rounding
residue with a common sign, and the query returns the face with equal weights
for 0.2% of random queries at 1e7 triangle sizes, 25% at 1e8, and half from
1e10 on, whatever the triangle's size. A fused multiply-add in the compiled area
weights would explain the difference between the devices; that was not
verified. The squared distance is unaffected. Testing the vertex regions before
the face would avoid the wrong feature, at the cost of the ordering described
above, and is left as future work. The float64 limit was not measured.

## Validation

`warp/tests/geometry/test_closest.py` tests the three closest-point queries
against one oracle, which enumerates convex-hull active sets using exact
rational arithmetic on the *quantized* input floats, independently of the
region-test implementation. Every case checks the squared distance, the
witnesses, weights that are nonnegative with a sum of at most one, exact zeros
for the vertices a feature excludes, and, where the closest pair is unique, the
exact feature. For this query the cases are a point in each of the seven
regions with every vertex order, degenerate and thin triangles, exact boundary
points, a short-edge sliver, random and grid-aligned inputs, and scales on both
sides of each precision's rescaling thresholds (1e-15 and 1e15 in float32,
1e-90 and 1e90 in float64). A small triangle with a far query point must give
exactly the result of the same shape enlarged by a power of two. Gradients are
compared with finite differences by `wp.autograd.gradcheck` in all seven
regions and on a sliver. The tests run on CPU and CUDA.

`asv/benchmarks/closest_points.py` tracks the three closest-point queries for
regressions on CUDA. It times only the Warp functions, in a kernel that repeats
the query in each thread so that arithmetic dominates the sample.

The comparison with other implementations is a standalone script on the reports
branch, [`closest_point_tri.py`](https://github.com/alecjacobson/warp/blob/alecjacobson/closest-points-reports/reports/closest-points/benchmarks/closest_point_tri.py).
It compares against the actual native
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

The script can omit feature output to verify that native timing does not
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

Returning the feature with two weights removed the weight floor and the rebuilt
third weight. On an RTX PRO 6000 Blackwell MIG 1g.24gb slice with NVRTC 13.2, a
kernel that repeats the query 64 times per thread, so that arithmetic dominates,
takes 10% to 16% less time than the previous revision when the feature is used
and 9% to 12% less when it is ignored. In the benchmark above, at 262,144
queries that store three weights, the squared distance and the feature, launch
overhead and memory traffic dominate and the change is worth 1% to 2%. In those
runs thin triangles take about 5.3% longer than Newton (7.6% for the previous
revision) and degenerate triangles about 4.9% (6.5%); the other workloads take
0.6% to 3.1% longer. Feature counts against the rational oracle are unchanged,
and witness and distance errors stay at rounding level.

The two returned weights also give the cheapest reconstruction of the closest
point. Written as `v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))`, it shares
its edge vectors and both products with the query's own squared distance, and
in the repeated-query kernel it adds at most 1.5% to the query. The same sum
without the parentheses takes 0.7% to 1.0% longer. The weighted sum of the three
vertices takes 4.4% to 5.8% longer, even with a third weight returned by the
query, which is why the query returns two weights and the docstrings give the
grouped form.

# Closest pairs for segments and triangles

**Status**: Implemented in Warp; Newton integration is downstream work

**Issue**: [GH-2360](https://github.com/NVIDIA/warp/issues/2360)

## Motivation

Follow-up to [NVIDIA/warp#2150](https://github.com/NVIDIA/warp/issues/2150), tracked
on the fork in [#25](https://github.com/alecjacobson/warp/issues/25), under the
[suite roadmap](https://github.com/alecjacobson/warp/issues/24).

Newton currently minimizes its capsule SDF over a soft triangle using up to 12
Frank–Wolfe steps, each with a 12-step golden-section line search. Soft edges use
golden-section search directly. For a capsule with axis segment S and radius r,
`min(phi(x), x in T) = distance(T,S)-r`: an analytic closest-pair query computes
the same objective, including negative distances, without iterative search.

This is Newton's opt-in full-surface rigid–soft SolverVBD path. Its separate
rigid mesh/heightfield GJK/MPR contact path has different manifold and penetration
semantics. A closest pair is not a replacement for all contact manifolds or a
minimum translation distance.

## Design

Two pure Warp, inline, float32/float64 functions:

- `closest_point_seg_seg(p0,p1,q0,q1)` returns
  `(s,t,distance_squared,p_feature,q_feature)`.
- `closest_point_seg_tri(p0,p1,v0,v1,v2)` returns
  `(t,bary,distance_squared,seg_feature,tri_feature)`.

Names, argument order, and parameter names follow `intersect_seg_tri` and the
singular `wp.closest_point_edge_edge`.

The parameters reconstruct witnesses without adding redundant coordinate outputs.
`bary` holds the barycentric weights of `v1` and `v2`, so the triangle witness is
`v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))`. The docstrings recommend
that grouping: in a kernel that repeats the triangle–segment query in each
thread it takes 0.2% to 0.6% less time than the ungrouped sum and 0.6% to 1.3%
less than a weighted sum of the three vertices.
The parameters and weights remain differentiable for consumers that need more
than distance.

Each query also returns the feature that holds each witness. A `SegmentFeature`
(start, end, or open segment) is read from the parameter, which the clamps set
to exactly zero or one at an endpoint. A `TriangleFeature` (vertex, open edge,
or open face) is selected along with the winning triangle edge; a plane
projection exactly on the triangle boundary gets the lower-dimensional feature.
The features are return values because the third triangle weight,
`1 - bary[0] - bary[1]`, need not be exactly zero on the edge opposite `v0`, so
the weights alone do not name the feature. The point–triangle design note
describes the earlier encoding in the zeros of three weights and why it was
dropped. A caller that ignores the features does not pay for them: the functions
are inlined and the unused computation is removed, and a kernel that repeats
either query in each thread then takes the same time as before the features
were added. No
intersection plane tolerance or absolute segment-length cutoff is used. Exactly
collapsed segments are points; zero-area triangles reduce to their edges.
Deterministic ties follow input order, so permutations need not preserve the
chosen witness at a nonunique minimum.

The segment query uses constrained line parameters with endpoint correction.
Its line determinant is the squared cross-product norm, avoiding cancellation
in `dot(u,u)*dot(v,v)-dot(u,v)**2` for almost parallel lines. Its residual is formed
in a translated frame to avoid subtracting reconstructed world-space witnesses.
The cross products are fourth order in the input lengths, and
`closest_point_seg_seg` leaves them unscaled in both precisions. In float32 this
limits it to segment lengths from about 1e-10 to 1e9, the range of
`wp.closest_point_edge_edge`. Dividing the second direction by its length first
would widen that to about 1e-19 through 1e18 without changing the line parameter,
but it adds a quarter to a third to the arithmetic of a general query, depending
on the CUDA compiler version, so it was rejected. A long first segment with a
short second one needs no scaling, since the product of their lengths stays
representable.

The triangle query first minimizes distance from the segment to the triangle's
supporting plane. If that point's projection is inside the triangle, it attains
the global plane-distance lower bound. Otherwise a closest pair exists on a
triangle edge, so three segment–segment queries suffice. To see this, an interior
face optimum permits movement in both tangent directions, forcing a normal
residual; optimization along the segment then either minimizes plane distance
or reaches a triangle boundary. This also covers parallel and coplanar inputs:
if the selected endpoint projection is outside but another portion projects
inside, it must cross the triangle boundary. Explicitly testing the plane case
is essential: triangle boundary tests alone miss interior piercing.

The squared normal and the barycentric numerators of the plane case are fourth
order in the input lengths as well, and `closest_point_seg_tri` leaves them
unscaled in both precisions. Its float32 range is therefore the segment query's:
segment and triangle edge lengths from about 1e-10 to 1e9. Outside that range the
products underflow or overflow and the query can lose a valid interior, for
example by returning a positive distance for a segment that pierces the
triangle. Dividing the normal by the larger squared edge length and the segment
direction by its length would widen the range to about 1e-18 through 1e18. The
two scalings do not improve accuracy inside the narrower range and together add
11% to 15% to the arithmetic of a query (about 7% for the direction and 4% for
the normal), so they were rejected. Dividing the direction by its largest component
avoids the square root but recovers only about 2%. Inputs outside the float32
range need the float64 overload. An earlier
[normalization review](https://github.com/alecjacobson/warp/blob/alecjacobson/closest-points-reports/reports/closest-points/normalization-review.md)
adopted the normal scaling from a capsule kernel whose time was mostly launch
overhead; the costs above come from a kernel that repeats the query in each
thread.

The three edge queries share the segment's squared length, which is formed
once. The three edge results are not ranked by squared distance alone. An edge whose
closest point is a triangle vertex is never strictly closer than the other edge
through that vertex, but next to a vertex the two rounded squared distances agree
to within rounding and can order either way. Those pairs are decided by the rule
instead. The selected pair is unchanged in exact arithmetic, and the returned
triangle feature then names the open edge, not the vertex, when the closest
point lies next to a vertex. An edge point within one unit in the last place of
the edge's end vertex still rounds to that vertex.

These are floating-point algorithms, not exact arithmetic. Inputs and
intermediates must fit the precision. Extreme dynamic ranges and ill-conditioned
coordinates may still need rescaling or higher precision. No universal
geometric-error bound is advertised.

### Derivatives

Warp differentiates the selected branch. Finite-difference tests cover distance
and parameter outputs away from feature transitions, including triangle-interior,
edge, and piercing cases. Derivatives at ties are not unique. Unlike the native
edge–edge adjoint, this implementation does not damp near-parallel parameter
derivatives; they can be large because the underlying problem is ill-conditioned.
Consumers must not silently assume identical gradient regularization.
Forward and reverse computations have different intermediate ranges: finite
forward values at extreme scales do not imply finite gradients. Scale-covariance
tests cover parameter and squared-distance gradients from 1e-6 to 1e6 on smooth
fixtures; the forward scale tests cover 1e-9 and 1e8 for both queries. Neither
is a universal error or representability guarantee.

### Capsule adapter

For Newton's local Z-axis capsule, use endpoints `(0,0,±half_height)`. Reconstruct
the soft witness and retain Newton's existing SDF/gradient evaluation, contact
margin, radius, and projection convention. The benchmark does exactly this so
the minimizing-point search is the only algorithmic substitution. An axis hit
has distance `-radius` but no unique normal. The benchmark preserves Newton's
fallback; choosing better deep-penetration normals is separate integration work.

## Source audit

The audit searched Python/C++/CUDA source for closest/distance functions and
segment/edge/triangle combinations, then inspected candidates. Absence below
means no equivalent direct pair query was found in these pinned revisions, not
a statement about all versions or every downstream project.

| Project / revision | Findings and comparison |
| --- | --- |
| Warp, branch base `eb5d91725` | Native float32 `wp.closest_point_edge_edge` returns `(s,t,distance)` and has an analytic adjoint, including near-parallel damping. Benchmarked directly with epsilon zero and equivalent outputs. Native `closest_point_to_triangle` is point–triangle, not triangle–segment. |
| [Newton `8a656068`](https://github.com/newton-physics/newton/tree/8a6560683ca99d17a5b5369a27f6fb886e2dcd23) | Capsule segment/face SDF optimization; native edge–edge callers in soft mesh contact, self-contact, and finite-plane contact; analytic capsule–capsule manifold routine. No direct triangle–segment closest-pair API found. |
| [PhysicsNeMo `64bc1d96`](https://github.com/NVIDIA/physicsnemo/tree/64bc1d96e7c0614512e2b71173236e5eacfdecf4) | `nn/functional/geometry/deform/_shrinkwrap_torch_impl.py:closest_points_on_triangles` is paired point–triangle, with scale-normalized math and degenerate edge fallback. Mesh SDF/shrinkwrap uses Warp mesh queries. Experimental ISLA also has point–segment/triangle helpers. No equivalent segment–segment or triangle–segment closest-pair API found. |
| [Kaolin `ee8b7eca`](https://github.com/NVIDIAGameWorks/kaolin/tree/ee8b7eca1e56b1b9fd1509fc406f8d8ccbc9240b) | `metrics/trianglemesh.py` and `csrc/metrics/unbatched_triangle_distance_cuda.cu` implement point-to-mesh distance through point–triangle feature tests. No equivalent segment–segment or triangle–segment closest-pair API found. |

Point–mesh routines are not timed as if they performed the same query: they add
search/reduction over triangles but do not minimize over a segment. No speedup
against PhysicsNeMo or Kaolin is claimed. Their treatment of precision and
degeneracy informs the tests.

## Validation and performance

The unit tests compare each query with an oracle that enumerates the active
sets of an independent convex quadratic program by rational Gaussian
elimination. They check the squared distance, that the reconstructed witnesses
are that far apart, the parameter domains, and the returned features wherever
the closest pair is unique. The cases cover crossing, parallel, collinear and
zero-length segments, segments that pierce, graze and run parallel to a
triangle, thin and collinear triangles, closest points next to a triangle
vertex, random and grid-aligned inputs, and scales of 1e-9 and 1e8. Gradients
are compared with finite differences by `wp.autograd.gradcheck`. The tests run
on CPU and CUDA.

`asv/benchmarks/closest_points.py` tracks the queries for regressions and times
only the Warp functions. The comparison with Newton is a standalone CUDA-graph
script on the reports branch, [`closest_points.py`](https://github.com/alecjacobson/warp/blob/alecjacobson/closest-points-reports/reports/closest-points/benchmarks/closest_points.py),
which can import the pinned Newton source
directly. The included capsule-specialized reproduction preserves the algorithm
but may differ in compiler rounding, selected iterates, and timings; original
Newton measurements are authoritative when reporting speedup. Compilation,
allocation, transfers, and reference evaluation are excluded from timed graphs.

See [the measured report](https://github.com/alecjacobson/warp/blob/alecjacobson/closest-points-reports/reports/closest-points/README.md) for exact commands,
hardware, workloads, accuracy results, and limitations. No timing assertions are
added to tests. These measurements assess narrow-phase queries and a shared
initial SDF cull; they do not establish an end-to-end SolverVBD speedup.

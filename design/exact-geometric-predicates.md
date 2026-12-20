<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Exact geometric predicates in Warp

**Status.** The finite-FP32 and finite-FP64 APIs are implemented. See the [public API](#proposed-api), [implemented arithmetic](#implemented-arithmetic) and [measurements](#measurements), including the [direct FP64 ffHull replacement](#direct-fp64-replacement-in-ffhull), [FP64 batch and native comparisons](#fp64-batch-and-native-comparisons), and the [caller compiler-flag timings](#caller-compiler-flag-timings) and [head-to-head with Nick Leaf](#native-cuda-benchmark-with-nick-leaf).

**Related issues**: [GH-2524, exact geometric predicates](https://github.com/NVIDIA/warp/issues/2524), [GH-2150, intersection predicates and constructions](https://github.com/NVIDIA/warp/issues/2150) and [GH-2497, function-local floating-point options][func-fp-issue]

## Motivation

An edge flip, a hull visibility decision and a power-cell certificate each need the sign of a determinant. A wrong sign changes connectivity. The same determinant also appears as a volume, a score for choosing the furthest point, or a value compared with a user tolerance. Giving those callers an integer sign would change their algorithms. This survey identifies where an exact sign fits and what else a migration must preserve.

### Caller inventory

| Predicate | Existing implementations and uses | Migration |
| --- | --- | --- |
| `orient2d(a,b,c)` | Warp Delaunay's FP32 `signed_area` returns half the determinant. The projected segment–triangle test uses an FP32/FP64 determinant. Warpower obtains an exact projected 2D sign by passing three planar points and a unit-height fourth point to its exact 3D predicate. ffHull also uses rounded orientations for CCW output, planar monotone chains and symbolic cofactors. [Edge flips][flips] · [intersection][intersect] · [Warpower contact][contact] · [ffHull planar hull][planar] | Use a CCW-positive sign for projected sidedness, exact cofactors and zero-threshold area tests. Retain area units for `area_epsilon` and `ref_area_epsilon`. Preserve inclusive edge contact and the projection/winding order. The Warpower contact path treats invalid evaluation conservatively. |
| `incircle(a,b,c,q)` | Warp's edge flipper translates by the query, forms squared lengths and uses the strict positive sign of an ordinary FP32 determinant for CCW input, now through `incircle_approx`. ffHull's 2D Delaunay instead lifts to a rounded FP64 paraboloid and builds a 3D hull. [Edge flips][flips] · [lifted hull][lift] | The flip decision is the cleanest first integration. Use `incircle(c,a,b,d) > 0` after the convexity checks. Exact cocircularity leaves the diagonal in place. In ffHull, an exact orientation of stored lifted coordinates would still certify the rounded lift. A direct incircle specialization needs the original 2D sites and a separate treatment for constructed hull points. |
| `incircle_weighted(a,b,c,q,wa,wb,wc,wq)` | The 2D power-circle test supplies the edge legality decision for planar regular triangulations. CGAL exposes an oriented test on four weighted sites. [CGAL power circle][cgal-circle] | A weighted edge flipper can pass the original sites and weights directly. Four zero weights recover Warp's ordinary incircle convention. |
| `orient3d(a,b,c,d)` | Warp intersection uses cross/dot plane equations, snapping and interval or barycentric calculations. ffHull uses a raw FP64 determinant for winding, ownership, reflex edges, cone tests, furthest-point ranking, culling and convexity checks. Warpower uses exact signs for original-site certification and a determinant estimate for stable physical volumes. [Intersection][intersect] · [ffHull growth][grow] · [ffHull flips][fflip] · [physical volume][volume] | Winding, visibility and same-side branches can consume a sign after convention and zero handling are aligned. Keep magnitude for ffHull's atomic maximum and matching pivot pass, shell tolerances and physical volume. An exact zero-tolerance intersection path also needs correct coplanar handling and interval comparisons. Replacing the plane test alone cannot certify the final intersection. |
| `insphere(a,b,c,d,q)` | Warpower's general predicate calls the weighted determinant with zero weights. Its Delaunay certificate tests unweighted emptiness, then resolves true cospherical ties with symbolic weights and orientation cofactors. Some VTM search paths have cheaper unweighted strict filters and prepare data for many queries against one tetrahedron. [Filtered predicates][balls] · [symbolic certificate][certificate] · [bounded filters][bounded] | Preserve a specialized unweighted fast path, the reusable per-tetrahedron work and exact zero. The caller owns the perturbation sequence. A strict nonzero answer can skip it. |
| `insphere_weighted(a,b,c,d,q,wa,wb,wc,wd,wq)` | Warpower's `power_sphere` uses additive power weights. Its original-site clipping check combines the orientation and sphere signs. The ordinary regular-tetrahedra validator instead constructs an FP64 power center and checks residuals with a scaled tolerance, including when pruning BVH nodes. [Weighted determinant][integer-preds] · [clipping queries][queries] · [regular tetrahedra][regular] | The original-site leaf query can use an oriented weighted sign. Keep the singular-base policy, weights on all five sites and invalid status. A point predicate alone supplies neither a power center nor a conservative bound for an entire BVH node. Mixed box/site clipping uses exact halfspace rows and needs its own predicate. [Halfspace predicates][halfspaces] |

**Fork coverage.** The survey searched predicate names across the fork's `alecjacobson/*` Warp branches and inspected the geometry-related branch changes. The `delaunay` branch contains the earlier single-file implementation now split out on main. The `intersection` branch implements the floating-point tests and contains caller benchmarks. `geometry` also has unsigned double area computed from the length of a normal. The `intersection-next` and closest-point work uses determinants and cross products to construct witness parameters and distances. These are magnitude consumers. Main's public `warp.geometry` exports the edge flipper and intersection functions. The two Delaunay helpers remain internal. [Public API][api] · [Delaunay branch][branch-flips] · [intersection branch][branch-intersect] · [geometry branch][branch-geom] · [closest-point branch][branch-closest]

### Sign conventions and ties

Use the Shewchuk conventions. In 2D, a CCW triangle has positive orientation. In 3D, take the determinant of rows `a-d, b-d, c-d`. For the circle and sphere tests use one row `(p-q, dot(p-q,p-q) - weight_p + weight_q)` for each defining site, with three rows in 2D and four in 3D. Use zero weights for the ordinary tests. A common additive offset to all weights cancels. Swapping two defining sites reverses the sign. Multiplying the circle or sphere sign by the orientation sign gives a positive result for an interior query with either winding. The determinant remains defined for a singular base, where the inside/outside interpretation may be undefined. [Shewchuk interface][cpp-api] · [Warpower determinant][integer-preds]

A fixture pins both 3D signs. For `(a,b,c,d) = (0,ex,ey,ez)` the proposed orientation is −1, and the sphere sign at `q = (¼,¼,¼)` is −1. Warpower returns +1 for both. Its adapter must negate each oriented result, including any signed estimate it promises. ffHull already uses the proposed orientation. Warpower's predicate result also carries validity and an approximate FP64 magnitude. A single signed integer cannot replace that whole return type. [Warpower conventions][wp-contract] · [ffHull predicates][ffpred]

ffHull's implemented `o3d_sign` applies a Shewchuk-style permanent bound, then goes directly to index-ordered simulation of simplicity (SoS) on uncertainty. The cofactors themselves use ordinary FP64 `_o2d`. The growth and flip kernels call the raw determinant and cone tests. Hull validation and joggle/retry form another layer. The repository's expansion cascade is a plan. A concrete CUDA check used IDs `0,1,2,3`, `a=(1,1,1)`, `b=(2,2,3)`, `c=(3,3,4)` and `d=(±2^-136,0,0)`. The exact determinant is `d.x`. The raw function returned zero twice and `o3d_sign` returned −1 twice. An exact predicate can resolve both nonzero cases before any perturbation. On exact zero, individual callers can still include a boundary, skip a flip or apply their own symbolic rule. [Implemented arithmetic][ffpred] · [hull retries][hull] · [ffHull proposal][ffplan]

## Proposed API

The `warp.geometry` API is listed below. The base call of each family returns `(sign, estimate, valid)` and takes an `estimate` flag that requests the determinant estimate. [Why one call returns three values](#callers-that-need-the-determinant-magnitude)

```text
orient2d             incircle             incircle_weighted
orient2d_approx      incircle_approx      incircle_weighted_approx
tile_orient2d        tile_incircle        tile_incircle_weighted

orient3d             insphere             insphere_weighted
orient3d_approx      insphere_approx      insphere_weighted_approx
tile_orient3d        tile_insphere        tile_insphere_weighted
```

Each family has three more forms, which implement the two-pass schedule described under [Unfused batch with a caller-owned retry queue](#unfused-batch-with-a-caller-owned-retry-queue) and [Cooperative expansion of a queued predicate](#cooperative-expansion-of-a-queued-predicate): `_<family>_fast_filter`, `_<family>_slow_expansion` and `_tile_<family>_slow_expansion`. They are private functions of `warp._src.geometry.predicates`, tested but not exported, because no caller needs that schedule yet and it only pays off for the sphere tests ([CUDA timings](exact-predicate-timings.md#warp-scalar-embedded-cooperative-and-two-pass-batches)). [GH-2600](https://github.com/NVIDIA/warp/issues/2600) tracks making them public.

Every listed function without the `tile_` prefix has two same-name overloads. Pass finite `wp.vec2` or `wp.vec3` sites with `wp.float32` weights, or finite `wp.vec2d` or `wp.vec3d` sites with `wp.float64` weights. Keep every site and weight in a call in the same precision. The six scalar calls below return a nondifferentiable `wp.int32` sign (−1, 0 or +1) as the first of three values, take a trailing `estimate` flag, and can run in divergent control flow. Zero means the determinant of the stored inputs is exactly zero. Each variant takes the same sites and weights in the same order. The `tile_` calls take them as tiles of either precision, one tile per site and per weight, followed by an `active` tile and the same `estimate` flag, and return the three values as tiles.

| Scalar call | Meaning of a positive result |
| --- | --- |
| `orient2d(a, b, c)` | The three points are counterclockwise. |
| `incircle(a, b, c, q)` | For CCW `abc`, `q` is inside the circumcircle. |
| `incircle_weighted(a, b, c, q, wa, wb, wc, wq)` | For CCW `abc`, the weighted query is inside the power circle. Weights are additive, in squared-distance units. Four zero weights give the ordinary `incircle` sign. |
| `orient3d(a, b, c, d)` | `d` is on the side opposite the right-hand normal of `abc`. |
| `insphere(a, b, c, d, q)` | For positive `orient3d(a, b, c, d)`, `q` is inside the circumsphere. |
| `insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq)` | Under the same winding, `q` is inside the power sphere. Weights are additive, in squared-distance units. Five zero weights give the ordinary `insphere` sign. |

### Scalar calls in a caller's kernel

The flipper can use this decision for a CCW triangle `(c, a, b)` when the minimum-area threshold is zero. An exact tie leaves the edge in place. The proposed public calls should work under any combination of the caller's `fuse_fp` and `fast_math` settings. The [floating-point compilation section](#floating-point-compilation) describes the stricter requirement of the current probe.

```python
import warp as wp
import warp.geometry as geo


@wp.func
def should_flip(c: wp.vec2, a: wp.vec2, b: wp.vec2, d: wp.vec2):
    left, estimate, valid = geo.orient2d(c, a, d)
    if left <= 0:
        return False
    right, estimate, valid = geo.orient2d(c, d, b)
    if right <= 0:
        return False
    inside, estimate, valid = geo.incircle(c, a, b, d)
    return inside > 0
```

For a 2D example, the fourth corner of a unit square lies exactly on the circumcircle of the other three. Giving only the query a positive weight moves it inside in the power test.

```python
# Inside a kernel
a, b, c, q = wp.vec2(0.0, 0.0), wp.vec2(1.0, 0.0), wp.vec2(0.0, 1.0), wp.vec2(1.0, 1.0)
ordinary, estimate, valid = geo.incircle(a, b, c, q)  # 0
weighted, estimate, valid = geo.incircle_weighted(a, b, c, q, 0.0, 0.0, 0.0, 0.5)  # +1
```

In 3D, take `(a,b,c,d) = (0,ex,ey,ez)` and `q = (1,1,1)`. All five points lie on the same sphere. Giving only the query a positive weight makes its power distance strictly smaller than the defining sites' power distance. The orientation product handles either winding of the tetrahedron.

```python
# Inside a kernel, with the five wp.vec3 values above
orientation, estimate, valid = geo.orient3d(a, b, c, d)  # -1
ordinary, estimate, valid = geo.insphere(a, b, c, d, q)  #  0
weighted, estimate, valid = geo.insphere_weighted(a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 0.5)  # -1
inside = orientation * weighted > 0  # True
```

### Callers that need the determinant magnitude

For all six predicates, `*_approx` returns the rounded determinant in the input precision. The base call with `estimate=True` also returns an approximate determinant in the precision of the sites. Take the oriented face `(0, ex, ey)` and two query points at `(0, 0, -1)` and `(0, 0, -4)`. Both have orientation sign +1. Their determinants are +1 and +4. ffHull ranks candidate points by that difference with its own rounded FP64 determinant, evaluated identically in its maximum and matching passes, which is what `_approx` provides. Warpower needs the determinant in physical units to compute tetrahedron volumes. It evaluates ordinary tetrahedra in its own FP64 arithmetic and asks the exact predicate only for nearly flat ones. [ffHull pivot selection][grow] · [Warpower stable volume][volume]

| Proposed call | Result for finite FP32 or FP64 sites | Caller |
| --- | --- | --- |
| `orient3d(a, b, c, d)` | `(sign, estimate, valid)` with the exact `wp.int32` sign and a NaN estimate | Classify visibility or winding. |
| `orient3d_approx(a, b, c, d)` | Rounded signed determinant in the input precision | Rank candidates when the existing floating-point score is sufficient. ffHull's FP64 maximum and matching passes must evaluate the same expression in the same precision. |
| `orient3d(a, b, c, d, estimate=True)` | The same three values, with the estimate set to an approximate determinant in the precision of the sites | Obtain a physical volume and its orientation from one evaluation where the caller's own determinant cannot be trusted. `orient2d(a, b, c, estimate=True)` supplies twice the signed area. |

**Why one call returns three values.** A `wp.func` argument cannot change the function's return type, so one call that serves sign-only and magnitude callers returns the same values to both: the exact `wp.int32` sign, an estimate and a validity flag. Without the flag the estimate is a NaN constant. When the flag is passed as a constant, the compiler drops the unused branch, and a sign-only kernel runs as fast as one that calls a sign-only function. A variable flag keeps both branches. Earlier revisions had separate `*_with_estimate` functions that returned a struct with the exact sign and an FP64 estimate. A sign-only caller could not reuse them, because discarding the estimate left its cost in the compiled kernel. An intermediate revision returned a single float that held either the sign or the estimate. Converting an FP64 sign back to an integer then cost up to 4%, and the estimate needed a clamp to keep its sign exact. A tuple adds no public result type. A kernel has to unpack it into three variables before use, and `_` cannot stand in for two of them, because Warp gives each variable one type. The tile calls return the same three values as tiles and take the same flag. [Measurements](#one-call-for-the-sign-and-the-estimate)

With `estimate=True`, each stage returns the determinant it certified: the input-precision first stage where a family has one, then the FP64 filter. On an uncertain result, the estimate comes from the expansion that resolved the sign. A tile call takes each lane through the same stages. This matters for the near-coplanar example above, where the raw determinant rounded to zero. The estimate has the precision of the sites. For FP64 sites the expansion's result is rounded to nearest with ties to even, including at the normal/subnormal boundary, and it can overflow to signed infinity or round to signed zero on a nonzero determinant. For FP32 sites a nonzero determinant is always a normal FP64 number, and the estimate is that number narrowed to FP32, so it can also round to zero or overflow. Read the sign from the first return value. A caller that needs the FP64 magnitude of FP32 sites can widen them and call the FP64 overload, which evaluates the same determinant. After a certified floating-point stage the magnitude is approximate. Correct rounding, an exact ordering of nearly equal scores and an exact comparison with a nonzero threshold would each require stronger guarantees.

`valid` is `False` when a site or weight is not finite. The sign is then 0 and the estimate NaN, under either caller setting of `fast_math`. Validity adds no test to the fast path. A nonfinite operand makes a coordinate difference nonfinite, which no floating-point stage certifies, and the filter that runs next inspects the operand bits.

Restore determinant units if the fallback rescales coordinates. For example, scaling all coordinates by `2^k` multiplies an `orient3d` determinant by `2^(3k)`. Track the exponent through the fallback and undo it when forming the estimate. For the weighted predicates, scale weights by `2^(2k)`. The determinant then scales by `2^(4k)` for a power circle and `2^(5k)` for a power sphere. A sign-only path can discard the scale.

```python
# Warpower uses det(b-a, c-a, d-a), the opposite orientation convention.
sign, determinant, valid = geo.orient3d(a, b, c, d, estimate=True)
winding = -sign
signed_volume = -wp.float64(determinant) / wp.float64(6.0)
```

The volume is usable only while the determinant fits the precision of the sites. An estimate that overflowed is infinite, and one that underflowed is zero while `sign` is not. A caller whose FP32 sites can produce such determinants widens them and calls the FP64 overload.

Warp's Delaunay flipper illustrates the threshold case. Its existing `signed_area > area_epsilon` check uses area units. Preserve that calculation when migrating the strict incircle decision. If the area cutoff itself must be exact, compare the determinant with `2 * area_epsilon` using a filter and an exact comparison on uncertainty. Knowing the exact sign at zero cannot decide that comparison. [Flip criteria][flips]

### Unfused batch with a caller-owned retry queue

The functions of this section and the next are private. Their examples reach them through `warp._src.geometry`, and [GH-2600](https://github.com/NVIDIA/warp/issues/2600) tracks exporting them from `warp.geometry`.

For each predicate, `_<family>_fast_filter` returns a small Warp struct with two `wp.int32` fields, `status` and `sign`. The `PredicateStatus` enum has three values. `CERTIFIED` makes `sign` meaningful, including a proved zero. `UNCERTAIN` requests exact evaluation on the original finite operands. `INVALID` identifies a nonfinite input. The scalar `_<family>_slow_expansion` takes the original finite operands, skips the fast filter and returns the exact sign using expansion arithmetic.

Here `tets` is an `(N, 4)` array of points. Each row owns one output. The filter appends only uncertain row IDs, so the retry can scatter answers back in any queue order.

```python
from warp._src.geometry import predicates
from warp._src.geometry._predicate_math import PredicateStatus


@wp.kernel
def filter_tets(
    tets: wp.array2d[wp.vec3], signs: wp.array[int], status: wp.array[int], pending: wp.array[int], count: wp.array[int]
):
    i = wp.tid()
    result = predicates._orient3d_fast_filter(tets[i, 0], tets[i, 1], tets[i, 2], tets[i, 3])
    status[i] = result.status
    if result.status == PredicateStatus.CERTIFIED:
        signs[i] = result.sign
    elif result.status == PredicateStatus.UNCERTAIN:
        slot = wp.atomic_add(count, 0, 1)
        pending[slot] = i


@wp.kernel
def resolve_tets(
    tets: wp.array2d[wp.vec3], signs: wp.array[int], status: wp.array[int], pending: wp.array[int], count: wp.array[int]
):
    slot = wp.tid()
    if slot < count[0]:
        i = pending[slot]
        signs[i] = predicates._orient3d_slow_expansion(tets[i, 0], tets[i, 1], tets[i, 2], tets[i, 3])
        status[i] = PredicateStatus.CERTIFIED


# Allocate once on tets.device, then submit both passes on the same stream.
n = tets.shape[0]
signs = wp.empty(n, dtype=int, device=tets.device)
status = wp.empty_like(signs)
pending = wp.empty_like(signs)
count = wp.empty(1, dtype=int, device=tets.device)
count.zero_()  # Repeat before each batch, including on graph replay.
wp.launch(filter_tets, dim=n, inputs=[tets, signs, status, pending, count], device=tets.device)
wp.launch(resolve_tets, dim=n, inputs=[tets, signs, status, pending, count], device=tets.device)
```

The second launch uses the capacity `n` so the count stays on device. Only the first `count[0]` lanes run exact arithmetic. Downstream kernels read `signs[i]` only for certified rows. Invalid rows retain their status.

For a large batch, compare the per-item atomic above with reserving a single contiguous queue range per block. A scan of the retry flags gives each pending lane its offset within that range. For traversal callers, the queue entry can instead identify a whole query. If a predicate is uncertain, stop before publishing a hit or changing topology, then replay that query from its original inputs. This preserves decisions that depend on earlier predicate results.

### Cooperative expansion of a queued predicate

All six families can resolve a compacted queue with one query per block at a time. For example, `_tile_insphere_slow_expansion(a, b, c, d, q)` skips filtering. All lanes call it together with tiles that hold identical finite FP32 or FP64 sites, and the returned tile holds the same exact sign in every lane. The caller can also force expansion on any finite sphere query. The helper takes no queue, worker ID, active mask or caller-owned scratch.

```python
@wp.kernel
def resolve_spheres(
    sites: wp.array2d[wp.vec3], signs: wp.array[int], pending: wp.array[int], count: wp.array[int], workers: int
):
    block, lane = wp.tid()
    for slot in range(block, count[0], workers):
        i = pending[slot]
        # wp.tile() takes a local value, so load each site first.
        a = sites[i, 0]
        b = sites[i, 1]
        c = sites[i, 2]
        d = sites[i, 3]
        q = sites[i, 4]
        found = predicates._tile_insphere_slow_expansion(wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(d), wp.tile(q))
        sign = wp.untile(found)
        if lane == 0:
            signs[i] = sign


# The filter kernel has filled pending and count on the same stream.
workers = 256
wp.launch_tiled(
    resolve_spheres,
    dim=workers,
    block_dim=64,
    inputs=[sites, signs, pending, count, workers],
    device=sites.device,
)
```

The loop bounds are uniform across each block, including when its queue is empty. Worker count and block width are launch choices. The embedded `tile_insphere` still takes one query per lane, elects a pending owner, and broadcasts its sites. Both paths call the same underlying expansion on one common query. For a weighted query, every lane supplies the same original sites and the same weights. [Retry benchmark](#cooperative-retries-on-the-split-queue)

### Cooperative call inside a tiled kernel

Each lane passes **its own** four points to `tile_orient3d(a, b, c, d, active)` as tiles and reads the exact sign for **its own** tetrahedron from the first returned tile. The block cooperates only on queries whose filter needs more precision. A padded lane has no query, but it can still help finish another lane's query. The caller therefore places the collective outside the `if active` branches.

```python
@wp.kernel
def mark_visible(tets: wp.array2d[wp.vec3], visible: wp.array[bool]):
    block, lane = wp.tid()
    i = wp.block_dim() * block + lane
    active = i < tets.shape[0]
    a, b, c, d = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    if active:
        a = tets[i, 0]
        b = tets[i, 1]
        c = tets[i, 2]
        d = tets[i, 3]
    sides, estimates, valid = geo.tile_orient3d(wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(d), wp.tile(active))
    side = wp.untile(sides)
    if active:
        visible[i] = side > 0


n = tets.shape[0]
visible = wp.empty(n, dtype=bool, device=tets.device)
# A CPU launch runs one lane per block unless wp.config.enable_cpu_blocks is set.
width = 32 if tets.device.is_cuda or wp.config.enable_cpu_blocks else 1
blocks = (n + width - 1) // width
wp.launch_tiled(mark_visible, dim=blocks, block_dim=width, inputs=[tets, visible], device=tets.device)
```

One way to implement the public `tile_orient3d` is to elect an owner each round. The name `_extra_cooperative` below denotes a private pseudocode helper inside that implementation. The public function selects the owner, shares its operands and returns each lane's result. In this sketch, `lane` is the block-local lane index, and `a, b, c, d` and `active` are the lane's own values, untiled from the arguments of the call above. A batch-oriented caller could use a global row ID to reload a selected tetrahedron. Here the points may have been computed in registers, so the helper reads them from tiles by owner lane.

```python
# Inside the collective, assuming finite inputs
res = int(0)
task = int(-1)
if active:
    filtered = predicates._orient3d_fast_filter(a, b, c, d)
    if filtered.status == PredicateStatus.UNCERTAIN:
        task = lane
    else:
        res = filtered.sign

aa = wp.tile(a, preserve_type=True)
bb = wp.tile(b, preserve_type=True)
cc = wp.tile(c, preserve_type=True)
dd = wp.tile(d, preserve_type=True)
while True:
    owner = wp.tile_max(wp.tile(task))[0]
    if owner < 0:
        break
    # All lanes work on this owner's tetrahedron using one block-local workspace.
    # This internal helper makes the completed sign available in every lane.
    completed = _extra_cooperative(owner, lane, aa, bb, cc, dd)
    if task == owner:
        res = completed
        task = -1
# Each active lane now returns its own res.
```

For example, if lanes 3 and 19 need more precision, the first reduction chooses 19. All 32 lanes evaluate lane 19's tetrahedron. Lane 19 saves the sign and clears its task. The next round serves lane 3, then every lane sees −1 and exits. Lanes whose filter succeeded keep their original answers throughout. If only one lane produces the final sign inside `_extra_cooperative`, all lanes can obtain it with `wp.tile_extract(wp.tile(local_sign), finishing_lane)` before the owner branch.

The [CUDA probe](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/predicate_workspace.py) implements the same ownership and result delivery with a different selection order. It scans the pending flags once, then visits the compacted owner IDs in increasing lane order. A CUDA run substituting the election loop above for that scan and queue also matched the rational oracle on all 483 evaluations. The relative cost of those two scheduling choices remains to be measured.

Keep the slow helper's contract narrower than the public collective's. The helper solves **one common case per group** and makes its sign available to every participant. The outer function filters **one case per active lane** and delivers each answer to its owner. A batch kernel can reload the original points and scatter to an output index. The embedded function must also work with points computed in registers and return a lane-local value. Test it with two pending owners whose signs are opposite, including a group with inactive tail lanes.

## Implemented arithmetic

All six families provide the six call forms in the [API list](#proposed-api), including direct block-cooperative expansion. The base call returns `(sign, estimate, valid)` and takes the `estimate` flag. The tile calls return the same three values as tiles and take the same flag. A padding lane gets a zero sign, a NaN estimate and a true validity. All six forms accept either precision. The exact path works under either caller setting for `fast_math` and `fuse_fp` using pure Warp operations. Function-local compiler options remain a separate [upstream proposal][func-fp-issue]. [Device arithmetic](../warp/_src/geometry/_predicate_math.py) · [Public wrappers](../warp/_src/geometry/predicates.py)

**Filter.** Test input exponent bits for nonfinite coordinates and weights. Widen binary32 operands before subtraction, reconstructing their subnormals from their bits. For binary64, use the input values directly within the range described below. Evaluate the translated determinant in binary64. Let `M` be the largest absolute coordinate difference. For orientation in dimension `d` use `S = M^d`. For power tests multiply this by `d M² + max |w_i-w_q|`. When the first filter is uncertain on a lifted determinant, choose an original coordinate `h_k` on each axis and replace the squared lift by `sum((p_k-q_k)(p_k-h_k)) - (w_p-w_q)`. This adds a linear combination of coordinate columns to the lift, preserving both determinant sign and magnitude. For this evaluation the lift factor in `S` is the maximum sum of absolute products and absolute weight difference in any row. This can certify every corner of an axis-aligned box with common weights.

**Error and range.** Write `u = 2^-53`. Distributing the determinant over coordinate-column permutations gives at most 24 products, with absolute sum bounded by `24 S` in exact arithmetic. The lift factor already bounds the sum over squared coordinates and the weight. Following an individual term through operand differences, lift, minors and signed sums introduces at most 32 factors `1+δ`, with `|δ| ≤ u`. FMA can remove one rounding. Thus the absolute error is at most `24 S · 32u/(1-32u)`. Computing the nonnegative scale can round it down by less than another 32 such factors. The implemented threshold `2^-40 S_computed` exceeds the resulting bound. For binary32 the coordinate grid is `2^-149` and coordinate differences are smaller than `2^129`. Even at degree five, the smallest nonzero grid product is at least `2^-745` and the scale is below `2^650`. Both the products and their error thresholds fit in normal binary64. A zero scale proves a zero determinant.

**Binary64 filter range.** For degree `k`, the filter accepts zeros and finite operands with unbiased exponents from `52 − floor(974/k)` through `floor(1006/k) − 1`. This includes every coordinate and weight. Inside the window the input grid spacing is at least `2^-floor(974/k)`. Nonzero intermediates through degree `k` remain normal, even after multiplying the scale by `2^-40`. At the upper end, the headroom covers differences, squared lifts and sums of determinant terms. Lifted predicates route finite operands outside the window to exact expansion on their original bits.

The scalar FP64 `orient3d` can certify an ordinary sign using just the determinant and binary exponents. Let `M` be the largest absolute translated coordinate and `e = floor(log2 M)`. Comparing the high words of the nine binary64 magnitudes gives `e` using integer maxima. For `−85 ≤ e ≤ 84`, `2^-255 ≤ M³ < 2^255`. A determinant magnitude with exponent at least `3e − 37` then satisfies `|det| ≥ 2^(3e − 37) > 2^-40 M³`. The existing orientation error bound certifies its sign. A failed test takes the previous max-norm, checked-filter and exact-expansion path, including for zero, cancellation, subnormals and overflowed differences. [ffHull measurements](#cost-of-certifying-an-fp64-orientation-inside-ffhull)

Both scalar orientations now try an exponent test in the input precision. Binary32 uses a smaller acceptance window and a larger error margin. The [cross-family experiment](#which-other-scalar-signs-benefit-from-an-exponent-test) gives the bounds and workload comparisons.

For unlifted FP64 orientations, a second certificate uses the translated differences directly. Let `M` be their largest magnitude. When the computed `M^k` lies in `[2^-256, 2^256]`, every underflow error in an operation of degree `j ≤ k`, divided by `M^j`, is below `2^-760` (even allowing a flushed subnormal). Products cannot overflow in this window. The `2^-40 M^k` threshold covers these absolute errors and the usual relative rounding errors. The public filter checks nonfinite input bits before certifying anything. Finite orientations that the filters leave uncertain reach the integer expansion.

**Certifying a tie.** Strip the significand's trailing zero bits to find a common power-of-two coordinate unit `g`. Each coordinate column is divisible by `g`. A lifted column is divisible by the smaller of `g²` and the grid unit of the contributing weights. Equal weights cancel. The determinant therefore lies on a known grid of spacing `G`. If `|value| + error < G/2`, the only possible exact value is zero. The factor of two leaves room for rounding the positive interval endpoint. This step applies the lattice idea to arbitrary power-of-two scales, including translated integer shells.

**Fallback.** For binary32, decode each original coordinate into a signed 24-bit significand and an exponent, and expand the homogeneous determinant in radix `2^24`. In the common integer units a power weight occupies one degree-two slot. A product needs at most five limbs. One signed bin receives at most 480 contributions of magnitude below `2^47`, so their sum and the carry fit in `int64` in any reduction order. Each coordinate in units of `2^-149` occupies at most 277 bits. For degree `k`, `277k + 10` magnitude bits plus a sign-extension digit cover the determinant. Carry propagation gives the exact sign. The estimate converts the normalized magnitude back to determinant units, rounded to nearest in binary64 for FP64 sites and narrowed to binary32 for FP32 sites. An estimate from a certified floating-point stage can have larger relative error near cancellation. The public `_slow_expansion` uses this fixed-radix integer expansion. It requires no error-free floating-point transform.

For binary64, decode 53-bit significands and multiply their three radix-`2^24` limbs with integer carries. Finite coordinates in units of `2^-1074` occupy at most 2,098 bits. A degree-five product takes at most 12 limbs. Align the negative power weight with a shift of 1,074 bits because it replaces two coordinate factors. The monomial count and per-bin contribution bounds are the same in both precisions. The FP64 fallback normalizes the final integer once, extracts the leading 53 bits for the magnitude and rounds using the discarded bits. Carry propagation establishes the sign independently of that conversion.

| Predicate | Homogeneous monomials | FP32 digits / bytes | FP64 digits / bytes |
| --- | ---: | ---: | ---: |
| `orient2d` | 6 | 25 / 200 B | 177 / 1,416 B |
| `orient3d` | 24 | 37 / 296 B | 264 / 2,112 B |
| `incircle` / `incircle_weighted` | 48 / 72 | 48 / 384 B | 352 / 2,816 B |
| `insphere` / `insphere_weighted` | 360 / 480 | 60 / 480 B | 439 / 3,512 B |

The scalar path owns its bins privately. The collective elects one pending lane, broadcasts its input registers and distributes monomials among the block lanes. Integer scatter-adds accumulate into one shared set of bins. Every lane reads the same shared digits and propagates integer carries, so the completed sign is available to all lanes before the owner stores it. Sign-only callers skip conversion to an FP64 magnitude. With `estimate=True` the owner alone reads the shared digits a second time and converts them as it reads. It keeps the four leading digits and one flag for the rest, so no lane holds a private copy of the workspace. Every shared expansion ends with one more synchronization of the block, because the lanes read the digits after the last scatter-add. Without it, a lane that finished first could reuse the block's shared memory while the others were still reading. With CPU blocks, the scratch array of the next reduction then landed on the leading digits of FP32 orientation determinants at a block width of 32, and their signs came out wrong. Each block reuses the same workspace for subsequent owners. The table counts the bins alone. Compiler temporaries and lane exchange add storage.

## Design

### Arithmetic worth prototyping

| Source | Fast path and fallback | Applicability |
| --- | --- | --- |
| Warpower, finite FP32 sites and weights | General path propagates FP64 center/error balls. It accepts a separated sign or a zero-width ball. A bounded lattice shortcut proves that translated differences and weights meet exact integer limits. Remaining cases evaluate factored determinants in signed integers with 48 32-bit limbs. Coordinates and weights share a dyadic scale, with weights in squared-coordinate units. [Filters][balls] · [capacity proof and comparisons][integer-proof] | Pure-Warp baseline for 3D and weighted power, including subnormals and exponent extremes. Selected unweighted sign-only callers add a grouped FP64 analytic permanent bound and a bounded FP32 first stage (`abs(coord) <= 16`, with an absolute underflow allowance). The weighted expression needs its own bound. [FP64 analytic filters][analytic] · [FP32 filters][bounded] |
| Earlier Warpower expansion | Enumerates 24 orientation and 120 power determinant permutations in homogeneous coordinates. It uses error-free sums and split products, compresses fixed-capacity expansions of 64 doubles, and reports invalid on capacity or finiteness failure. [Historical source][expansion] | A working pure-Warp comparison for shared scratch. The current integer implementation has a range proof and substantially different end-to-end behavior. On Warpower's L40 measurements the alternating 100k random Delaunay comparison was essentially flat, while the cached 384-site refined-hand operation went from 35.6 s to 6.49 s. These times include recovery. [Measurements][integer-proof] |
| Shewchuk Revisited, C++ main | All four unweighted predicates have an all-finite-binary64 sign contract under their documented floating-point environment. A guarded first filter protects against exponent overflow and underflow. A width-tiered exact dyadic integer stage and adaptive expansions handle the rest. Integer evaluation is tried after stage A for the three larger predicates and after the cheaper B/C stages for `orient2d`. [Routing and proofs][cpp-ledger] | Transfer the domain guards, tier selection and oracle cases. The sign of a C++ numeric return is exact but integer stages can return just ±1 or 0. Porting a single error coefficient or reusing the FP32 limb count would lose the binary64 guarantee. The experimental retirement branch is a separate comparison for sending all three larger predicates' post-filter cases to integers. [Alternative routing][retire] |
| Shewchuk Revisited, binary32-filter experiment | Variant D subtracts in binary64 and narrows differences. Variant C narrows coordinates once around an origin. Each accounts for conversion error against the original binary64 inputs. Both retain original data for retry. On one M4 uniform Delaunay stream, variant D helped insphere end to end, while orient2d was slightly slower. It referred 96.4% of one near-cospherical insphere stream onward. [Experiment, derivations and data][cpp-float] | Test D on ffHull's FP64 input and C on reused point sets. Compare against FP64-only with the actual fallback included. The bounds are experimental and cover the four unweighted expressions. Warp FP32 sites already have a directly relevant bounded filter in Warpower. |

For unweighted `insphere`, compare three routes on the same inputs. Start with a guarded FP32 determinant and a bound based on the sum of absolute terms. On uncertainty, try either propagating an error radius through each operation or proceeding directly to the FP64 continuation. Use the FP64-only path as the baseline. Every accepted interval must enclose the exact determinant of the original inputs. An FP32 filter can start with zero input radius for original FP32 coordinates. Narrowed FP64 coordinates need a conversion allowance. Both need to account for subtraction and subsequent arithmetic. Record how often the second filter avoids expansion and what it costs on the common path. The weighted polynomial needs its own bounds. In particular, a query coinciding with a defining site can still have a nonzero power determinant when their weights differ.

For a finite-FP32 prototype, every coordinate widens exactly to binary64, lies on the `2^-149` grid, and has magnitude below `2^128`. Use these facts to bound every expansion operation and its workspace for each predicate. The binary64 overload handles widely separated exponents in a single case. If no common scale fits the expansion's verified domain, a total sign API needs another exact backend, such as the dyadic integer path. A finite out-of-range case must reach that backend even when its FP32 projection has coincident points. [Binary64 routing][cpp-ledger]

### Floating-point compilation

**Caller contract.** The proposed `@wp.func(fuse_fp=False, fast_math=False)` on `orient3d` takes precedence over the calling kernel for both options. For the same finite input coordinates, the scalar and cooperative predicates must return the same exact sign under all four combinations of the caller's flags. The kernel uses its own settings to compute arguments before the call and to continue its work after the call. The caller can use the ordinary predicate API without setting either flag.

**Earlier floating-point expansion prototype.** The implemented integer fallback places no compiler-option requirements on the caller. Warp enables floating-point contraction by default. This lets the compiler evaluate `a*b + c` as a fused multiply-add, rounding the entire expression once. The expansion in the probe assumes specific intermediate roundings when it recovers the low part of a product. The probe sets `fast_math=False, fuse_fp=False` for its own calling kernel. Anyone embedding that prototype helper in a new kernel must apply those options to the kernel's compilation module. An imported `@wp.func` is compiled with its caller, even with `inline=False`. [Warp compilation options][options] · [Warpower arithmetic contract][wp-contract]

An explicit FMA would also be useful inside a strict predicate. Given a separately rounded product `hi = a * b`, a correctly rounded `fma(a, b, -hi)` recovers its exact residual when that residual is representable and the product is finite. The probe uses split products today. A future Warp FMA primitive would let us compare the two transforms under the same range proof with automatic contraction disabled.

| Where the options are set | Which arithmetic they affect |
| --- | --- |
| `wp.set_module_options({...})` in a Python module | Kernels compiled in that Warp module and the device functions they call, including unrelated expressions in those kernels. Other modules keep their own settings. |
| `@wp.kernel(module="unique", module_options={"fuse_fp": False, "fast_math": False})` | That kernel and its callees. Sibling kernels in the same Python file keep their own settings. The entire decorated kernel uses these options. |

**Downstream practice.** At the surveyed revisions the two projects make different choices.

- **Warpower** declares both flags false at module scope in 42 of the 88 Python files under `warpower/`. That count includes helper-only files. The Delaunay certificate, which owns calling kernels, sets both flags for the whole module. The ODT kernel module sets only `fast_math=False` and calls a physical-volume determinant designed to accept the caller's FMA policy and retry with integer arithmetic. The diagram constructor explicitly enables `fast_math=True` on a unique kernel. [Delaunay certificate][certificate] · [ODT caller][wp-odt] · [volume determinant][volume] · [diagram constructor][wp-construct]
- **warp-ffHull** sets neither option in its shipped Python code. Its growth and flip kernels use the default compilation policy for their raw FP64 determinant. The separate orient3d plan proposes a strict kernel wrapper for future exact expansions, and the optimization notes discuss strict flags in connection with a reverted FP32 filter experiment. [Growth kernels][grow] · [predicate implementation][ffpred] · [implementation plan][ffplan] · [optimization notes][ffopts]

A CUDA check on this checkout used FP64 inputs `a = 1 + 2^-27` and `b = 1 - 2^-27`. Both an imported helper declared in a strict module and a separate expression in its caller evaluated `a*b - 1`. Both returned `-2^-54` in the default kernel and zero in the strict unique kernel. Here the fused result is the exact mathematical value. The cooperative probe also passed its 483 sign checks with contraction enabled. The remaining question is whether the filter bounds and fallback are valid across the full input domain. [CUDA compiler flags][cuda-flags]

A library-owned second kernel can isolate the strict expansion in the unfused batch. Its first-stage filter must still be sound in the module where it executes. For an embedded scalar or cooperative call, prototype a filter whose bound covers both contraction modes and a fallback that is correct under both (for example, exact dyadic integer arithmetic from the original input bits). Validate accepted filter signs and forced fallback results against the oracle on CPU and CUDA under each mode before advertising this contract. Finite FP32 sites promoted **before** subtraction and arbitrary finite FP64 sites require separate range arguments. [Binary64 proofs][cpp-ledger]

#### Proposed function-local floating-point options

The upstream feature request proposes that a predicate author can declare the rounding behavior its proof requires, with each explicit option taking precedence over the caller's setting. [NVIDIA/warp#2497][func-fp-issue]

The caller would continue to write `geo.orient3d(a, b, c, d)`. The example uses the expression from the CUDA check above.

```python
# Proposed Warp syntax
@wp.func(fuse_fp=False, fast_math=False)
def mul_sub_one(a: wp.float64, b: wp.float64):
    return a * b - wp.float64(1.0)
```

The original suggestion, `@wp.func(module="unique", inline=False, fuse_fp=False, fast_math=False)`, would suit a first implementation that compiles the function separately with its flags and calls it out of line. Existing Warp accepts the registration and inlining options only. With this extension, authors could still request `inline=False` for a large expansion fallback. A small filter should be eligible for inlining whenever the backend can preserve its rounding behavior. Compare both the call overhead and register use in a real caller before choosing a default.

The proposed scope starts at the function's operands. Arithmetic used by the caller to produce those operands uses the caller's settings. Inside the function, an unannotated Warp helper such as `product_low` inherits the effective options at its call site. If the kernel also calls that helper directly, Warp may need two compiled versions. The effective options must participate in function specialization and cache identity. Code generation, backend optimization and linking must preserve the distinction through the final machine code. A backend that cannot enforce a requested setting should report that at compilation.

Test all four combinations of the two caller flags with identical input bits. In each kernel, call the decorated helper and evaluate the same expression directly using the runtime operands from the CUDA check. The helper must always return zero. The direct expression must match a control kernel compiled with that caller's options (−2^-54 for the default kernel on the tested CUDA configuration). Repeat through a shared nested helper and a cache reload. Test subnormal inputs separately on CUDA with a fast-math caller to exercise the `fast_math=False` promise. Then compare filtered and fallback predicate signs with the rational oracle. These checks establish the compilation scope. Exactness still depends on the arithmetic and its input-domain proof.

### Caller interfaces and scheduling

The private `_<family>_slow_expansion` functions give tests and benchmarks direct access to the expansion path. The base predicates can choose between expansions and exact integer arithmetic. A private benchmark hook could force either path for comparison. The public result representation, supported input domains and backend implementation of function-local floating-point options remain open.

| Execution | What the caller does | Where to compare it |
| --- | --- | --- |
| Scalar, fused per thread | The caller gets its answer immediately wherever control flow reaches the function. Each uncertain lane executes its own fallback. | ffHull's early returns, same-side expressions and variable-length traversals. Baseline for register use, spills and caller latency. |
| Unfused batch | Filter all N, write final signs for certified items, compact indices of the remaining M, solve those from the original inputs and scatter by original index. A capacity-N index buffer bounds storage. For graph replay, reset the counter on device and use a guarded or device-sized second launch. | Warpower already has a split seed checker. One version flagged lanes and rescanned, slowing two complete solves by about 1.3%. Caching the first unresolved point per lane, with a complete rescan on overflow, cut a 16k fixed-schedule solve by 16%. Measure traversal, packing and launches as part of the operation. [Mask and rescan][split] · [cached retry][cache] |
| Fused block-cooperative | All lanes reach each call in the same order. One lane supplies one query or marks itself inactive. Elect or compact pending lane IDs within the block. All lanes service one owner at a time using a reusable expansion workspace. Each owner saves its answer before caller control flow resumes. | An opt-in collective with explicit group scope. Warp tile operations synchronize the block. A 32-thread block can model one hardware warp. A divergent early return, a short-circuited second predicate call or a partially participating larger block requires caller restructuring. Pad tail groups with inactive lanes. Benchmark ordinary scalar code on CPU, whose default effective tile width is one. [Warp tile semantics][tiles] |

Nick Leaf's shared-workspace idea raises two separate questions. The first is where the scratch fits. Measure bytes per predicate and per solver before selecting block shared memory. For a large sphere expansion, prototype a batch kernel with a fixed worker grid. Give each worker its own global scratch slice and let it process multiple queue entries in a grid-stride loop. Scratch then costs `workers * bytes_per_solver` even as the number of queries grows. Each worker must finish reading the result before reusing its slice. An embedded call in an arbitrary caller grid needs scratch with a known owner and lifetime across concurrent launches. It cannot assume the grid is bounded or wait for another block to release storage.

The second question is which arithmetic to distribute. Compare private scalar scratch, group-owned scratch with a serial solver, and group-owned scratch with lanes assigned to independent minors, cofactors or products. Keep each short expansion merge ordered within a lane for this baseline. Measure a distributed merge separately on the expansion lengths that actually reach it. Benchmark `orient2d` with a scalar baseline. For `incircle` and `insphere`, vary the lanes per case independently in the compacted batch and the embedded collective. Smaller groups can serve multiple pending owners in one round when the backend provides independent group barriers. Warp's block-wide tile operations require every lane in the block to reach each collective. [Warp tile semantics][tiles]

### First shared-workspace experiment

A [standalone CUDA probe](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/predicate_workspace.py) calls an `@wp.func` with four per-lane FP32 points. A 32-thread block filters its queries and scans the uncertain flags. For each pending lane, 24 lanes form the signed triple products of the homogeneous determinant. Two binary32 factors multiply exactly in binary64. An error-free product splits the last multiplication. A shared tile holds up to 48 components for the sum, and the block reuses it for each queued query. This direct expansion is small enough to check independently and deliberately keeps the summation order simple.

| Input on RTX PRO 6000 Blackwell MIG 1g.24gb | Calls | Queued | Exact zeros |
| --- | ---: | ---: | ---: |
| Ordinary FP32 | 96 | 0 | 0 |
| Coplanar and opposite tiny displacements | 96 | 96 | 32 |
| Mixed, with a partial final group | 93 | 14 | 5 |
| Finite FP32 bit patterns, with a partial final group | 99 | 4 | 0 |
| Same bit patterns, forced through the expansion | 99 | 99 | 0 |

All 483 returned signs matched an independent Python rational determinant using translated rows. This verifies lane ownership, exact-zero handling on these fixtures and reuse with up to 32 pending queries. Warp's compiled kernel metadata reports 2,560 bytes of shared memory per block, including input exchange, queue, tiles and scratch. The probe uses strict arithmetic on Warp `4dc03c372` and CUDA Toolkit 12.9. It establishes CUDA feasibility for `orient3d`. Performance relative to private scratch, the full binary64 domain and degree-five workspace sizes are open.

## Migration experiments

1. **Warp edge flipping.** Replace only the strict incircle decision first. Compare on a cocircular square, one-ULP displacements on either side and the existing elastic-shape example. Record flip count, CCW faces, local Delaunay legality and the nonzero reference-area threshold. Exact ties can admit multiple legal triangulations. [Warp tests][flip-tests] · [application][elastic]
2. **ffHull.** Compare scalar exact visibility and cone signs with the existing growth/flip kernels on scans, near planes, repeated sites and lifted circles. Check support faces and boundary policy, rank pivots using the existing magnitude and report retry/joggle counts. Record queries in their actual control-flow order for the cooperative and unfused variants. [Growth][grow] · [hull benchmarks][ffbench]
3. **Warpower.** Compare the signed adapter with the current certified constructor, projected contact tests and all-site weighted clipping relation. Use random sites, structured grids, exact cospheres and the refined-hand fixture. Exercise nonzero weights, common weight shifts, sign-reversing swaps, zero weights versus unweighted, and invalid inputs. Compare signs and signed magnitude estimates against integer/rational determinants formed from original bits. Exercise the physical-volume conversion on ordinary, nearly flat and exactly coplanar cells, and check the caller's topology and symbolic ordering. [Predicate tests][wp-tests] · [certificate][certificate]

**Migration outcomes.** With the exact decision, the edge flipper called the scalar incircle predicate after its convexity checks. A square left its original diagonal in place. Moving the query horizontally by `+2^-149` flipped it and `-2^-149` preserved it. The old incircle returned zero for both displacements. The existing reference-area threshold and CUDA graph replay tests passed. The headless elastic-shape application ran two iterations at resolution 8 with remeshing every iteration. `delaunay_edge_flip` currently ships with `incircle_approx` instead, because certifying exact ties slowed it on structured meshes.

A 48 × 48 grid (4,608 triangles) took 0.233 ms with the old flipper and 0.232 ms with the exact decision. Both made zero flips. With uniform jitter of ±0.15 both made 1,157 flips, took 0.330 and 0.328 ms, and left zero rationally illegal interior edges. The paired old/new 95% intervals were [0.999, 1.044] and [0.993, 1.026], respectively. These runs included restoring index connectivity before each operation.

The projected segment–triangle orientation has its own counterexample. For `a=(1,1)`, `b=(2,2)` and `p=(±2^-149,0)` the existing projected calculation gives two zeros, and `orient2d` gives opposite signs. Its surrounding algorithm also uses determinant magnitudes and nonzero tolerances. An exact intersection contract would have to cover those comparisons. [Projected intersections][intersect]

On Warpower's refined-hand fixture the signed adapter negated both the orientation and sphere conventions. The original and adapted constructors recovered 2,164 tetrahedra on the first run and on workspace reuse, with four facet rounds, zero symbolic attempts and the fixture's canonical connectivity SHA-256 `5afe7b39616291d92900c44b67f965d1b955f11cf2f7d34a0dc8ca9e10ca635a`. Both rejected an injected NaN with zero output cells and recovered the reference connectivity after the sites were restored. Across 11 alternating warm workspace runs, median construction time fell from 242.0 ms to 132.8 ms with the scalar signed-estimate adapter. The paired speedup was 1.81× (95% interval 1.79–1.85). [Warpower fixture and expected connectivity](https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/tests/data/hand-refined384.json)

A local ffHull adapter used exact orientation for visibility, reflex and same-side decisions only when all four sites round-tripped through binary32. It retained FP64 for other inputs, magnitude ranking, thresholds and constructed points outside that domain. On the refined hand, a Gaussian cloud, a thin cloud, repeated sites and a lifted integer circle, both paths matched Qhull's support vertices and required zero joggle retries. The resulting vertex counts were 22, 37, 37, 37 and 9 respectively. This validates the migration on that input subset. The [direct FP64 experiment](#direct-fp64-replacement-in-ffhull) covers general finite binary64 sites. [ffHull source][grow]

### cuACD's cooperative hull

cuACD's Bullet-derived divide-and-conquer hull uses fixed-width integer geometry. It centers its FP32 input cloud, permutes the axes, scales each nonzero axis span to about 10,216 grid units and truncates to integers. Sorting, equality and the merge use those grid coordinates. Mesh extraction copies the selected vertices' original FP32 coordinates. Distinct input features can therefore become exactly coplanar on the grid. [Coordinate conversion](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L1351-L1409) · [Mesh extraction](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L1257-L1274)

| Hull decision | Arithmetic in cuACD | Fit for Warp |
| --- | --- | --- |
| Projected upper and lower tangents | Integer comparisons of coordinates and cross-multiplied XY slopes, with different strict and inclusive rules at ties. | For a hull of the original FP32 sites, use scalar `orient2d` on the corresponding projected axes and preserve the vertical, collinear and duplicate cases. [Tangent walk](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L626-L738) |
| Gift-wrap edge selection | Each end of the bridge scans its edge ring and ranks signed cotangents. cuACD compares two ratios of 64-bit integers by forming 128-bit cross-products. Equal angles trigger edge-ring ordering and coplanar endpoint advancement, including further projected dot and slope comparisons. | Keep this arithmetic for a grid-compatible port. An original-site port can express ordinary candidate comparisons with `orient3d`, as derived below. Zero denominators, coplanar advancement and endpoint ordering still need explicit rules. [Ratio comparison](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L112-L136) · [Edge selection and ties](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L402-L474) · [Coplanar walk](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L497-L617) |
| Large-cloud prefilter | Above 1,024 points, FP32 dot products select extrema along 40 directions. cuACD builds their rough hull, uses its FP32 vertex centroid to orient cached FP32 face planes, then retains points strictly outside any face and appends the rough-hull vertices. | This is the clearest original-site `orient3d` use. For an outward-wound triangle, outside means `orient3d(a,b,c,p) < 0`. A conservative filter can keep uncertain points for the final hull. Safe culling requires a valid inner hull with consistent face orientation on the tested coordinates. [Extreme selection](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/kdop_hull.cuh#L90-L179) · [Face tests and compaction](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/kdop_hull.cuh#L235-L335) |

**Why orientation can order two finite cotangents.** Write the bridge as `s = b−a`, the previous direction as `r`, and `u = r×s`. For each candidate edge direction `t`, cuACD forms `N = t·(s×u)` and `D = t·u`. If the candidates end at `p` and `q`, the vector triple-product identity gives `N_p D_q − N_q D_p = −|u|² s·((p−a)×(q−a))`. The right-hand side has Warp's `orient3d(a,b,p,q)` sign for nonzero `u`. The order of the ratios also depends on the signs of both denominators. Either endpoint of the bridge can be the origin of a candidate direction. Adding a multiple of `s` leaves both dot products unchanged. This derivation covers the finite comparison only. [Implemented directions and comparison](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L879-L919)

**Checked on CUDA.** Take `a=(0,0,0)`, `b=(1,0,1)`, `c=(0,1,0)` and `q=(½,½,½+h)`. The exact signed determinant in Warp's convention is `−h`. At `h=2⁻¹²`, upstream's unmodified hull kernel returned four vertices and four triangles. At `h=2⁻²⁴`, one FP32 ulp above ½, it returned three vertices and two triangles with error code zero. On the grid, the fourth point lies on edge `bc`. Warp returned −1 in both cases, agreeing with a rational determinant of the input floats. The check used NVCC 13.2.78 and Warp NVRTC 13.2 on Blackwell. [Upstream kernel exercised](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/test_hull_dandc.cu#L23-L58)

One CUDA warp handles a hull in 16 independent two-lane groups followed by four merge rounds. Ring walks have different lengths, and the prefilter exits its face loop per point. Scalar predicates fit those call sites. A block-cooperative predicate would require a converged call across all lanes, including padded and already-finished lanes. The performance comparison for a future port should include cuACD's cheap cached-plane test and its fixed-width integer merge. [Pair scheduling](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/hull_dandc.cuh#L1587-L1627)

Of Warp's six families, only the two orientations appear geometrically in this hull. Elsewhere in the decomposition, the cap triangulator tests projected triangle containment with an explicit FP32 tolerance, and the hull-volume calculation sums signed tetrahedron magnitudes. Those callers need their tolerance and magnitude semantics preserved. [Cap containment](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/plane_cut.cuh#L97-L109) · [Volume reduction](https://github.com/eliphatfs/cuacd/blob/8aa697953cf00d97bd84af61c330dadc42f99383/cuda/mesh_volume.cuh#L20-L56)

## Benchmarking

For each alternative, the goal is to **demonstrate a concrete robustness gap for the proposed API or outperform the alternative at the same contract**. Make that decision per predicate, input precision, device and caller. An alternative with a narrower numeric domain still provides a performance target wherever both implementations give the required result. If a qualifying alternative matches or beats Warp, report that outcome and retain it as the target.

The [Shewchuk Revisited replay](exact-predicate-revisited.md) checks the public APIs against an independent integer oracle and measures all four schedules on the original synthetic and Delaunay call streams.

Use these measurements to document when callers should try each schedule. Callers know whether they need a sign inside the current kernel, whether every lane can participate, and whether they can batch retries. Keep the schedule an explicit caller choice and use representative timings to refine the [caller guidance](../docs/user_guide/execution_and_performance/geometric_predicates.rst).

### Implementations to compare

| Alternative | Predicates and runs |
| --- | --- |
| Existing Warp geometry and fork branches | Measure the FP32 signed-area and incircle decisions in Delaunay and the projected orientation and plane tests in intersection. Preserve the caller's tolerance, boundary and magnitude policies in the end-to-end runs. [Edge flips][flips] · [intersection benchmarks][branch-intersect] |
| warp-ffHull | Compare raw FP64 orientations, filtered `o3d_sign` with symbolic tie-breaking, and the rounded lift used for 2D Delaunay. Check the geometric sign before perturbation. Time the full hull with its validation and retries. [Predicates][ffpred] · [lifted hull][lift] · [benchmarks][ffbench] |
| Warpower | For finite FP32 sites, compare projected 2D orientation, 3D orientation, ordinary and weighted sphere tests. Run the current filtered dyadic-integer path, the earlier fixed-capacity expansion and the specialized unweighted filters with their exact continuation. Include repeated queries against one prepared tetrahedron. [Contact][contact] · [integer predicates][integer-preds] · [earlier expansion][expansion] · [prepared filters][bounded] |
| Nick Leaf's `mesh-experiments` (native C++/CUDA) | Compare `orient2d`, `orient3d`, `incircle` and `insphere` through the scalar callable in `pc_shewchuk.cuh` and the split and fused drivers in `benchmarks/predicates/`. For an embedded cooperative call, include the work to gather each owner's operands and return its answer. Record group width, workspace bytes and any finite inputs the expansion refuses. Compare its floating-point return by sign. Use Warpower for the `insphere_weighted` GPU comparison. |
| Shewchuk's original C and Shewchuk Revisited (CPU) | Run the four unweighted predicates. Compare the original adaptive expansion, Revisited's guarded expansion/integer routing, and its experimental FP32 filters and alternative integer routing. Use the same host inputs, thread count and required arithmetic settings for each. [Original predicates][shewchuk-c] · [Revisited][cpp-ledger] · [FP32 filters][cpp-float] · [integer routing][retire] |
| CGAL exact-predicates kernel (CPU) | Compare its four-point oriented power-circle and five-point oriented power-sphere predicates using the original site coordinates and weights. Their respective preconditions require three noncollinear defining sites in 2D and four noncoplanar defining sites in 3D. Use the rational determinant for singular bases. [Kernel][cgal-kernel] · [power circle][cgal-circle] · [power sphere][cgal-power] |

### Robustness and timing

1. **Qualify the result.** Use an independent integer or rational determinant built from the original coordinate and weight bits. Normalize each implementation's winding convention. Exercise exact ties, one-ULP perturbations on both sides, repeated sites, subnormals and wide exponent spreads. Include coincident sites with unequal weights. Check each certified filter sign and the final answer after every retry. An uncertain filter result is valid if the continuation resolves it. Save the input bits, expected and observed results, revision and compiler flags for each wrong sign, false zero or unresolved in-domain case. Record documented preconditions separately. Pair finite tests with the implementation's range and rounding argument before claiming exactness. For an estimate, also check determinant units and report magnitude error against the oracle.
2. **Time the caller's operation.** Replay identical input bits and ordering from the migration experiments. Vary batch size and difficulty from all easy to all difficult, and compare scattered with clustered failures at the same incidence. Measure scalar, unfused and cooperative schedules with the same fallback to isolate scheduling cost. For batches, include queue reset, launches, final scatter and any layout conversion the caller requires. For embedded predicates, time the containing kernel. Record cold compilation separately and include warm graph replay where the caller uses it.
3. **Report the comparison.** For each workload, give absolute times and the paired ratio `baseline time / Warp time` on the same hardware. Alternate warmed runs, report the median ratio and a 95% confidence interval, and claim a speedup only when the interval lies above one. Report filter acceptance, full-exact calls, retries per block and peak scratch alongside the time. Use registers, spills, occupancy and queue traffic to explain crossovers. Keep the fastest qualifying alternative visible for each workload, including workloads where Warp loses.

### Measurements

The [CUDA 13.2 timing refresh](exact-predicate-timings.md) reports the current implementation across both input precisions, CPU and CUDA, execution schedules, native alternatives and application callers. The measurements below record the earlier implementation stages.

The benchmark harnesses and measurement CSVs are not part of the Warp repository. They are kept on the development branch at [alecjacobson/warp@9a90af93c](https://github.com/alecjacobson/warp/tree/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments), and the `tools.experiments` commands in this document run from a checkout of that commit.

The 84 CPU and CUDA unit tests exercise all four combinations of caller `fast_math` and `fuse_fp`. An additional 2,049 cases per family used uniformly sampled finite binary32 bit patterns, with every fifth query repeated. Scalar, forced expansion and cooperative results agreed with independent rational determinants on both devices for all 12,294 inputs. With the earlier FP64 `*_with_estimate` functions, the largest observed relative error of a nonzero estimate on the 67-case per-family regression corpus was `1.18e-10` (incircle), the sign was exact throughout, and the physical-volume adapter `-estimate / 6` agreed with Warpower on an ordinary tetrahedron, the nearly flat signed fixtures and exact zero. The unit tests check the estimate of the base call on the same corpus. Where no floating-point stage certifies the sign, an FP64 estimate equals the correctly rounded determinant, and an FP32 estimate equals the determinant narrowed to binary32 to a relative `1e-6`. The tests also check that nonfinite sites and weights give an invalid result under all four combinations of `fast_math` and `fuse_fp`. Each `_approx` gradient also matched the polynomial derivative on an integer-coordinate fixture. [Regression tests](../warp/tests/geometry/test_predicates.py) · [Rational oracle](../warp/tests/geometry/_predicate_reference.py)

**Batch setup.** Timings use 8,192 calls unless specified. Ordinary sites and weights come from a seeded Gaussian generator. A 1% mixture replaces 82 scattered calls. `rotated` uses randomly translated and power-of-two-scaled lattice circles or spheres, and coplanar or collinear sites for orientation. `residual` displaces a planar or spherical query by `±2^-149` to demand opposite nonzero signs. `box` exercises the alternative lift on rectangular and cuboid corners. Measurements include the launch or host-call boundary, reductions to a sign, queue reset and scatter where applicable. Buffers are reused. CUDA times include stream completion. Runs alternate after warmup. The confidence intervals are percentile bootstraps of paired median time ratios. The GPU is an RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb, SM 120, with driver 13.2. Warp used NVRTC 13.2 for the [Nick Leaf comparison](#native-cuda-benchmark-with-nick-leaf) and NVRTC 12.9 for the other CUDA tables. CPU runs use a single thread on an AMD EPYC 9B45 in a four-CPU-quota cgroup. During the pinned native CPU comparison the cgroup recorded 0 throttled periods and 0.0 ms of throttled CPU time.

#### One call for the sign and the estimate

Each row compares the base call, which returns `(sign, estimate, valid)`, with the earlier design, which had a call returning an `int32` sign and a separate `*_with_estimate` call returning a struct with the sign and an FP64 estimate. Both ran on the RTX PRO 6000 Blackwell MIG 1g.24gb with NVRTC 13.2. An easy batch holds 1,048,576 queries that the first floating-point stage certifies. An expanded batch holds 4,096 queries that all reach the exact expansion. Three processes per design alternated under the exclusive GPU lock, and each timed 15 synchronized launches per kernel. A sign kernel stores the sign. A validity kernel stores the sign where `valid` is true. An estimate kernel stores the sign and the estimate. The table gives ratios of median times.

| Predicate | Sites | Sign, easy, new / earlier | Sign with `valid` read, easy, new / earlier sign | Estimate, easy, new / earlier | Estimate, expanded, new / earlier | Estimate / sign, expanded |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `orient2d` | FP32 | 1.01 | 1.22 | 0.61 | 1.01 | 1.19 |
| `orient2d` | FP64 | 1.00 | 1.04 | 0.82 | 1.00 | 2.64 |
| `orient3d` | FP32 | 1.00 | 1.04 | 0.60 | 1.00 | 1.08 |
| `orient3d` | FP64 | 1.00 | 1.01 | 0.84 | 1.00 | 1.87 |
| `incircle` | FP32 | 1.00 | 0.99 | 0.47 | 1.00 | 1.06 |
| `incircle` | FP64 | 1.00 | 1.00 | 1.00 | 0.99 | 1.85 |
| `incircle_weighted` | FP32 | 1.00 | 1.04 | 0.52 | 1.00 | 1.04 |
| `incircle_weighted` | FP64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.58 |
| `insphere` | FP32 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 |
| `insphere` | FP64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.03 |
| `insphere_weighted` | FP32 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 |
| `insphere_weighted` | FP64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 |

A sign-only kernel, which ignores the estimate and `valid`, took between 0.98 and 1.02 of the earlier time over the easy, 1% and fully expanded batches. It compiled to the same stack size as before and to the same register count, except for the circle predicates, which moved by -5 to +2 registers. Reading `valid` costs up to 4% on easy batches, and 22% for FP32 `orient2d`, whose easy batch is the cheapest of all at about 30 ps per query. On the other batches it costs between -3% and +5%. A kernel that requests an estimate compiles to within two registers of what `*_with_estimate` did: 64 to 138 registers for FP32 sites and the 255-register maximum for FP64 sites.

Where the base call certifies its sign in the input precision, the estimate is that stage's determinant, which makes the easy estimate faster than before for both orientations and the FP32 circle tests. An expanded query pays for converting the exact result, as it did before.

On one core of the AMD EPYC 9B45, with two alternating processes per design, the sign-only ratio was between 0.94 and 1.03, inside the 0.87 to 1.06 spread of a control kernel whose code did not change.

Two intermediate revisions returned a single float in place of the tuple. With a `wp.float32` for every overload, the estimate needed a clamp to keep its sign exact, which made the easy FP64 estimate of the circle and sphere predicates 4 to 10% slower, and FP64 determinants saturated at the binary32 limits. With a float in the precision of the sites, converting an FP64 sign back to an integer cost up to 4% on easy batches.

#### Tile arguments for the block-cooperative calls

The `tile_` calls take one tile per site and weight and return tiles, like Warp's own tile operations. An earlier revision took each lane's values, built the tiles inside the call and returned the lane's sign. Both ran on the RTX PRO 6000 Blackwell MIG 1g.24gb with NVRTC 13.2 at a block width of 32, on batches of 8,192 calls: an easy batch, a batch in which 1% of the calls need the expansion, and a batch in which every call does. Three processes per revision alternated under the exclusive GPU lock, and each timed 21 replays of a captured graph per kernel. A scalar kernel whose code did not change served as the control and took between 0.98 and 1.08 of its earlier time.

| Call | Tile form / earlier form, over the six families, both precisions and three batches |
| --- | ---: |
| `tile_<family>(..., active)`, one query per lane | 0.97 to 1.02 |
| `_tile_<family>_slow_expansion(...)`, one query per block from a caller's queue | 0.99 to 1.02 |

Both ratios are divided by the control's. Each kernel compiled to the same register count and stack size as before and returned the same signs. Passing a tile of `True` values in place of the caller's mask took between 0.99 and 1.03 of the time with the mask, so `active` stays a required argument. On one core of the AMD EPYC 9B45, with two alternating processes per revision, the two calls took 0.66 to 1.03 and 0.90 to 1.01 of the earlier time, and the control 0.81 to 1.04.

Each family keeps two tile functions, the public per-lane call and the private one for a queue. Serving a queue through the per-lane call, with only the first lane active, was up to 26% slower on batches in which every call needs the expansion.

The tile calls are generic over the type of their tiles, and Warp instantiates them once for each tile shape. One process can therefore call them at several block widths, for example on the CPU and on a CUDA device.

#### Scalar stages and the estimate in the tile calls

The `tile_` calls take each lane through the stages of the scalar call and return its three values as tiles. In the revision before, they started at the FP64 filter and returned a tile of signs. Both revisions ran on the RTX PRO 6000 Blackwell MIG 1g.24gb with NVRTC 13.2 at a block width of 32. Three processes per revision alternated under the exclusive GPU lock, and each timed 41 replays of a captured graph per kernel. Each rotation held one pair of kernels that take the same arrays, in shuffled order: the scalar and the tile call for the signs, or one call with and without the estimate. On the batches of a million calls a kernel's time depends on the kernel that ran before it. The scalar FP32 `orient2d` kernel takes 25 µs after itself and 38 µs after the kernel that also stores the estimates, which in turn takes 47 µs after itself and 27 µs after the sign-only kernel. A rotation over all four kernels therefore misstates the sign-only times of those batches, and no rotation gives the cost of the estimate on them. The scalar kernel, whose code is the same in both revisions, took between 0.98 and 1.01 of its earlier time over the 42 batches. Every kernel returned the same signs in both revisions.

**Signs.** Median microseconds for an easy batch of 1,048,576 calls, which the first stage certifies where a family has one. Bold marks the faster of the two tile revisions. The scalar call is the reference that a tile call can approach on a batch without retries:

| Predicate | Sites | Scalar (reference) | Tile, before | Tile, now | Now / before |
| --- | --- | ---: | ---: | ---: | ---: |
| `orient2d` | FP32 | 25.0 | 131.4 | **54.8** | 0.42 |
| `orient2d` | FP64 | 154.9 | 156.0 | **155.5** | 1.00 |
| `orient3d` | FP32 | 155.5 | 268.7 | **156.1** | 0.58 |
| `orient3d` | FP64 | 289.8 | 291.8 | **289.1** | 0.99 |
| `incircle` | FP32 | 109.2 | 266.3 | **109.8** | 0.41 |
| `incircle` | FP64 | 268.9 | **272.5** | 272.6 | 1.00 |
| `incircle_weighted` | FP32 | 156.0 | 339.4 | **156.5** | 0.46 |
| `incircle_weighted` | FP64 | 343.9 | 348.2 | **347.8** | 1.00 |
| `insphere` | FP32 | 505.3 | **514.6** | 514.9 | 1.00 |
| `insphere` | FP64 | 606.6 | **525.5** | 525.7 | 1.00 |
| `insphere_weighted` | FP32 | 598.2 | **610.2** | 610.3 | 1.00 |
| `insphere_weighted` | FP64 | 725.1 | 626.6 | **626.6** | 1.00 |

The FP64 circle tests and both precisions of the sphere tests have no first stage, and their tile calls did not change. With the coordinates scaled out of the first stage's exponent window, so that it declines every call, the tile call took between 1.00 and 1.03 of its earlier time for five of the six families that have the stage, and 1.31 for FP64 `orient3d` (291.9 to 381.6 µs; the scalar call takes 467.5 µs). A batch in which 1% of the calls need the expansion took 0.98 to 1.01 of its earlier time over the twelve pairs of family and precision, and a batch of 256 calls that all need it 1.00 to 1.01, so the synchronization that ends each shared expansion has no measurable cost. Every sign-only kernel kept its stack size, and its register count stayed the same or fell: FP32 `orient2d` (46 to 42), FP64 `orient2d` (60 to 58).

On the easy batch the tile call now takes 1.00 to 1.02 of the scalar time, with two exceptions. For the FP64 sphere tests it takes 0.87 and 0.86. For FP32 `orient2d`, the cheapest test, it takes 2.2 times as long, because the fixed cost of a tile call is visible there. A scalar kernel launched in 32-thread blocks takes 36.7 µs against 25.0 µs in 64-thread or wider blocks, and 40.1 µs through `wp.launch_tiled()`. The reduction that asks whether any lane retries brings it to 41.8 µs, and the scan that gives each lane its index in the block to 53.9 µs. With 64-thread blocks the tile call takes 46.8 µs. The same scan and reduction added to the scalar FP32 `orient3d` kernel change its 156 µs by less than 1 µs. Asking whether any lane retries before the scan, with one more reduction, took the `orient2d` batch from 54.6 to 49.1 µs. It left the other batches without retries at 0.95 to 1.00 of their time and those with retries at 0.99 to 1.03, and is not adopted.

**Estimates.** On a batch without retries the estimate adds no arithmetic: a certified lane returns the value that its certifying stage computed. What such a batch of a million calls costs more is the second output array of the benchmark kernel, which the rotation cannot separate from the order of the kernels, so no ratio is given for it. With retries, on batches of 8,192 FP32 or 1,024 FP64 calls of which 1% need the expansion and of 256 calls that all need it, the time of the tile call with `estimate=True` over the time of the tile call for the signs is:

| Predicate | Sites | 1% need the expansion | All need the expansion |
| --- | --- | ---: | ---: |
| `orient2d` | FP32 | 1.30 | 2.47 |
| `orient2d` | FP64 | 1.85 | 3.08 |
| `orient3d` | FP32 | 1.31 | 2.01 |
| `orient3d` | FP64 | 1.72 | 2.36 |
| `incircle` | FP32 | 1.34 | 1.64 |
| `incircle` | FP64 | 1.65 | 1.99 |
| `incircle_weighted` | FP32 | 1.24 | 1.45 |
| `incircle_weighted` | FP64 | 1.60 | 1.88 |
| `insphere` | FP32 | 1.08 | 1.10 |
| `insphere` | FP64 | 1.16 | 1.19 |
| `insphere_weighted` | FP32 | 1.06 | 1.08 |
| `insphere_weighted` | FP64 | 1.14 | 1.17 |

A lane that needs the expansion converts the shared digits, and its block waits for it. When every call needs the expansion, the conversions of a block run one after another and the estimate costs up to 3.08 times the signs (FP64 `orient2d`). The scalar call is the faster one on such a batch with or without the estimate. With 1% of the calls in need of the expansion, in median microseconds per batch:

| Predicate | Sites | Scalar, signs | Scalar, estimate | Tile, signs | Tile, estimate |
| --- | --- | ---: | ---: | ---: | ---: |
| `orient2d` | FP32 | **11.5** | **14.0** | 12.3 | 15.9 |
| `orient2d` | FP64 | **14.7** | **26.8** | 16.4 | 30.3 |
| `orient3d` | FP32 | 19.2 | **21.8** | **18.0** | 23.6 |
| `orient3d` | FP64 | 23.9 | **38.2** | **23.1** | 39.7 |
| `incircle` | FP32 | 32.8 | **36.0** | **26.9** | 36.2 |
| `incircle` | FP64 | 42.1 | 64.0 | **30.6** | **50.7** |
| `incircle_weighted` | FP32 | 40.1 | 43.0 | **28.0** | **34.8** |
| `incircle_weighted` | FP64 | 48.5 | 73.8 | **34.2** | **54.7** |
| `insphere` | FP32 | 313.1 | 309.1 | **137.5** | **148.9** |
| `insphere` | FP64 | 358.4 | 462.1 | **93.1** | **107.7** |
| `insphere_weighted` | FP32 | 412.4 | 409.5 | **125.3** | **132.9** |
| `insphere_weighted` | FP64 | 982.5 | 1020.8 | **102.1** | **116.7** |

Bold marks the faster call for the signs and the faster call for the estimate.

A tile kernel with the estimate compiled to between 50 and 122 registers and to the stack of its sign-only kernel, 48 to 640 bytes per thread. The FP64 scalar kernels with the estimate compiled to 255 registers and 4.7 to 10.2 KB of stack. The owner reads the shared digits in place for this reason. A first version copied them into every lane and converted the owner's copy with the scalar code. Its FP64 kernels compiled to 255 registers and 2.7 to 6.5 KB of stack. Its estimate cost up to 2.57 times the signs with 1% of the calls in need of the expansion and up to 4.30 times with all of them, where the version that reads in place costs 1.85 and 3.08.

On one core of the AMD EPYC 9B45, where a block is one lane wide, two processes per revision alternated. The sign-only tile call took 0.56 to 0.76 of its earlier time on the easy batch for the six pairs with a first stage and 1.06 to 1.19 when the stage declines every call. The estimate cost 0.97 to 1.56 times the signs on the batches with retries, and the control took 0.89 to 1.10 of its earlier time. With no other lane to share an expansion with, the tile call takes 0.97 to 4.28 of the scalar time on the easy batch. In the unit tests and in a comparison on extreme inputs, every tile estimate is bit-identical to the scalar estimate of the same sites on both devices.

#### Caller compiler-flag timings

The original scheduling and native-comparison tables use Warp’s defaults, `fast_math=False, fuse_fp=True`. The [arithmetic](#implemented-arithmetic) preserves signs under all four settings. The FP64 filter’s error bound allows either one or two roundings for a multiply-add, subnormal FP32 inputs are widened from their bits, and the uncertain path computes the sign in integer arithmetic. This guarantee applies to the coordinate and weight bits that reach the predicate. Caller arithmetic that computes those inputs can itself change with compiler settings.

The following CUDA experiment varies the calling kernel’s options with the input bits, launch shape and implementation fixed. Values are median µs per 8,192 calls. Each of 31 paired rounds timed one warm graph replay of 16 consecutive launches per configuration in seeded random order, including synchronization, then divided by 16. The `1%` rows contain 82 scattered nonzero residuals. All configurations returned the same signs. The CPU quota was four cores, with no cgroup throttling during these runs. [Flag benchmark](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/benchmark_predicates.py)

| Predicate and schedule | Residuals | Both off | Fusion only (default) | Fast math only | Both on |
| --- | ---: | ---: | ---: | ---: | ---: |
| `orient2d` scalar | 0% | 3.37 | 3.29 | 3.38 | 3.30 |
| `orient2d` scalar | 1% | 5.06 | 4.99 | 5.07 | 4.99 |
| `incircle` scalar | 0% | 5.42 | 4.77 | 5.43 | 4.78 |
| `incircle` scalar | 1% | 26.65 | 26.00 | 26.64 | 25.91 |
| `incircle_weighted` scalar | 0% | 6.26 | 5.64 | 6.24 | 5.59 |
| `incircle_weighted` scalar | 1% | 35.20 | 34.57 | 35.21 | 34.39 |
| `orient3d` scalar | 0% | 5.25 | 4.96 | 5.24 | 4.97 |
| `orient3d` scalar | 1% | 13.75 | 13.40 | 13.68 | 13.40 |
| `insphere` scalar | 0% | 9.54 | 7.59 | 9.45 | 7.53 |
| `insphere` cooperative (32 lanes) | 0% | 7.96 | 6.70 | 7.97 | 6.74 |
| `insphere` scalar | 1% | 313.89 | 311.87 | 313.52 | 311.59 |
| `insphere` cooperative (32 lanes) | 1% | 131.08 | 131.27 | 131.47 | 130.88 |
| `insphere_weighted` scalar | 0% | 10.69 | 8.76 | 10.63 | 8.78 |
| `insphere_weighted` scalar | 1% | 412.89 | 410.80 | 413.29 | 411.03 |

With fast math off, enabling contraction sped up ordinary scalar `insphere` by 1.25× (95% paired interval 1.25–1.26). With 1% residuals, the same comparison was 1.007× (1.006–1.008). At fixed fusion, enabling fast math changed median times by at most 1.2% across the tested CUDA predicates and schedules. The default is a good choice for these predicates on this GPU. On a pinned EPYC core, scalar `insphere` took 176.9–177.1 µs on ordinary inputs and 997–1,001 µs with 1% residuals across the four settings (21 rounds, zero cgroup throttling). Warp’s CPU compiler ignores `fast_math`. [Module options][options]

```sh
uv run -m tools.experiments.benchmark_predicates --compare-flags --count 8192 --hard 0 .01 --shape residual --repeats 31
```

#### Native CPU comparisons

Median microseconds per batch with 1% residuals. The ratio is the fastest listed alternative's time divided by scalar Warp time. Each alternative matched the rational regression corpus in its applicable domain. The original C predicates accepted binary64 widenings of the source FP32 bits. Revisited used main `a3a316f2`, D and C filters from `35c2fa4e` with main as their exact continuation, and integer routing from `64a71bed`. C includes computing the narrowing origin for each call. CGAL 5.4 used its exact-predicates/inexact-constructions kernel on nonsingular defining simplices. Nick's host scalar used the uploaded `pc_shewchuk.cuh`, SHA-256 prefix `e820cbcc1240`. These procedure timings include the reference API's input conversion. [Revisited][cpp-ledger] · [CPU filter experiment][cpp-float] · [CGAL][cgal-kernel]

| Predicate | Warp | Original C | Revisited | D | C | Integer routing | Nick | CGAL | Best alternative / Warp, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| orient2d | 51.9 | 171.4 | 36.5 | 477.8 | 374.2 | 36.7 | 3,152.5 |  | 0.710 [0.612, 0.746] |
| orient3d | 150.7 | 383.6 | 66.6 | 523.9 | 816.8 | 65.7 | 10,118.0 |  | 0.437 [0.431, 0.438] |
| incircle | 174.4 | 338.8 | 93.1 | 427.5 | 632.3 | 83.5 | 11,699.5 |  | 0.480 [0.471, 0.484] |
| insphere | 1,026.0 | 599.3 | 219.1 | 644.5 | 1,187.6 | 215.1 | 11,132.2 |  | 0.211 [0.210, 0.214] |
| incircle_weighted | 229.7 |  |  |  |  |  |  | 373.2 | 1.645 [1.595, 1.660] |
| insphere_weighted | 1,229.6 |  |  |  |  |  |  | 229.7 | 0.186 [0.185, 0.190] |

On rotated lattice ties, the zero certificate brings the weighted Warp circle and sphere down to 98 and 194 µs. CGAL took 271 and 145 µs respectively on those same inputs. Revisited remains the CPU performance target for the unweighted predicates, particularly when a nonzero residual reaches the degree-five fallback.

#### CUDA scheduling

The following medians are microseconds for the same 8,192 inputs with 82 scattered residuals. All 82 reached expansion in every row. The split launch includes clearing its counter, enqueueing, dispatching over the queue capacity and scattering the answers. The collective uses a 32-lane block. Ratios compare paired scalar and cooperative times over 11 runs.

| Predicate | Scalar | Cooperative | Split | Max retries/block | Scalar / cooperative [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| orient2d | 18.4 | 20.4 | 29.8 | 2 | 0.90 [0.88, 0.93] |
| incircle | 39.8 | 34.9 | 46.9 | 3 | 1.15 [1.12, 1.15] |
| incircle_weighted | 47.8 | 36.0 | 55.2 | 2 | 1.34 [1.31, 1.35] |
| orient3d | 26.8 | 26.4 | 37.3 | 2 | 1.05 [1.03, 1.08] |
| insphere | 326.5 | 146.7 | 380.9 | 3 | 2.22 [2.19, 2.25] |
| insphere_weighted | 424.2 | 134.3 | 501.5 | 2 | 3.15 [3.10, 3.20] |

For unweighted insphere with 82 scattered residuals, increasing the cooperative group from 32 to 64 lanes reduced batch time from 146.7 to 113.8 µs. The scalar call took 325.1 µs in the 64-lane comparison, giving a paired speedup of 2.85× (95% interval 2.78–2.87). The [matched CUDA 13.2 comparison](#native-cuda-benchmark-with-nick-leaf) below times the same distribution against Nick’s split driver.

With ordinary weighted-sphere inputs the filter accepted all 8,192 calls. Scalar and cooperative took 22.1 and 22.4 µs. With all calls difficult they took 3.15 and 3.00 ms. The lattice certificate accepted all the injected circle/sphere ties in the rotated dataset. On a captured 65,536-call weighted-sphere batch with 655 scattered residuals, scalar, cooperative and split took 2.08, 0.359 and 2.38 ms. Clustering the same 655 difficult calls raised the maximum retries per group from 3 to 32 and cooperative time to 1.53 ms. The scalar/cooperative ratio fell from 5.89 [5.67, 6.10] to 1.53 [1.53, 1.53].

For weighted sphere the driver reports 122 registers per thread for both the 256-thread scalar kernel and the 32-thread collective. The latter uses 3,056 bytes of shared memory per block, including 480 bytes of expansion digits and operand exchange. Thread-local memory fell from 1,080 to 600 bytes. Both have a driver occupancy limit of one third of the SM's supported threads. For orient2d the corresponding local sizes are 200 and 48 bytes, and maximum occupancies are 100% and 50%. These are compiled resource limits. They do not measure the number of spilled loads executed. CPU block execution with 16, 32 and 64 lanes also passed rational checks for partial blocks and multiple owners.

#### Native CUDA benchmark with Nick Leaf

With **NVRTC 13.2 for Warp and NVCC 13.2.78 for Nick**, Nick’s split driver was **4.56× faster than Warp’s two-pass driver with scalar retries** and **1.38× faster than 64-lane cooperative Warp** on 8,192 unweighted `insphere` calls with 82 scattered nonzero residuals. All five implementations matched an independent rational determinant on every input. The [cooperative retry measurements](#cooperative-retries-on-the-split-queue) use the same queue with a block working on each sphere.

Each of 31 paired rounds timed the five warmed implementations in randomized order, including stream completion. Both split paths start with the same resident FP32 sites, reuse their buffers, clear their device counters and scatter exact int32 signs. Warp filters all 8,192 queries and enqueues the uncertain indices. Its second kernel launches over the queue capacity and runs one scalar `_insphere_slow_expansion` per queued index. Nick’s timing includes packing FP64 columns, filtering, a fixed grid of 32 blocks with four lanes cooperating per queued sphere, and converting the output to signs. Both queued exactly 82 indices. Neither reads the queue length back to the host between kernels.

| Implementation | Median µs per 8,192 calls | Nick’s speedup (95% paired interval) |
| --- | ---: | ---: |
| Nick Leaf, split CUDA driver | 81.7 | baseline |
| Warp unfused, filter + scalar expansion | 374.5 | 4.56× (4.52–4.62) |
| Warp scalar | 321.7 | 3.93× (3.89–3.96) |
| Warp cooperative, 32 lanes | 145.3 | 1.78× (1.76–1.79) |
| Warp cooperative, 64 lanes | 113.2 | 1.38× (1.37–1.40) |

##### Split against split

The ratio below is paired Warp split time with scalar retries divided by Nick’s split time. Values above one favor Nick. On rotated sphere ties, Warp’s filter certified every zero while Nick’s filter queued 82 expansions. All signs matched the oracle on every batch.

| Predicate and 1% mixture | Warp queued | Nick queued | Warp split (µs) | Nick split (µs) | Warp split / Nick split (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `orient2d`, nonzero residuals | 82 | 82 | 29.6 | 28.3 | 1.08× (1.05–1.10) |
| `orient3d`, nonzero residuals | 82 | 82 | 38.0 | 39.0 | 0.98× (0.97–0.99) |
| `incircle`, nonzero residuals | 82 | 82 | 45.5 | 45.2 | 1.02× (1.00–1.03) |
| `insphere`, nonzero residuals | 82 | 82 | 374.5 | 81.7 | 4.56× (4.52–4.62) |
| `insphere`, rotated ties | 0 | 82 | 30.7 | 42.2 | 0.72× (0.72–0.73) |

Both compilers targeted `sm_120`. Warp used its default caller options and a CUDA 13.2 kernel cache. Native implicit contraction was disabled as required by Nick’s headers. Each run held an exclusive GPU reservation. The four-core CPU cgroup recorded 2.085 ms of throttling over the full `insphere` residual run and 8.003 ms over the `orient2d` run, including compilation and verification. It recorded zero over the other split comparisons.

**Effect of the native compiler.** With Warp fixed at NVRTC 13.2, rebuilding Nick’s driver with NVCC 13.4.92 gave 64.0 µs for Nick, 375.1 µs for unfused Warp and 113.1 µs for 64-lane cooperative Warp on the nonzero sphere residuals. Nick’s paired speedups were 5.86× (95% interval 5.81–5.90) and 1.76× (1.76–1.77) respectively. Both filters queued 82 cases and all 8,192 signs matched the oracle.

##### Cooperative retries on the split queue

The harness can now run cooperative retries for all four unweighted predicates supported by the native comparison. The measurements below are for `insphere`. The first split comparison above used a scalar expansion for every queued Warp query. The next run uses the same Warp filter kernel and queue with either a scalar retry or the block-cooperative retry, now `_tile_insphere_slow_expansion`. The latter launches 256 worker blocks, each taking one queue entry at a time in a grid-stride loop. Nick’s split `insphere` uses 256 four-lane subgroups across 32 blocks. A four-lane Warp worker here occupies its own block. Both designs keep the queue length on device. The Warp timers include queue reset, filter, retry launch and scatter. Nick’s timing also includes layout conversion.

Median µs per 8,192 queries on the Blackwell MIG slice, using NVRTC 13.2 and NVCC 13.2.78. All eight schedules, including scalar and embedded cooperative calls, ran in 31 randomized paired rounds per workload. Every sign matched the rational oracle. The cgroup recorded zero CPU throttling in these runs with a four-core quota.

| Inputs | Warp / Nick queued | Warp split, scalar retry | Warp split, 4 lanes | Warp split, 32 lanes | Warp split, 64 lanes | Nick split | Warp 64-lane time / Nick time (95% paired interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% nonzero residuals | 82 / 82 | 373.5 | 149.9 | 77.5 | 67.5 | 81.5 | 0.832 (0.829–0.837) |
| 1% exact sphere ties | 0 / 82 | 30.8 | 31.1 | 31.3 | 31.2 | 42.5 | 0.732 (0.724–0.734) |
| 100% nonzero residuals | 8,192 / 8,192 | 2,198.1 | 4,832.8 | 2,353.7 | 2,227.2 | 2,108.7 | 1.058 (1.053–1.062) |

On 82 nonzero retries, the 64-lane Warp split was 5.5× as fast as the scalar split by their median batch times. Nick’s time divided by the 64-lane time gave a paired speedup for Warp of 1.20× (95% interval 1.19–1.21). On the all-difficult batch, Nick was 1.06× faster (1.05–1.06). For the exact ties, the Warp filter resolved every case on the first pass.

With NVRTC held at 13.2 and Nick rebuilt with NVCC 13.4.92, the 1% nonzero case took 68.1 µs for the 64-lane Warp split and 63.9 µs for Nick. Nick was 1.06× faster (95% interval 1.06–1.07). The scheduling interface closes much of the sparse-retry gap with either compiler. Group width and the arithmetic inside each worker still affect throughput.

Run the head-to-head from the Warp checkout with Nick’s `sewchuck-bench-cleanup` sources. Select `--predicate orient2d`, `orient3d`, `incircle` or `insphere`. Use `--shape rotated` for the lattice ties. The runner reports both compiler versions, both queue counts, timings and paired intervals. [Benchmark runner](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/compare_mesh_insphere.py) · [CUDA adapter](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/mesh_insphere_split.cu)

```sh
uv run -m tools.experiments.compare_mesh_insphere --predicate insphere --mesh-experiments /path/to/mesh-experiments --nvcc /path/to/cuda-13.2/bin/nvcc --verify
```

##### Four-predicate comparison with both compilers at 13.2

Median microseconds per 8,192 calls with 1% scattered residuals, 15 randomized paired rounds. The first five timing columns start with the same FP32 array-of-structures data. Native fused and split include conversion to FP64 columns and conversion back to integer signs. The prepacked column uses resident FP64 columns. Warp’s collective uses 32 lanes. The native scalar callable used 1,024 grid-stride workers, each with a global workspace. The native drivers used 32 blocks, with fused group widths 2, 8, 8 and 16 and split fallback widths 2, 4, 4 and 4 in row order. Every implementation matched the rational oracle on each timed input. Nick’s scalar, fused and split drivers also passed the 67-case regression corpus per predicate.

| Predicate | Warp scalar | Warp collective | Native scalar | Native fused | Native split | Native split prepacked | Warp scalar / native split (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| orient2d | 19.0 | 20.7 | 76.1 | 72.0 | 27.9 | 23.6 | 0.68× (0.66–0.81) |
| orient3d | 27.8 | 25.8 | 200.4 | 110.6 | 39.8 | 34.7 | 0.70× (0.69–0.71) |
| incircle | 40.7 | 35.3 | 296.8 | 133.0 | 46.0 | 41.1 | 0.90× (0.87–0.92) |
| insphere | 321.4 | 145.4 | 887.3 | 272.9 | 82.4 | 76.9 | 3.92× (3.86–3.95) |

The winner changes with the input. Replacing the 82 nonzero `insphere` residuals with rotated lattice ties gave 27.3 µs for scalar Warp and 43.1 µs for Nick’s split path (37.6 µs prepacked). Scalar Warp was 1.58× faster on these ties (95% paired interval 1.50–1.61). Warp’s filter can certify them as exact zeros. The four-predicate and rotated-tie runs recorded zero CPU throttling.

#### FP64 batch and native comparisons

The Warp harness accepts `--dtype float64` for all six families and all four caller flag combinations. The table gives median microseconds per 1,024 calls on the Blackwell MIG slice with NVRTC 13.2, 11 synchronized CUDA graph replays, default compiler flags and 32-lane blocks. Easy calls used seeded FP64 Gaussian sites. In the residual batch ten queries used a positive or negative minimum-subnormal perturbation and every one went to expansion. All signs were checked against a rational determinant. The cooperative column uses the embedded, one-query-per-lane API. Split uses a scalar expansion per queued item.

| FP64 predicate | Scalar, easy | Scalar, 10 retries | Cooperative, 10 retries | Split, 10 retries |
| --- | ---: | ---: | ---: | ---: |
| `orient2d` | 9.2 | 17.8 | 15.0 | 13.8 |
| `incircle` | 11.4 | 41.5 | 30.4 | 48.7 |
| `incircle_weighted` | 12.4 | 48.5 | 34.2 | 52.7 |
| `orient3d` | 10.8 | 23.9 | 23.5 | 25.9 |
| `insphere` | 12.8 | 358.9 | 92.6 | 254.0 |
| `insphere_weighted` | 15.4 | 1,000.5 | 101.5 | 703.2 |

Nick Leaf's native split kernels and Warp also ran on the same 2,048 resident FP64 queries with 20 rotated ties and 21 shuffled timing rounds. Both started with the same point layout. The native driver includes its layout conversion. NVCC was 13.2.78 and NVRTC was 13.2. Every sign matched the oracle on this dataset. Timings are median microseconds. Both batch sweeps used the exclusive GPU lock, with a four-core CPU quota and zero throttled periods. [Native comparison harness](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/compare_mesh_insphere.py)

| Predicate | Native / Warp queued | Nick split | Warp scalar | Warp split, scalar retry | Warp split, 32-lane retry |
| --- | ---: | ---: | ---: | ---: | ---: |
| `orient2d` | 20 / 20 | 28.6 | 25.8 | 31.0 | 32.9 |
| `orient3d` | 20 / 20 | 53.0 | 35.0 | 40.0 | 40.0 |
| `incircle` | 20 / 0 | 27.9 | 21.0 | 28.2 | 28.8 |
| `insphere` | 20 / 0 | 42.1 | 25.6 | 30.7 | 30.7 |

```bash
gpu_run exclusive uv run -m tools.experiments.benchmark_predicates --dtype float64 --count 1024 --hard 0 .01 --shape residual --graph --verify
gpu_run exclusive uv run -m tools.experiments.compare_mesh_insphere --mesh-experiments /path/to/mesh-experiments --nvcc /path/to/cuda-13.2/bin/nvcc --dtype float64 --predicate orient3d --count 2048 --hard .01 --shape rotated --repeats 21 --verify
```

#### Warpower CUDA comparisons

Median microseconds, 1% residuals, 15 paired runs. The projected 2D comparison uses Warpower's planar embedding. “Bounded” includes its FP32 first stage, FP64 analytic filter and original-sign continuation. The historical expansion is forced on all calls as exposed at revision `4150d12b`. The comparison uses the geometric zero before any caller-specific symbolic perturbation.

| Predicate | Warp scalar | Warpower interval + integer | Warpower bounded | Historical expansion | Interval + integer / Warp [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| orient2d | 18.7 | 402.9 |  | 917.2 | 21.59 [21.22, 22.04] |
| orient3d | 26.4 | 470.4 | 463.1 | 2,662.5 | 17.51 [17.25, 18.01] |
| insphere | 327.2 | 2,655.8 | 2,630.1 | 61,885.2 | 8.10 [8.03, 8.13] |
| insphere_weighted | 428.4 | 2,722.8 |  | 62,782.8 | 6.38 [6.27, 6.42] |

For unweighted insphere, the FP64 analytic filter plus exact continuation took 2.653 ms, bounded FP32 followed by the interval continuation took 2.648 ms, and the bounded FP32 → analytic FP64 → interval/integer cascade took 2.630 ms. These differences are small relative to the fallbacks on this distribution. The implementation uses the FP64 filter and dyadic continuation. The Warpower interval/integer and historical expansion paths agreed with the rational regression cases, including the tested subnormals and weights.

#### Containing kernels and applications

The original-site clipping comparator keeps the mixed halfspace branch, gathers all sites and weights, preserves invalid and singular-base results, and checks mixed rows before timing the original-site distribution. Cold compilation and loading took 6.48 s for Warpower, 7.10 s for the scalar migration and 7.89 s for the cooperative migration. On the warmed rotated mixture, the three kernels took 0.642, 0.0349 and 0.0336 ms respectively. On the residual mixture those times were 2.849, 0.436 and 0.150 ms. The paired Warpower/cooperative ratio was 19.05 [18.79, 19.36] on residuals. This supports exposing an embedded cooperative sign call for sparse, expensive retries. The estimate spelling and a collective returning per-owner magnitudes remain separate API decisions. [Clipping comparator](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/compare_warpower_predicates.py)

In a separate unweighted workload with 32 queries per tetrahedron, direct Warp insphere took 21.3 µs. Warpower's prepared sphere query took 21.7 µs with resident cofactors, or 55.4 µs including preparation. The query-only timing interval included parity. This experiment times point tests. A BVH traversal can also amortize the prepared bounds across whole subtrees.

The initial full ffHull application comparison retained Qhull's support vertices on the timed inputs. Original and adapted GPU times were 2.78 and 3.68 ms on the refined hand, 16.36 and 24.63 ms on Warp's 6,102-vertex bunny mesh, and 6.09 and 8.84 ms on an 8,192-site Gaussian cloud. Paired old/new ratios were 0.75 [0.75, 0.76], 0.67 [0.63, 0.69] and 0.69 [0.67, 0.69]. The guarded replacement regressed full-hull performance on all three workloads. It is an experimental downstream adapter.

To reproduce the Warp schedules and the public Warpower comparison, run from this checkout with the Warpower source root on `PYTHONPATH` for the last two commands. `--verify` checks each input against the rational oracle outside the timed interval. The Warpower comparison can also load the historical fixed-capacity implementation via `--expansion /path/to/old/warpower/_predicates.py`.

```sh
uv run -m tools.experiments.benchmark_predicates --count 8192 --hard 0 .01 1 --shape residual --verify
uv run -m tools.experiments.compare_warpower_predicates --count 8192 --hard .01 --shape rotated
uv run -m tools.experiments.compare_warpower_predicates --relation --count 8192 --hard .01 --shape residual
```

##### ffHull slowdown on CUDA 13.2

ffHull stores its input sites in FP64 and uses the centroid of the four seed points as a fifth, constructed site. Its original side test evaluates a raw FP64 determinant. The guarded migration narrows four sites to FP32, checks that widening reproduces each operand, then calls `geo.orient3d` when all four pass. A failed check evaluates the original FP64 determinant. A single cone test makes up to six side decisions, all involving the same centroid. Ranking, tolerance checks and simulation of simplicity keep their original arithmetic. [ffHull seed and hull driver][hull] · [Cone decisions][ffpred] · [Flip decisions][fflip]

A separate instrumented build counted each outcome on one hull per input. The finite input sites came from FP32. The constructed centroid can require more precision. Exact expansion ran for 0.22% of the hand's migrated calls and for zero calls on the other two inputs. Flip scheduling can change the precise call counts between builds.

| Input | Failed FP32 round-trip, used FP64 | Warp filter certified | Warp expanded |
| --- | ---: | ---: | ---: |
| Refined hand, 384 sites | 28,975 | 2,938 | 71 |
| Bunny, 6,102 sites | 2,733,104 | 256,516 | 0 |
| Gaussian, 8,192 sites | 309,044 | 28,320 | 0 |

Warm full-hull wall times below are medians in milliseconds on the RTX PRO 6000 Blackwell MIG 1g.24gb with NVRTC 13.2. Each of 31 rounds ran all six versions in shuffled order under the exclusive GPU lock. The last column is the median paired guarded/original ratio with a 95% bootstrap interval. All variants matched Qhull's support vertices (22, 479 and 53). The CPU quota was four cores. The timing sweep recorded two throttled periods totaling 0.081 seconds.

| Input | Original | Round-trip + raw | Guard + filter only | Guard + exact | Check center once per cone | Guard + exact / original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hand | 2.72 | 3.06 | 3.55 | 3.69 | 3.60 | 1.36 [1.35, 1.36] |
| Bunny | 16.11 | 22.07 | 25.41 | 25.61 | 23.90 | 1.56 [1.52, 1.60] |
| Gaussian | 5.97 | 8.42 | 8.94 | 8.95 | 8.24 | 1.53 [1.48, 1.55] |

The round-trip control widens eligible sites back to FP64 and evaluates the original determinant. That conversion and branch alone cost 13%, 36% and 33% in paired wall time. The filter-only control uses the Warp filter for eligible sites and falls back to the raw FP64 determinant on uncertainty. Removing the exact continuation this way still leaves almost the entire regression. This control can give an incorrect sign near degeneracy.

The flip kernels account for most of the extra GPU time. On the bunny, summing launches within a build and taking the median over five builds, `label_kernel` went from 6.03 to 8.97 ms and `propose_claim` from 5.94 to 12.04 ms. The median number of flip rounds went from 105 to 107. The hand actually took one fewer round with the adapter (20 versus 21). Compiled registers per thread rose from 110 to 158 for labeling and from 108 to 168 for proposals. Their per-thread local memory rose from 24 to 504 bytes and from 48 to 528 bytes. Removing expansion restored the original local-memory sizes while leaving the filter-only timings close to the guarded timings. The resource queries report static allocations per thread.

Checking the shared center's FP32 eligibility once per cone lets all six decisions use the original arithmetic whenever the center fails. It preserved the guarded policy and recovered 1.71 ms on the bunny and 0.71 ms on the Gaussian. A second experiment first tested the existing FP64 determinant against the conservative Warp bound and moved the guarded fallback to a function marked `inline=False`. It took 4.24, 25.18 and 8.74 ms. Neither version reached the original throughput. Both agreed with the guarded adapter on 67 adversarial FP32 orientations checked against rational arithmetic and on 67 mixed-precision cases checked against ffHull. For these workloads, reducing per-decision conversion and filter cost in the flip kernels takes priority over parallelizing expansion.

The experiment copies the pinned ffHull checkout into a temporary directory. The timers include the normal graph-enabled, synchronized `convex_hull` call, including validation and returning faces to the host. The kernel profile runs separately with graph capture disabled to expose individual launches. The counter build is also separate. Obtain the hand fixture from Warpower's `tests/data/hand-refined384.npz`. The Gaussian is generated with seed 701 and the bunny is read from Warp's bundled USD asset. [Profiling harness](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/profile_ffhull_predicates.py)

```bash
ffhull_args=(--ffhull /path/to/warp-ffhull --hand /path/to/warpower/tests/data/hand-refined384.npz --bunny)
gpu_run shared uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --mode count
gpu_run exclusive uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --mode time
gpu_run exclusive uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --mode profile
```

##### Direct FP64 replacement in ffHull

The `direct_fp64` variant passes ffHull’s four `wp.vec3d` sites straight to `geo.orient3d(a, b, c, d)` at its visibility, same-side, cone and winding decisions. It widens the returned sign for ffHull helpers that accept FP64 scalars. There is no coordinate conversion or eligibility check. Ranking, tolerance comparisons and index-based perturbation still use ffHull’s own functions. This tests a direct replacement at sign-only call sites. [Migration and profiling harness](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/profile_ffhull_predicates.py)

This first comparison used the max-norm scalar implementation at `d6822bb81`. Each of 31 shuffled rounds timed the complete graph-enabled hull build under an exclusive GPU lock. The machine had NVRTC 13.2, an RTX PRO 6000 Blackwell MIG 1g.24gb and a four-core CPU quota. Two CPU-throttled periods totaled 0.065 seconds. Times are medians in milliseconds. Ratios are medians of paired samples with 95% bootstrap intervals. All variants matched the Qhull support vertices. The unrounded Gaussian uses the same seed and coordinates as the FP32 cloud, before its conversion to FP32.

| Input | Support vertices | Original raw FP64 | Guarded FP32 | Direct exact FP64 | Direct / original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refined hand, 384 sites | 22 | 2.71 | 3.67 | 4.51 | 1.66 [1.66, 1.67] |
| Bunny, 6,102 sites | 479 | 15.89 | 25.90 | 25.74 | 1.59 [1.56, 1.65] |
| Gaussian, 8,192 FP32 sites | 53 | 5.75 | 8.78 | 9.05 | 1.57 [1.57, 1.58] |
| Gaussian, 8,192 FP64 sites | 53 | 5.74 | 6.76 | 9.96 | 1.58 [1.58, 1.74] |

A separate run counted the orientations along the direct path and compared each sign with ffHull’s rounded determinant on the same operands. On the hand, 75 of 31,984 orientations used expansion and three signs differed. On the bunny and both Gaussian clouds the filter certified every call and all signs agreed. The guarded FP32 adapter used the raw FP64 path for every migrated decision on the unrounded cloud. Direct FP64 certified the constructed centroid and original binary64 sites alike.

All three hand disagreements were false positives in ffHull’s `is_reflex`, which tests `orient3d(...) > 0`. An instrumented build captured the four actual binary64 vectors, the rounded determinant and Warp’s scalar sign at each disagreement. Recomputing the translated 3 × 3 determinant with Python fractions gave **exactly zero** in every case, agreeing with Warp. In each quadruple, the four points lie on two parallel vertical lines. The hulls still had the same 22 support vertices. The audit prints every operand in hexadecimal for independent replay. [ffHull reflex test](https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/flip.py#L162-L164) [Rational determinant](../warp/tests/geometry/_predicate_reference.py)

| Distinct ordered quadruple | Calls | ffHull rounded determinant | Warp sign | Rational determinant |
| --- | ---: | --- | ---: | ---: |
| First | 2 | `0x1.9ce0000000000p-62` (3.497 × 10⁻¹⁹) | 0 | 0 |
| Second | 1 | `0x1.19ce000000000p-60` (9.548 × 10⁻¹⁹) | 0 | 0 |

A standalone replay through the unmodified ffHull `orient3d` and `is_reflex` reproduced both hexadecimal residuals and all three reflex decisions on CUDA. The same ffHull source happened to round to zero on the CPU for these inputs. Warp returned zero on both devices.

On the bunny, the graph-disabled profile measured 5.84 ms for labeling and 5.80 ms for flip proposals in the original, compared with 11.60 and 11.20 ms with the first direct exact implementation. The [fixed-topology comparison](#cost-of-certifying-an-fp64-orientation-inside-ffhull) isolates this cost and measures the revised scalar call.

```bash
ffhull_args=(--ffhull /path/to/warp-ffhull --hand /path/to/warpower/tests/data/hand-refined384.npz --bunny --gaussian-fp64)
gpu_run exclusive uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --variants original guarded norm_exact --mode time
gpu_run shared uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --mode count
```

##### Cost of certifying an FP64 orientation inside ffHull

The inputs and sign convention match at all 14 migrated expressions. ffHull returns a rounded `wp.float64` determinant. Warp accepts the same four `wp.vec3d` arguments in the same order and returns a certified `wp.int32` sign. The adapter widens the sign to `wp.float64` for existing comparisons. ffHull’s index-based symbolic perturbation and its consumers of determinant magnitude are outside this substitution. [ffHull determinant][ffpred] [Warp overload](../warp/_src/geometry/predicates.py)

The benchmark measures complete bunny hulls and replays the two hot flip kernels on the **same 1,566-triangle post-growth mesh**. Each replay restores the inputs to that kernel, including the labels and scratch arrays. All variants produced identical labels, claims, slots and proposal types on that mesh. Both measurements use medians of 31 shuffled rounds under an exclusive GPU lock with CUDA/NVRTC 13.2 on the Blackwell MIG slice above. The four-core cgroup recorded zero throttling during the whole-hull comparison and 51 ms during the replay campaign.

| Sign adapter or call-site change | Bunny hull (ms) | Label (µs) | Propose (µs) |
| --- | ---: | ---: | ---: |
| ffHull rounded determinant | 16.00 | 46.11 | 45.66 |
| ffHull rounded determinant → sign → FP64 | 15.82 | 46.05 | 45.60 |
| Warp `orient3d_approx` → sign → FP64 | 16.02 | 45.82 | 44.51 |
| Warp determinant + max-norm certificate, ffHull raw retry | 22.77 | 68.74 | 70.40 |
| Same certificate, exact retry | 22.09 | 69.25 | 70.91 |
| Previous exact Warp scalar (`norm_exact`) | 25.80 | 81.34 | 79.10 |
| Same previous scalar, only ffHull `in_cone` marked `inline=False` | 22.22 | 69.38 | 70.85 |
| Revised public FP64 `orient3d` | **16.48** | **45.73** | **47.68** |

Two changes explain the old bunny timings.

1. **Computing the error bound at every call.** The Warp approximate row includes packing the sites, Warp’s determinant grouping, extracting the sign and widening it. Adding the max-norm certificate alone cost 22.9 µs in labeling and 25.9 µs in proposals. It takes the maximum absolute value of nine translated coordinates, cubes it, checks the scale range and compares the determinant against the error bound. On SM 120 the FP64 maxima lower to repeated double comparisons (`DSETP.MAX`) and selects. Changing the retry target from ffHull raw to exact added 0.5 µs in both kernels. The reported local-memory frames grew from 24/48 to 2,328/2,352 bytes per thread. The actual retry count was zero across an instrumented bunny build.
2. **Inlining ffHull’s six-predicate cone test.** The compiler replicated the previous scalar’s checks inside `in_cone` at multiple places in the flip kernels. Marking only `in_cone` out of line saved 12.0 µs in labeling and 8.3 µs in proposals on the fixed mesh. In emitted PTX the label entry contained 441 static `max.f64` instructions with the old scalar inlined and 27 with the cone test out of line, plus the shared cone function. These are code-size counts, not runtime instruction counts. The public fix requires no change to ffHull’s inlining or compiler options.

The revised scalar uses the [exponent bound](#implemented-arithmetic) to avoid the FP64 maximum reduction and cube on common inputs. The previous filter and expansion still resolve difficult inputs. The final comparison below uses the same 31 whole-hull rounds as the table above. The final column gives the median paired time ratio with its 95% bootstrap interval. Every complete build checked against Qhull returned the expected support vertices.

| Input | ffHull raw (ms) | Previous exact (ms) | Revised exact (ms) | Revised / raw |
| --- | ---: | ---: | ---: | ---: |
| Hand | 2.73 | 4.53 | 3.57 | 1.310 [1.308, 1.315] |
| Bunny | 16.00 | 25.80 | 16.48 | 1.031 [1.009, 1.048] |
| Gaussian, FP32 sites widened to FP64 | 5.79 | 10.04 | 6.00 | 1.033 [1.027, 1.039] |
| Gaussian, original FP64 sites | 5.84 | 9.02 | 6.13 | 1.035 [1.031, 1.045] |

The revised scalar needed no retries in the bunny and Gaussian audits. The hand took a different path. Of its 75 expansions in 31,984 calls, 70 resolved to zero and five resolved to a nonzero sign. A diagnostic build that returned zero on every failed exponent test took 2.89 ms on the hand, compared with 3.57 ms for the exact version in the same run. Replaying the first hand flip round on a fixed 62-triangle mesh localized the difference to proposals (29.57 vs. 60.26 µs). Labeling took 30.11 vs. 30.05 µs. The zero-on-retry shortcut would misclassify five calls on the audited trace, even though its final hull still matched all 22 support vertices. These timings include the effect of changing the retry decision. They do not measure the arithmetic time of a single expansion.

Regression tests cover the coplanar hand geometry and both sides of the new certificate threshold at the ends of its exponent window. An additional 3,336 binary64 orientations, including near-coplanar, exponent-boundary and full-range bit patterns, agreed with rational arithmetic on CPU and CUDA under all four caller FP modes.

```bash
controls=(original raw_sign approx_sign certificate_raw certificate_exact norm_outline_cone norm_exact direct_fp64)
gpu_run shared uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --mode audit
gpu_run exclusive uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --variants "${controls[@]}" --mode time
gpu_run exclusive uv run --with scipy --with usd-core -m tools.experiments.profile_ffhull_predicates "${ffhull_args[@]}" --variants "${controls[@]}" --mode replay
# Diagnostic hand comparison. zero_on_retry can return an incorrect sign.
gpu_run exclusive uv run --with scipy -m tools.experiments.profile_ffhull_predicates --ffhull /path/to/warp-ffhull --hand /path/to/warpower/tests/data/hand-refined384.npz --variants original zero_on_retry direct_fp64 --mode replay
```

#### Does the FP64 orientation exponent test generalize?

Keep the exponent test as the first stage of scalar FP64 `orient3d`. Independent callers show a benefit when most calls certify here and predicate arithmetic accounts for a material part of runtime. The test has a measurable cost when it declines most calls. These results apply to scalar signs. Estimates and split filters use different entry points. The tile calls run the same first stage before their filter. When it declines every call of an FP64 `orient3d` batch, the tile call takes 1.31 times as long as without it. [Measurements](#scalar-stages-and-the-estimate-in-the-tile-calls)

**Correctness.** The [bound](#implemented-arithmetic) uses only the four stored sites. For the largest absolute translated coordinate `M` with binary exponent `e`, the test uses `2^(3e − 37)` as a sufficient determinant magnitude. This threshold is at most eight times the previous `2^-40 M³` threshold. The exponent window keeps the calculation in the previously justified range. An inconclusive test, including a possible zero, takes the previous exact path. Uniform power-of-two rescaling within the window preserves the mathematical comparison. Crossing the window can change which stage supplies the sign.

**Independent workloads.** The baseline below is the previous exact FP64 scalar. Both kernels take the same data and produce the same output type. The Warpower case gathers all 5,595 tetrahedra from a saved 1,000-site mesh using its original connectivity and FP32 coordinates widened to FP64. It measures one orientation per cell. The FEM case classifies points in a jittered binary64 tetrahedral grid using shared indexed vertices and up to four early-exiting face tests. Half the queries are interior and half exterior. All results matched between versions. All 5,595 recorded cell signs and a seeded sample of each synthetic workload were also checked against rational determinants. [Benchmark](https://github.com/alecjacobson/warp/blob/9a90af93c8c4f032dcaa93a880f384a4f1f5dfc3/tools/experiments/benchmark_orient3d_exponents.py) · [Warpower fixture provenance](https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/tests/data/NOTICE.md#proven-exterior-recovery-fixtures)

Ratios are **revised time / previous time**. Each is the median of five fresh-process medians, each from 31 shuffled, paired, warm rounds. Each CUDA sample replays a graph containing eight kernel launches and synchronizes the stream. CPU timings use one launch on a pinned AMD EPYC 9B45 core. The GPU was an RTX PRO 6000 Blackwell MIG 1g.24gb, NVRTC 13.2. The four-core cgroup recorded zero throttling in the timed runs. Unspecified batches contain 32,768 items. Percentages in the third column count calls accepted by the exponent test.

| Workload | Items | Exponent accepts | GPU ratio | CPU ratio |
| --- | ---: | ---: | ---: | ---: |
| Independent Gaussian tetrahedra | 32,768 | 100% | 0.722 | 0.410 |
| Same coordinates translated by `2^40` on each axis | 32,768 | 100% | 0.722 | 0.409 |
| Recorded Warpower tetrahedra | 5,595 | 100% | 0.824 | 0.582 |
| Indexed FEM point containment | 32,768 | — | 0.630 | 0.513 |
| Gaussian tetrahedra scaled by `2^100` | 32,768 | 0% | 1.010 | 1.066 |
| Gaussian tetrahedra scaled by `2^-100` | 32,768 | 0% | 1.010 | 1.066 |
| Random power-of-two scales from `2^-250` to `2^250` | 32,768 | 34.2% | 1.010 | 0.943 |
| Thin tetrahedra accepted by the norm bound alone | 32,768 | 0% | 1.022 | 1.100 |
| Gaussian with 1% scattered coplanar calls | 32,768 | 99% | 0.987 | 0.767 |
| Entirely coplanar | 32,768 | 0% | 0.999 | 1.042 |
| Four recorded Warpower tiny nonzero tetrahedra, repeated | 32,768 | 0% | 0.999 | 1.044 |

Two limits matter in practice. First, even well-conditioned inputs miss when their scale is outside the window. Across the five CPU processes, the two uniformly rescaled batches took 6–15% longer. Thin inputs deliberately placed between the two bounds took 10–11% longer. No expansions were needed in any of those three batches. When every call needed expansion, CPU ratios ranged from 0.97 to 1.05 across processes and GPU times were within 0.3% of the old path.

Second, acceptance alone does not predict elapsed time. In a separate GPU size sweep with 100% acceptance, 262,144 packed Gaussian calls took 49.29 µs before and 30.08 µs after. At 1,048,576 calls (96 MiB of input), the times were 284.10 and 282.67 µs, a 0.5% saving. Removing certification altogether took 285.92 µs at that size, consistent with input traffic dominating. The pinned CPU retained a 60% time reduction at one million calls. Throughput on other GPU architectures remains unmeasured.

```bash
# Run each device five times in fresh processes for the table above.
gpu_run exclusive uv run -m tools.experiments.benchmark_orient3d_exponents --device cuda:0 --warpower-data /path/to/warpower/tests/data
gpu_run exclusive taskset -c 17 uv run -m tools.experiments.benchmark_orient3d_exponents --device cpu --warpower-data /path/to/warpower/tests/data
gpu_run exclusive uv run -m tools.experiments.benchmark_orient3d_exponents --device cuda:0 --gaussian-only --count 1048576
```

#### Which other scalar signs benefit from an exponent test?

Use a native-precision first stage for scalar `orient2d` and `orient3d` in both precisions and for scalar FP32 `incircle` and `incircle_weighted`. The tile calls run the same first stages. FP64 circle tests and both precisions of the sphere tests retain their existing filters. The [timing refresh](exact-predicate-timings.md) includes the weighted public entry point in a regular-triangulation edge-legality sweep. The timing tradeoff for sphere queries depends on how often the caller approaches cosphericity. A useful next experiment would share the rounded determinant and differences with the retry, especially for FP64 lifted calls. Estimates need a magnitude, the split filter reports invalid inputs and can certify ties, and collective scheduling depends on the retry rate. The measurements here cover scalar signs.

The [per-family comparison](exact-predicate-timings.md#exponent-tests-by-family) measures the full cost of retries on Delaunay and regular triangulations, Gaussian sites, scaled inputs, exact ties, and scattered nonzero residuals. For FP32 circles, the indexed [power-diagram validation pass](exact-predicate-timings.md#weighted-power-circle-result) and the [unweighted Delaunay flip loop](exact-predicate-timings.md#application-timings) also exercise the public calls inside a caller kernel. Widening first can help FP32 spheres on ordinary neighbors, but adds work when many queries are cospherical. A common weight cancels exactly. Independent weights can push the native first stage outside its range and require a retry even on well-conditioned sites.

Correctness checks use exact rational determinants of the stored sites and weights under all four caller flag combinations on CPU and CUDA. They include cancellation on both sides of a threshold, scale-window edges, extreme finite bit patterns, subnormals and large affine weights perturbed by one ulp. The [benchmark and reproduction commands](exact-predicate-timings.md#method-and-reproduction) cover the scalar, split and cooperative paths.

**Bound.** In dimensions `d = 2, 3`, let `A = floor(log2 M) + 1` for the largest absolute rounded coordinate difference. For power tests also find `J` from the largest absolute **weight difference** in the same way, omitting it if all weights agree. The integer test accepts a nonzero rounded determinant when its exponent is at least `B − p`. The table gives an upper bound `2^B` on the scale of each polynomial.

| Family | B |
| --- | --- |
| Orientation | `d A` |
| Circle or sphere | `(d + 2) A + ceil(log2 d)` |
| Weighted circle or sphere | `d A + max(2 A, J) + ceil(log2(d + 1))` |

The public FP32 weighted-circle shortcut requires `−10 ≤ A ≤ 10` and `J ≤ 20`. Its determinant threshold is `2^(2 A + max(2 A, J) + 2 − 16)`. When either range check or the magnitude test fails, it passes the original four sites and weights to the previous exact path.

The lifted row contains a sum of `d` squared differences and, for a power test, one subtracted weight difference. Adding a common weight cancels exactly. Weights proportional to a coordinate can be large while the exact determinant stays small, so a bound using only spatial exponents would be unsafe.

For FP64 arithmetic, `p = 40` uses the existing [determinant error bound](#implemented-arithmetic). For native FP32, use `p = 17` for orient2d, `16` for orient3d and both circle tests, and `14` for both sphere tests. If the translated matrix has order `m`, its absolute term sum is at most `m! 2^B`, including the contributions from the lift. The per-term relative bound is `32u/(1 − 32u)`, with `u = 2^-24`. Each chosen `2^-p` strictly exceeds their product after factoring out `2^B`.

For native precision, let `k = d` for orientations and `d + 2` for lifts. Require `|A| ≤ floor(L/k)`, with `L = 40` in FP32 and `256` in FP64. The existing FP64 orient3d test also excludes the lowest binade in that window. For weights also require `J ≤ 2 floor(L/k)`. A spatial intermediate of degree `j` is scaled by `2^(j A)`. An intermediate containing one lifted factor is scaled by `2^(j A + max(2 A, J))` for its `j` spatial factors. Those scales lie between `2^-L` and `2^L`. There is ample headroom above the largest intermediate, and flushing a subnormal introduces at most `2^(-126+40)` or `2^(-1022+256)` normalized error per operation. Even allowing flushed inputs, those errors are smaller than the slack in the sign threshold. The FP32-to-FP64 alternative widens each original operand, preserving subnormals. Its whole input grid fits the FP64 calculation without a window. When either candidate declines, the original exact scalar resolves the call. A zero determinant always takes that path.

[api]: https://github.com/alecjacobson/warp/blob/4dc03c37297885b7848139803892ed40a66bc6e9/warp/geometry.py
[flips]: ../warp/_src/geometry/delaunay.py
[intersect]: ../warp/_src/geometry/intersect.py
[func-fp-issue]: https://github.com/NVIDIA/warp/issues/2497
[options]: ../warp/_src/context.py
[cuda-flags]: ../warp/native/warp.cu
[tiles]: ../docs/user_guide/programming_model/tiles.rst
[flip-tests]: ../warp/tests/geometry/test_delaunay.py
[elastic]: ../warp/examples/fem/example_elastic_shape_optimization.py
[branch-flips]: https://github.com/alecjacobson/warp/blob/89bf3246e6f848225cbcb432f3b86f466856022a/warp/_src/geometry.py
[branch-intersect]: https://github.com/alecjacobson/warp/tree/4339c96a291e50ccef5547430789943247949151/warp/examples/benchmarks
[branch-geom]: https://github.com/alecjacobson/warp/blob/87d72f9d66f6b8af58eb746de6247021f529f1e5/warp/_src/geometry.py
[branch-closest]: https://github.com/alecjacobson/warp/blob/994126406d3c737a6d91b7d53e62c1ae68eba264/warp/_src/geometry/closest.py
[ffpred]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/predicates.py
[ffplan]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/warp_orient3d_plan.md
[fflip]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/flip.py
[grow]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/grow.py
[lift]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/delaunay.py
[hull]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/hull.py
[planar]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/ffhull/degenerate.py
[ffbench]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/bench_scans.py
[contact]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_triangle_contact.py
[volume]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_stable_volume.py
[certificate]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_delaunay_certificate.py
[integer-preds]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_predicates.py
[integer-proof]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/integer-predicates.md
[balls]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_filtered_predicates.py
[analytic]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_analytic_predicates.py
[bounded]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/bounded-predicate-filters.md
[expansion]: https://github.com/alecjacobson/warpower/blob/4150d12bf20ff5b3300e2c28feca196c12aded5a/warpower/_predicates.py
[queries]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_query_predicates.py
[regular]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_tetrahedra.py
[halfspaces]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_halfspace_predicates.py
[wp-odt]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_odt.py
[wp-construct]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/warpower/_construct.py
[ffopts]: https://github.com/alecjacobson/warp-ffHull/blob/a4a56c88b516a2e407fb599c0d5324980445c919/docs/optimization_notes.md
[wp-contract]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/exact-predicates.md
[wp-tests]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/tests/test_predicates.py
[split]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/prepared-split-probe.md
[cache]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/cached-exact-seed-queries.md
[cpp-api]: https://github.com/alecjacobson/shewchuk-revisited/blob/a3a316f21d61223d7ed58a63bc5ebca4a0384489/include/shewchuk/predicates.h
[cpp-ledger]: https://github.com/alecjacobson/shewchuk-revisited/blob/a3a316f21d61223d7ed58a63bc5ebca4a0384489/docs/exactness.md
[retire]: https://github.com/alecjacobson/shewchuk-revisited/blob/64a71bed87991df0c47c6be3e6144df19d461f77/docs/exactness.md
[cpp-float]: https://github.com/alecjacobson/shewchuk-revisited/blob/35c2fa4ecc36c21d6c408d14d151671ad49528aa/docs/float-filter.md
[shewchuk-c]: https://www.cs.cmu.edu/~quake/robust.html
[cgal-kernel]: https://doc.cgal.org/latest/Kernel_23/classCGAL_1_1Exact__predicates__inexact__constructions__kernel.html
[cgal-circle]: https://doc.cgal.org/latest/Kernel_23/classKernel_1_1PowerSideOfOrientedPowerCircle__2.html
[cgal-power]: https://doc.cgal.org/latest/Kernel_23/classKernel_1_1PowerSideOfOrientedPowerSphere__3.html

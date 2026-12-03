<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Exact geometric predicates in Warp

**Status**: Proposed. Caller survey and first CUDA experiment.

**Related issue**: [GH-2150, intersection predicates and constructions](https://github.com/NVIDIA/warp/issues/2150)

## Motivation

An edge flip, a hull visibility decision and a power-cell certificate each need the sign of a determinant. A wrong sign changes connectivity. The same determinant also appears as a volume, a score for choosing the furthest point, or a value compared with a user tolerance. Giving those callers an integer sign would change their algorithms. This survey identifies where an exact sign fits and what else a migration must preserve.

### Caller inventory

| Predicate | Existing implementations and uses | Migration |
| --- | --- | --- |
| `orient2d(a,b,c)` | Warp Delaunay's FP32 `signed_area` returns half the determinant. The projected segment–triangle test uses an FP32/FP64 determinant. Warpower obtains an exact projected 2D sign by passing three planar points and a unit-height fourth point to its exact 3D predicate. ffHull also uses rounded orientations for CCW output, planar monotone chains and symbolic cofactors. [Edge flips][flips] · [intersection][intersect] · [Warpower contact][contact] · [ffHull planar hull][planar] | Use a CCW-positive sign for projected sidedness, exact cofactors and zero-threshold area tests. Retain area units for `area_epsilon` and `ref_area_epsilon`. Preserve inclusive edge contact and the projection/winding order. The Warpower contact path treats invalid evaluation conservatively. |
| `incircle(a,b,c,q)` | Warp's `_in_circle_det` translates by the query, forms squared lengths and evaluates an ordinary FP32 determinant. The boolean wrapper and the edge flipper use its strict positive sign for CCW input. ffHull's 2D Delaunay instead lifts to a rounded FP64 paraboloid and builds a 3D hull. [Edge flips][flips] · [lifted hull][lift] | The flip decision is the cleanest first integration. Use `incircle(c,a,b,d) > 0` after the convexity checks. Exact cocircularity leaves the diagonal in place. In ffHull, an exact orientation of stored lifted coordinates would still certify the rounded lift. A direct incircle specialization needs the original 2D sites and a separate treatment for constructed hull points. |
| `orient3d(a,b,c,d)` | Warp intersection uses cross/dot plane equations, snapping and interval or barycentric calculations. ffHull uses a raw FP64 determinant for winding, ownership, reflex edges, cone tests, furthest-point ranking, culling and convexity checks. Warpower uses exact signs for original-site certification and a determinant estimate for stable physical volumes. [Intersection][intersect] · [ffHull growth][grow] · [ffHull flips][fflip] · [physical volume][volume] | Winding, visibility and same-side branches can consume a sign after convention and zero handling are aligned. Keep magnitude for ffHull's atomic maximum and matching pivot pass, shell tolerances and physical volume. An exact zero-tolerance intersection path also needs correct coplanar handling and interval comparisons. Replacing the plane test alone cannot certify the final intersection. |
| `insphere(a,b,c,d,q)` | Warpower's general predicate calls the weighted determinant with zero weights. Its Delaunay certificate tests unweighted emptiness, then resolves true cospherical ties with symbolic weights and orientation cofactors. Some VTM search paths have cheaper unweighted strict filters and prepare data for many queries against one tetrahedron. [Filtered predicates][balls] · [symbolic certificate][certificate] · [bounded filters][bounded] | Preserve a specialized unweighted fast path, the reusable per-tetrahedron work and exact zero. The caller owns the perturbation sequence. A strict nonzero answer can skip it. |
| `insphere_weighted(a,b,c,d,q,wa,wb,wc,wd,wq)` | Warpower's `power_sphere` uses additive power weights. Its original-site clipping check combines the orientation and sphere signs. The ordinary regular-tetrahedra validator instead constructs an FP64 power center and checks residuals with a scaled tolerance, including when pruning BVH nodes. [Weighted determinant][integer-preds] · [clipping queries][queries] · [regular tetrahedra][regular] | The original-site leaf query can use an oriented weighted sign. Keep the singular-base policy, weights on all five sites and invalid status. A point predicate alone supplies neither a power center nor a conservative bound for an entire BVH node. Mixed box/site clipping uses exact halfspace rows and needs its own predicate. [Halfspace predicates][halfspaces] |

**Fork coverage.** The survey searched predicate names across the fork's `alecjacobson/*` Warp branches and inspected the geometry-related branch changes. The `delaunay` branch contains the earlier single-file implementation now split out on main. The `intersection` branch implements the floating-point tests and contains caller benchmarks. `geometry` also has unsigned double area computed from the length of a normal. The `intersection-next` and closest-point work uses determinants and cross products to construct witness parameters and distances. These are magnitude consumers. Main's public `warp.geometry` exports the edge flipper and intersection functions. The two Delaunay helpers remain internal. [Public API][api] · [Delaunay branch][branch-flips] · [intersection branch][branch-intersect] · [geometry branch][branch-geom] · [closest-point branch][branch-closest]

### Sign conventions and ties

For candidate API spelling, take the Shewchuk conventions. In 2D, a CCW triangle has positive orientation and an interior query has positive incircle sign for that winding. In 3D, take the determinant of rows `a-d, b-d, c-d`. For the sphere predicates use rows `(p-q, dot(p-q,p-q) - weight_p + weight_q)` for the four defining sites, with zero weights in the ordinary case. A common additive offset to all weights cancels. Swapping two defining sites reverses the oriented result. The product of orientation and oriented sphere signs is positive inside a nonsingular defining tetrahedron. Specify the determinant even for a singular base, for which a geometric inside/outside interpretation may be undefined. [Shewchuk interface][cpp-api] · [Warpower determinant][integer-preds]

A fixture pins both 3D signs. For `(a,b,c,d) = (0,ex,ey,ez)` the proposed orientation is −1, and the sphere sign at `q = (¼,¼,¼)` is −1. Warpower returns +1 for both. Its adapter must negate each oriented result, including any signed estimate it promises. ffHull already uses the proposed orientation. Warpower's predicate result also carries validity and an approximate FP64 magnitude. A single signed integer cannot replace that whole return type. [Warpower conventions][wp-contract] · [ffHull predicates][ffpred]

ffHull's implemented `o3d_sign` applies a Shewchuk-style permanent bound, then goes directly to index-ordered simulation of simplicity (SoS) on uncertainty. The cofactors themselves use ordinary FP64 `_o2d`. The growth and flip kernels call the raw determinant and cone tests. Hull validation and joggle/retry form another layer. The repository's expansion cascade is a plan. A concrete CUDA check used IDs `0,1,2,3`, `a=(1,1,1)`, `b=(2,2,3)`, `c=(3,3,4)` and `d=(±2^-136,0,0)`. The exact determinant is `d.x`. The raw function returned zero twice and `o3d_sign` returned −1 twice. An exact predicate can resolve both nonzero cases before any perturbation. On exact zero, individual callers can still include a boundary, skip a flip or apply their own symbolic rule. [Implemented arithmetic][ffpred] · [hull retries][hull] · [ffHull proposal][ffplan]

## Design

### Arithmetic worth prototyping

| Source | Fast path and fallback | Applicability |
| --- | --- | --- |
| Warpower, finite FP32 sites and weights | General path propagates FP64 center/error balls. It accepts a separated sign or a zero-width ball. A bounded lattice shortcut proves that translated differences and weights meet exact integer limits. Remaining cases evaluate factored determinants in signed integers with 48 32-bit limbs. Coordinates and weights share a dyadic scale, with weights in squared-coordinate units. [Filters][balls] · [capacity proof and comparisons][integer-proof] | Pure-Warp baseline for 3D and weighted power, including subnormals and exponent extremes. Selected unweighted sign-only callers add a grouped FP64 analytic permanent bound and a bounded FP32 first stage (`abs(coord) <= 16`, with an absolute underflow allowance). The weighted expression needs its own bound. [FP64 analytic filters][analytic] · [FP32 filters][bounded] |
| Earlier Warpower expansion | Enumerates 24 orientation and 120 power determinant permutations in homogeneous coordinates. It uses error-free sums and split products, compresses fixed-capacity expansions of 64 doubles, and reports invalid on capacity or finiteness failure. [Historical source][expansion] | A working pure-Warp comparison for shared scratch. The current integer implementation has a range proof and substantially different end-to-end behavior. On Warpower's L40 measurements the alternating 100k random Delaunay comparison was essentially flat, while the cached 384-site refined-hand operation went from 35.6 s to 6.49 s. These times include recovery. [Measurements][integer-proof] |
| Shewchuk Revisited, C++ main | All four unweighted predicates have an all-finite-binary64 sign contract under their documented floating-point environment. A guarded first filter protects against exponent overflow and underflow. A width-tiered exact dyadic integer stage and adaptive expansions handle the rest. Integer evaluation is tried after stage A for the three larger predicates and after the cheaper B/C stages for `orient2d`. [Routing and proofs][cpp-ledger] | Transfer the domain guards, tier selection and oracle cases. The sign of a C++ numeric return is exact but integer stages can return just ±1 or 0. Porting a single error coefficient or reusing the FP32 limb count would lose the binary64 guarantee. The experimental retirement branch is a separate comparison for sending all three larger predicates' post-filter cases to integers. [Alternative routing][retire] |
| Shewchuk Revisited, binary32-filter experiment | Variant D subtracts in binary64 and narrows differences. Variant C narrows coordinates once around an origin. Each accounts for conversion error against the original binary64 inputs. Both retain original data for retry. On one M4 uniform Delaunay stream, variant D helped insphere end to end, while orient2d was slightly slower. It referred 96.4% of one near-cospherical insphere stream onward. [Experiment, derivations and data][cpp-float] | Test D on ffHull's FP64 input and C on reused point sets. Compare against FP64-only with the actual fallback included. The bounds are experimental and cover the four unweighted expressions. Warp FP32 sites already have a directly relevant bounded filter in Warpower. |

A filter proof depends on operation order, rounding, contraction and subnormal handling. Warp defaults to `fuse_fp=True`. A function called from another module compiles under the caller's options. A strict batch kernel can own those options. The scalar and collective forms need either arithmetic proved for the allowed settings, a safe dispatch to integer arithmetic, or an enforceable caller requirement. Validate the actual CPU and CUDA code for each advertised configuration. Finite FP32 sites promoted **before** subtraction and arbitrary finite FP64 sites require separate range arguments. [Warp options][options] · [Warpower arithmetic contract][wp-contract] · [binary64 proofs][cpp-ledger]

### Caller interfaces and scheduling

The five unsuffixed names are candidates for scalar, divergence-safe functions returning an exact sign. An `*_inexact` determinant supplies a magnitude for existing rankings or thresholds. A `*_fast_filter` supplies a certified sign or an explicit *uncertain* state. A proved zero, an uncertain result and invalid input require distinct representations. A callable `*_exact_slow` can take the original operands directly so that a batch can retry without executing the filter twice. Keep `*_expansion` experimental while integer and expansion backends are being compared. Public result representation, supported input domains and compilation policy remain open.

| Execution | What the caller does | Where to compare it |
| --- | --- | --- |
| Scalar, fused per thread | The caller gets its answer immediately wherever control flow reaches the function. Each uncertain lane executes its own fallback. | ffHull's early returns, same-side expressions and variable-length traversals. Baseline for register use, spills and caller latency. |
| Unfused batch | Filter all N, write final signs for certified items, compact indices of the remaining M, solve those from the original inputs and scatter by original index. A capacity-N index buffer bounds storage. For graph replay, reset the counter on device and use a guarded or device-sized second launch. | Warpower already has a split seed checker. One version flagged lanes and rescanned, slowing two complete solves by about 1.3%. Caching the first unresolved point per lane, with a complete rescan on overflow, cut a 16k fixed-schedule solve by 16%. Measure traversal, packing and launches as part of the operation. [Mask and rescan][split] · [cached retry][cache] |
| Fused block-cooperative | All lanes reach each call in the same order. One lane supplies one query or marks itself inactive. Compact uncertain lane IDs locally, service them as a group using one reusable expansion workspace, and return each answer to its owner before caller control flow resumes. | An opt-in collective with explicit group scope. Warp tile operations synchronize the block. A 32-thread block can model one hardware warp. A divergent early return, a short-circuited second predicate call or a partially participating larger block requires caller restructuring. Pad tail groups with inactive lanes. Benchmark ordinary scalar code on CPU, whose default effective tile width is one. [Warp tile semantics][tiles] |

Nick Leaf's shared-workspace idea can be tested independently of parallel arithmetic. Compare private per-lane scratch, one block-owned scratch with serial evaluation, and the same block-owned scratch with distributed products or limbs. If the expansion exceeds the on-chip budget, a preallocated global slice per work group is another candidate. Size it for concurrent owners, specify lifetime across streams and graph replays, and handle exhaustion explicitly. A global queue with another kernel is suitable for independent queries. A synchronous in-kernel result needs a group that can complete its own work without waiting for unscheduled blocks.

### First shared-workspace experiment

A [standalone CUDA probe](../tools/experiments/predicate_workspace.py) calls an `@wp.func` with four per-lane FP32 points. A 32-thread block filters its queries and scans the uncertain flags. For each pending lane, 24 lanes form the signed triple products of the homogeneous determinant. Two binary32 factors multiply exactly in binary64. An error-free product splits the last multiplication. A shared tile holds up to 48 components for the sum, and the block reuses it for each queued query. This direct expansion is small enough to check independently and deliberately keeps the summation order simple.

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
3. **Warpower.** Compare the signed adapter with the current certified constructor, projected contact tests and all-site weighted clipping relation. Use random sites, structured grids, exact cospheres and the refined-hand fixture. Exercise nonzero weights, common weight shifts, sign-reversing swaps, zero weights versus unweighted, and invalid inputs. Compare against integer/rational determinants formed from original bits and check the caller's topology, symbolic ordering and physical volume where applicable. [Predicate tests][wp-tests] · [certificate][certificate]
4. **Scheduling crossover.** Use the same operand stream and exact backend across scalar, unfused and cooperative runs. Vary N, the uncertain fraction and its clustering at fixed fraction, from no retries to every lane uncertain. Record fallback-stage counts, retries per block, kernel and whole-caller time, registers, local spills, shared bytes, occupancy and global queue traffic. Separate cold JIT from warm execution. Include CPU, a CUDA device and a graph replay. Treat a performance claim as specific to its device, geometry distribution and caller.

[api]: https://github.com/alecjacobson/warp/blob/4dc03c37297885b7848139803892ed40a66bc6e9/warp/geometry.py
[flips]: ../warp/_src/geometry/delaunay.py
[intersect]: ../warp/_src/geometry/intersect.py
[options]: ../warp/_src/context.py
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
[wp-contract]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/exact-predicates.md
[wp-tests]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/tests/test_predicates.py
[split]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/prepared-split-probe.md
[cache]: https://github.com/alecjacobson/warpower/blob/4bfc0129b6bc6f5563b734e6628ff2d31f1c7796/docs/cached-exact-seed-queries.md
[cpp-api]: https://github.com/alecjacobson/shewchuk-revisited/blob/a3a316f21d61223d7ed58a63bc5ebca4a0384489/include/shewchuk/predicates.h
[cpp-ledger]: https://github.com/alecjacobson/shewchuk-revisited/blob/a3a316f21d61223d7ed58a63bc5ebca4a0384489/docs/exactness.md
[retire]: https://github.com/alecjacobson/shewchuk-revisited/blob/64a71bed87991df0c47c6be3e6144df19d461f77/docs/exactness.md
[cpp-float]: https://github.com/alecjacobson/shewchuk-revisited/blob/35c2fa4ecc36c21d6c408d14d151671ad49528aa/docs/float-filter.md

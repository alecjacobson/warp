<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Newton mesh signing: call sites and kernel timings

Investigated and measured on 2026-12-06. Newton is pinned to
[`45916101008ed9c39637c09f84c911bcfd506465`](https://github.com/newton-physics/newton/tree/45916101008ed9c39637c09f84c911bcfd506465),
and Warp to `230a8236f636770d0fa1f2f428369178e00114c3` plus the benchmark script.
This study changes no Newton production source. A subsequent
[full-example study](newton-example-sign-benchmark.md) measures real assets and
simulations, including cases where a fast substitution changes contact behavior.

## Findings

Newton uses normal signing in runtime contact paths, but its policy already
chooses **parity for watertight meshes and normal otherwise**. Normal provides
local sidedness for open collision surfaces, for which parity does not define
the same classification. Replacing those normal calls with parity would change
behavior, even where parity happens to be faster.

In this controlled benchmark of Newton kernels on synthetic meshes, topology
signing is faster than both methods in **104/104 cases**, and again in an
independent repeat. The advantage over normal is substantial in particle
contacts and mesh distance sampling, but modest in the full-surface vertex pass.
These are kernel measurements, not whole-simulation speedups or a survey of
Newton's asset library.

The following aggregates cover the **open meshes**, where the runtime currently
selects normal. Ratios divide sums of per-case median times. A speedup of 1.38×
means time falls to approximately 72% of the baseline.

| Measured work | Cases | Parity time / normal time | Normal time / topology time | Parity time / topology time |
| --- | ---: | ---: | ---: | ---: |
| Particle contact kernel | 16 | 1.490× | 1.384× | 2.062× |
| Full-surface vertex contact kernel | 16 | 1.268× | 1.050× | 1.331× |
| Mesh distance and gradient sampler | 16 | 1.613× | 1.433× | 2.312× |
| Coarse SDF grid kernel, explicit normal bake | 4 | 0.849× | 1.381× | 1.172× |

Parity is faster than normal in only 6/48 open-mesh contact/sampler cases,
but in all four open-mesh coarse-grid cases. Its open-mesh signs differ from
normal, so those timings do not establish a valid substitution.

The **closed mesh controls** expose another opportunity: topology signing also
beats the parity method Newton currently selects for these inputs.

| Measured work | Cases | Parity time / normal time | Normal time / topology time | Parity time / topology time |
| --- | ---: | ---: | ---: | ---: |
| Particle contact kernel | 16 | 2.956× | 1.295× | 3.828× |
| Full-surface vertex contact kernel | 16 | 1.883× | 1.040× | 1.958× |
| Mesh distance and gradient sampler | 16 | 2.966× | 1.328× | 3.940× |
| Coarse SDF grid kernel | 4 | 0.879× | 1.363× | 1.198× |

The large parity penalties in these contact cases agree with the earlier
[near-surface query results](sign-normal-parity-benchmark.md). The grid samples
recover the opposite normal/parity ordering. Mesh resolution alone does not
predict which method is faster.

## Where Newton uses normal signing

- **Particle contacts:** `create_soft_contacts` calls the common
  `mesh_query_point_sign` dispatcher for mesh and convex-mesh shapes, with a
  search radius based on the contact margin and particle radius. The dispatcher
  selects normal for meshes without the watertight flag.
  [Dispatch and policy](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/kernels.py#L23-L35),
  [particle query](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/kernels.py#L975-L1009).
- **Optional full-surface deformable/rigid contacts:** the vertex pass has a
  native `_mesh_partition_sign` helper with two direct normal call sites: a
  bounded search and a larger-radius recovery search. One CUDA lane performs
  the sign query and broadcasts its answer to the group. Other penetration
  probes in this module use the common dispatcher. The complete path also
  performs face/vertex and edge/edge work, which this benchmark does not time.
  [Native sign helper](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/soft_contacts_mesh.py#L66-L103),
  [vertex pass](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/soft_contacts_mesh.py#L595-L695).
- **Rigid contacts using BVH distance evaluation:** `sdf_contact.py` samples
  mesh distance/gradient through the dispatcher when a suitable texture SDF is
  unavailable. It also corrects negative normal signs beyond open boundaries.
  Textured contact recovery has additional mesh queries. The benchmark times
  the distance/gradient helper, including boundary correction, rather than the
  entire rigid narrow phase or its iterative searches.
  [Sampling and boundary correction](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/sdf_contact.py#L348-L506),
  [BVH selection](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/sdf_contact.py#L1533-L1546).
- **Optional normal-based SDF baking:** `SDF.create_from_mesh(sign_method="normal")`
  reaches `get_distance_to_mesh_normal`. The default `"auto"` chooses parity for
  watertight meshes and winding otherwise. Bake kernels specialize the chosen
  method at generation time. Faster baking does not directly speed up subsequent
  texture sampling.
  [Bake policy](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/sdf_utils.py#L637-L699),
  [bake specialization](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/sdf_texture.py#L283-L342).

An exhaustive source search at the pinned revision finds direct production
normal calls in `kernels.py`, `soft_contacts_mesh.py`, and `sdf_utils.py`.
This does not imply every Newton solver or backend executes these paths.

## Methodology

[`tools/benchmark_newton_mesh_sign.py`](../tools/benchmark_newton_mesh_sign.py)
imports the existing Newton checkout without installing another Warp version.
It clones the original Python function globals into isolated Warp modules,
preserving the original kernel bodies and substituting only the sign helper.
Normal and parity use the same runtime-dispatch kernels with different mesh
property values. The topology variant retains that dispatch, replacing the
normal branch. All three operate on the same topology-enabled Warp mesh.

For the native cooperative helper, the prototype uses a Warp function for the
query and recovery logic, with native lane-ID and shuffle helpers. It preserves
the one-leader query and group broadcast. Thus its measurement includes that
integration choice. Production integration would also need a CPU path; the
benchmark's native lane helper is deliberately CUDA-only.

The four measured workloads are:

1. Newton's complete `create_soft_contacts` kernel, including input culling,
   coordinate transforms, sign query, and contact emission.
2. Newton's complete `_detect_mesh_vertex_contacts` kernel, including sign
   recovery, partitioned sphere traversal, and face-contact emission. This is
   only the vertex pass of full-surface contact generation.
3. Newton's `sample_sdf_grad_using_mesh` function launched over query points in
   a small wrapper kernel, retaining its open-boundary correction.
4. Newton's `build_coarse_sdf_kernel`, retaining grid-coordinate generation and
   signed-distance output. Other SDF bake stages are excluded.

Inputs and timing protocol:

- An open flat sheet, an open folded sheet, a closed cube, and a closed torus,
  each at resolutions 16 and 128: 512–262,144 triangles. Vertices are shared,
  consistently oriented, and manifold, including sheet boundaries. Geometry
  generation is deterministic and uses no downloaded assets.
- Contact cases use 1,024 and 16,384 points. Surface samples are area-weighted,
  with half on either side. The radius is `0.002 * bbox_diagonal`; `near` samples
  are offset by half the radius, and `mixed` replaces half with samples at twice
  the radius. The latter exercises bounded misses and applicable recovery.
  Culling can remove some of these points before the query, as in Newton.
- Coarse grids contain `9^3 = 729` and `33^3 = 35,937` points respectively, with
  5% bounding-box-diagonal padding. Eight cells per subgrid correspond to fine
  grid resolutions 64 and 256. These are controlled sampling domains, not a
  reproduction of Newton's complete adaptive SDF allocation.
- FP32, LBVH, default four-primitive leaves, unit shape scale, identity
  transforms, a single mesh per batch, and default normal/parity query options.
  Newton's vertex pass uses block size 64; other launches use 256. Mesh and
  adjacency construction, boundary preprocessing, JIT, transfers, and refits
  are outside the timed region. Contact-counter resets are included.
- Three warmups per method, calibration with 16 captured launches, then
  4–256 launches per graph targeting at least 2 ms when the cap permits.
  Twelve CUDA-event timing rounds use six random-order/reverse-order pairs.
  Query generation and timing order use separate random generators.
- A second process repeats each resolution with identical geometry and query
  generation but a different timing-order seed. All 104 topology wins and all
  104 normal/parity orderings repeat. Recorded validation summaries also match.
  This establishes repeatability for these inputs, not broad asset coverage.
- NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb, CUDA toolkit 12.9, driver 13.2;
  four-CPU quota. Each of the four final batches holds the machine-wide
  exclusive GPU lock, including initialization and cleanup. All four report
  zero increase in CPU throttling. The timed campaigns, including per-case
  setup, take 9.46 s, 17.05 s, 7.66 s, and 17.02 s. MIG process visibility is
  restricted, so the cooperative lock cannot prove hardware-wide isolation.

Per-case medians, minima/maxima, validation summaries, and ratios for both runs
are in [`newton-mesh-sign-timings.csv`](newton-mesh-sign-timings.csv), 208 rows.
Ratios in the tables use the primary runs; no timings from earlier experiments
are substituted. Summing cases gives more weight to expensive cases and is not
a prediction of a particular application's mix of work.

## Output checks and behavior differences

All methods produced finite recorded outputs. Normal and topology produced
the same number of particle and vertex contact records in every case.
Topology and normal signs agree on all near/mixed distance-gradient samples
away from the surface (`abs(distance) > 1e-6`); parity differs on 200 open-mesh
samples. Some contact records and gradients differ because the returned
closest point/face is not bitwise identical. The CSV records row differences
using an absolute `1e-4` threshold; matching counts do not prove identical
subsequent solver behavior.

The coarse grids expose real differences:

- At the cube center `(0.5, 0.5, 0.5)`, normal returns distance `+0.5` at both
  resolutions, whereas parity and topology correctly return `-0.5`.
- At the low-resolution torus origin, normal returns approximately `-0.6492`
  in the hole, whereas parity and topology correctly return `+0.6492`.
- For the flat sheet, all 280 nonzero-distance topology/normal sign differences
  are coplanar points beyond the finite boundary. The normal-dot-offset is zero:
  old normal chooses negative, while topology chooses positive at zero. The
  high-resolution folded sheet adds eight differences beyond its open boundary.
  These do not define a global inside/outside truth for an open surface.

The runtime sampler's boundary correction is retained in the topology variant.
The baking helper has no such correction. A Newton integration should validate
contact behavior and baked-SDF semantics, especially at open boundaries, instead
of requiring bitwise agreement with the old query's known errors.

## Integration implications

1. **Establish topology eligibility.** Newton's `Mesh.is_watertight` checks edges
   after canonicalizing positions at a `1e-7` coordinate scale; its finalized
   Warp mesh keeps the original indices. Geometrically closed meshes can
   therefore have split indexed connectivity. The new query needs correctly
   shared indices and consistent edge/vertex manifold fans. Watertightness alone
   also does not establish consistent orientation or absence of self-intersections.
   [Watertightness check](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/types.py#L1540-L1574),
   [mesh construction](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/types.py#L1663-L1703).
2. **Enable adjacency at construction.** Eligible runtime and bake meshes need
   `support_sign_normal_with_topology=True`; retain the option in any relevant
   construction cache key. Storage is 12 bytes per triangle. Position-only
   updates can reuse adjacency through `mesh.refit()`; index edits need
   `mesh.refit(rebuild_topology=True)`.
3. **Update all dispatch sites.** The common Python dispatcher, the native
   cooperative helper, and the normal bake helper need coverage. Keep the
   semantic normal classification for Newton's boundary and scale corrections;
   adding a new enum value without updating those tests would change behavior.
4. **Retain the surrounding contact logic.** Newton separately accumulates
   scaled feature normals using a geometric tolerance for nonuniformly scaled
   texture witnesses. Replacing Warp's normal query does not replace that
   accumulation or all of Newton's feature tolerances.
   [Scaled feature normals](https://github.com/newton-physics/newton/blob/45916101008ed9c39637c09f84c911bcfd506465/newton/_src/geometry/sdf_contact.py#L508-L592).
5. **Measure full applications after integration.** The current results justify
   an opt-in experiment on eligible meshes. They do not establish total solver
   speedup, construction/refit amortization, mixed-mesh batch performance,
   autodiff correctness in Newton, or support for arbitrary imported assets.

## Reproduction and retained evidence

Use a checkout of the pinned Newton revision with the Warp branch containing
this benchmark. No Newton dependency needs to be installed into the Warp
environment. Run each command under the host's exclusive GPU lock:

```bash
uv run --no-sync python tools/benchmark_newton_mesh_sign.py \
    --newton /persistent/path/to/newton \
    --output outputs/newton-sign/main16 --resolution 16 --grid-size 9

uv run --no-sync python tools/benchmark_newton_mesh_sign.py \
    --newton /persistent/path/to/newton \
    --output outputs/newton-sign/main128 --resolution 128 --grid-size 33
```

Repeat with fresh output directories and `--order-seed 78163` (primary seed
48219). The output directories must not already exist.

Local raw evidence is retained under
`outputs/sign-normal-topology/newton-sign-comparison/{main16,main128,repeat16,repeat128}/`:
`metadata.json`, `results.jsonl`, and `summary.json`. Metadata records both
commit IDs, Newton source hashes, benchmark hash, arguments, visible GPU
activity, and CPU counters. The measured benchmark SHA-256 is
`d2ce9cd4780a187f30588c257e76bd1b89a56abf5baf364a264d0e48e22d915b`.
`grid-differences.json` and `inspect_grid.py` retain the additional grid-output
inspection. The temporary Newton checkout and scratch logs are removed after
the investigation; the pinned source can be fetched again for reproduction.

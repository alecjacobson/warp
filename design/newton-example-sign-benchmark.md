<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Newton examples: topology signing timings and simulation checks

Measured on 2026-12-07 with Warp `d9d5bd5f0` and Newton
[`45916101008ed9c39637c09f84c911bcfd506465`](https://github.com/newton-physics/newton/tree/45916101008ed9c39637c09f84c911bcfd506465).
These are actual example assets and simulations, following the earlier
[synthetic kernel study](newton-mesh-sign-benchmark.md). Newton is patched only in a disposable checkout.
The report and timing data are temporary MR supporting material.

## Results

All times below are GPU milliseconds. Runtime rows measure a complete collision
pass on identical saved baseline states. SDF rows measure the warmed, uncached
GPU construction work, summed across the example's meshes. Speedups apply only
to the measured work, not to the entire simulation.

| Example | Baseline signing | Timed work | Before (ms) | Topology (ms) | Speedup | Full-example validation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Bear in cloth bags | Parity | Collision pass | 0.2093 | 0.1816 | 1.15× | Both pass 300 frames, including the lift; all six bodies remain supported. |
| Bear in rigid container | No signed query exercised | Collision pass, control | 0.1497 | 0.1495 | ≈1.00× | Both pass 300 frames. |
| Style3D sweatshirt/avatar | Normal | Collision pass | 0.2500 | 0.1965 | 1.27× | Both pass 100 frames; maximum final cloth-vertex displacement between variants is 0.70 mm in the matched repeat. |
| Mesh gripper/soft grid | Parity | Collision pass | 0.1565 | 0.1539 | 1.02× | Both pass the complete 360-frame grip/lift/hold sequence. |
| RJ45 socket/plug/latch | Winding | GPU SDF construction | 44.29 | 3.064 | 14.5× | Stability tests pass, but scripted insertion stops 4.22 mm earlier and changes latch deflection. **Material behavioral change.** |
| M20 nut/bolt | Nut: winding; bolt: parity | GPU SDF construction | 2098.9 | 163.35 | 12.9× | Built-in tests pass, but sampled mesh penetration increases substantially at both 120 and 240 frames. **Material behavioral change.** |

The runtime advantage is clearest for the bear/cloth and Style3D cases. The
small gripper improvement repeated, but signing occupies only part of its
collision work. The rigid-container example is a useful negative control:
its actual trace contains triangle collision/reduction kernels, with no
signed-distance kernels. Its watertight bear *would* select parity in the signed
query dispatcher; that policy alone did not establish that this example uses it.

The signing-containing kernels account for the following times. These include
the surrounding contact work in each kernel; they are not isolated query latency.

| Example | Before (ms) | Topology (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Bear/cloth, `create_soft_contacts` | 0.06144 | 0.03282 | 1.87× |
| Style3D, `create_soft_contacts` | 0.20874 | 0.15498 | 1.35× |
| Gripper, full-surface and mesh-SDF contact kernel group | 0.11998 | 0.11372 | 1.06× |

These gains do not imply comparable end-to-end acceleration. For example,
Style3D's full step was about 49 ms in both variants; saving about 0.053 ms in
one collision pass is a small fraction of that work. Full-step measurements
include the example's host submission and solver work and follow each variant's
own evolving trajectory; they are not the matched-state performance comparison.

GPU SDF speedups also exceed the wall-time improvement of `Mesh.build_sdf()`:
RJ45 changed from about 58.4 to 16.0 ms, and nut/bolt from about 2458 to 417 ms.
These warmed wall times include host mesh/edge processing and synchronization.
Some RJ45 windows experienced CPU throttling, so GPU event times are the primary
performance measurements.

## Simulation behavior and asset limitations

Every variant runs the original example's stepping and rendering methods with a
null viewer and calls its original `test_final()`. The bag and gripper run through
their lift sequences. Nut/bolt uses the documented XPBD configuration with one
assembly/world, rather than the default 100-world MuJoCo configuration. Style3D
runs 100 frames, exceeding its 32-frame CUDA CI configuration. Simulations were
repeated independently; the final performance campaign reverses the original
baseline/topology execution order.

The built-in checks alone are insufficient for the SDF cases:

- **RJ45:** after the 100-frame idle run, the existing gizmo force controller moves
  the target 25 mm over 90 frames, then holds it for 30 frames. The baseline plug
  ends at y = -6.627 mm; topology ends at -10.844 mm under the same target. The
  latch deflection differs by about 5 degrees. Both runs remain finite and pass
  the example's broad drift check, but insertion behavior is materially different.
- **Nut/bolt:** with Newton's normal-bake edge policy applied, both 120-frame and
  240-frame variants remain finite and pass the rotation/descent checks. An
  independent geometric check samples 21 barycentric lattice points per nut
  triangle (312,312 samples, including shared-point duplicates), transforms them
  into the bolt's local frame, and queries the original geometrically closed bolt
  using seven-ray parity. At 120 frames the sampled maximum penetration is
  **0.0092 mm before versus 0.9039 mm after**; zero baseline samples and 51,802
  topology samples penetrate more than 0.1 mm. At 240 frames the corresponding
  maxima are **0.0054 versus 0.3360 mm**, with zero versus 68,655 samples over
  0.1 mm. These are sampled depths, not an exhaustive intersection certificate
  or area-weighted percentages.

The imported geometry explains why these are migration-risk cases. The bolt is
geometrically watertight according to Newton's position-canonicalized check but
has **26,892 indexed boundary edges** after Trimesh import. The nut has 10,966 and
also two indexed nonmanifold edges. RJ45's normal-loading path splits vertices:
its socket, plug, and latch have 252, 1,636, and 136 indexed boundary edges; the
socket also has nonmanifold and inconsistently oriented edges. No mesh is welded,
reoriented, or repaired in this comparison. Faster SDF construction on these
inputs does not establish an acceptable replacement.

The bear and cube fingers have closed, consistently oriented shared indices.
The Style3D avatar is open and includes 14 inconsistently oriented paired edges;
its successful tested trajectory is not a certification that arbitrary avatar
queries satisfy the topology-signing contract. The final matched repeat has
0.70 mm maximum / 0.0090 mm RMS cloth displacement between variants. Gripper
cloth displacement is 1.19 mm maximum and its hold-in-air check passes. The bag
case has 0.35 mm maximum body-position difference and 0.0165 mm maximum cloth
position difference. Contact solvers also show small run-to-run differences with
an unchanged signing method.

## Integration and measurement

The experiment enables `support_sign_normal_with_topology=True` on runtime and
bake meshes; substitutes the common signed-query dispatcher and the cooperative
full-surface helper; and replaces the normal SDF distance helper. The cooperative
helper retains its lane grouping, recovery query, and broadcast. Existing runtime
boundary corrections and mesh-property classifications remain in place.

SDF examples explicitly select `sign_method="normal"`, whose distance helper is
backed by topology signing in the modified checkout. This also applies Newton's
existing normal-bake collision-edge policy. A query-only substitution initially
left the solid-SDF edge policy in place and produced catastrophic nut/bolt
instability, including nonfinite state in a repeat. Those incomplete-integration
runs are excluded from the final SDF table; the corrected policy fixes the
instability but retains excess geometric penetration.

For runtime timing, baseline states are saved at frames 1, one-third, two-thirds,
and the final frame. Both variants upload the exact same positions and velocities
before warming and capturing 20 collision passes. Each state receives 11 CUDA
event measurements; the table averages the four per-state medians. Input-file
hashes match across the final baseline/topology pairs. Timing modifies contact
buffers only after the full evolving simulation has completed and been checked.
Signing-containing kernel groups are additionally timed with CUDA event nodes
inside a complete collision graph, preserving the surrounding work and resets.
Fine-grained event instrumentation adds overhead, particularly for the small
gripper kernels; the complete-pass timings do not have those extra event nodes.
The rigid-container trace explicitly reports no such kernels.

Each SDF is constructed once to warm compilation, then twice more with disk
caching disabled; the table sums the per-mesh mean of the two warm measurements.
GPU construction times sum instrumented kernel and builtin-kernel event durations,
including BVH/adjacency kernels. Library operations without Warp timing hooks,
transfers, allocation latency, and host work are excluded; the separate wall
times include those costs. The corrected nut/bolt bake
also repeated during the 240-frame validation run with similar times.

Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, MIG 2g.48gb, 94 SMs;
Warp 1.21.0.dev0, driver 595.58, persistent CUDA 12.9 toolkit; four-CPU container
quota. Every performance run held the machine-wide exclusive cooperative GPU
lock through initialization and cleanup. Visible activity checks found no competing
GPU process, but this MIG environment reports insufficient process permissions,
so the checks cannot prove hardware-wide isolation. CPU quota/throttling counters
are retained per run; throttling advanced in some Style3D/RJ45 windows. Captured
collision graphs avoid host submission gaps within the timed pass.

## Reproduction and retained data

The runner requires the Warp feature branch and a **disposable checkout** of the
pinned Newton revision. It restores and modifies four Newton geometry files per
variant. Extra Python packages used by these examples/checks are `usd-core`,
`trimesh`, `scipy`, `GitPython`, and `networkx`; install them into the existing
project environment. Asset URLs and SHA-256 hashes are in
[`newton-example-sign-assets.json`](newton-example-sign-assets.json). Predownload
those files under `<root>/assets/` with the manifest's relative paths.

Run all GPU commands under the machine's `gpu_run` wrapper (`exclusive` for
performance, `shared` for the penetration check). For each of `bear_cloth`,
`bear_rigid`, `style3d`, `gripper`, `rj45`, and `nut_bolt`:

```bash
uv run --no-sync tools/benchmark_newton_examples_topology.py \
    --newton <disposable-newton-checkout> --assets <root>/assets \
    --output <root>/baseline-states --example style3d --mode baseline

uv run --no-sync tools/benchmark_newton_examples_topology.py \
    --newton <disposable-newton-checkout> --assets <root>/assets \
    --output <root>/comparison --reference-output <root>/baseline-states \
    --example style3d --mode topology

uv run --no-sync tools/benchmark_newton_examples_topology.py \
    --newton <disposable-newton-checkout> --assets <root>/assets \
    --output <root>/comparison --reference-output <root>/baseline-states \
    --example style3d --mode baseline
```

For nut/bolt, additionally run both modes with `--frames 240`. Store the corrected
120/240-frame SDF runs in `normal-policy` / `normal-policy-long` below `<root>` and
run:

```bash
uv run --no-sync tools/verify_newton_nut_penetration.py --root <root>
```

The [timing CSV](newton-example-sign-timings.csv) contains individual final GPU
measurements and SDF wall times. Detailed JSON, geometry audits, source patches,
all state checkpoints, and the penetration results are retained locally under
`outputs/sign-normal-topology/newton-examples/`. `matched/` supplies the runtime
rows; `normal-policy/` supplies the final SDF rows; `normal-policy-long/` supplies
the extended nut/bolt validation. Earlier `results/` and `repeat/` runs are
exploratory/repeat evidence, not the final SDF integration. Source and downloaded
asset scratch copies are removed after measurement; the manifest reproduces them.

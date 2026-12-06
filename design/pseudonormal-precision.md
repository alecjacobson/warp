<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pseudonormal precision and FP32 performance

`wp.geometry.pseudonormal_test()` accepts either FP32 or FP64 positions,
barycentrics, and offsets. All three must use the same precision. The returned
sign has that scalar precision. The two public overloads call one generic,
inlined implementation that specializes at compile time. `wp.Mesh` and its
native closest-point query remain FP32; callers of the FP64 helper supply their
own closest feature.

## FP32 comparison

The comparison uses the prior implementation from commit `69ada58b2` and the
new implementation in the same process, on identical inputs and the same mesh.
Both query kernels write validity, sign, face, and distance. Standalone kernels
write the sign. All compared outputs are bitwise identical.

| Workload | Cases | Median paired time change | Range across cases |
| --- | ---: | ---: | ---: |
| Full FP32 closest-point query | 32 | +0.009% | −0.762% to +0.191% |
| Standalone FP32 pseudonormal | 18 | +0.002% | −0.094% to +0.128% |

Positive changes mean longer execution. These measurements show no meaningful
FP32 regression. [Per-case measurements](pseudonormal-fp32-timings.csv) retain
the before/after medians and the median of paired ratios.

The generated FP32 PTX instructions and constants are identical after
normalizing kernel symbols, compiler-generated labels, and comments. This
holds for both kernels at block sizes 128 and 256. Driver-reported registers
remain 75 for the query and 42 for the helper; local memory remains 128 and
zero bytes, respectively. The FP64 overload adds no runtime precision branch
or double arithmetic to these FP32 kernels.

The query sample comprises eight Thingi10K meshes with 4, 228, 704, 2,364,
9,996, 35,802, 191,204, and 2,451,710 faces, the same retained 10,000 bounding-box
points used in the earlier array-interface study, and 100,000-point batches
formed by repeating those points ten times. Both block sizes are tested.
The standalone sample has 100,000 queries for each of face, edge, and vertex
features on fans with valences 4, 37, and 128, at both block sizes.

Each case has three warmup launches, a warmed 16-launch calibration graph,
then 4–256 graph launches targeting approximately 2 ms. Twelve CUDA-event
rounds use six randomly ordered pairs followed by their reversed orders.
Compilation, construction, transfers, and adjacency construction are excluded.
The measured GPU is an RTX PRO 6000 Blackwell MIG 2g.48gb slice with 94 SMs,
CUDA 12.9, and driver 595.58. Three bounded exclusive cooperative GPU-lock
windows were used. MIG process visibility cannot establish hardware-wide
isolation. The container has a four-core CPU quota; its cgroup throttling
counters did not increase during the three measurement windows.

These are measurements of warmed GPU execution on this device, supported by
code-generation equivalence. They do not establish an FP64 speed claim or a
universal performance guarantee across other compilers and devices.

## Correctness coverage

### Full Thingi10K comparison with libigl FP64

All **49,630,000 signs on 4,963 meshes match libigl FP64**, including samples
within the surface-distance cutoff. Neither implementation returns an
undefined result. [Per-mesh results](pseudonormal-fp64-per-mesh.csv) record
counts and input hashes.

| Samples | Number of samples | Warp/libigl mismatches | Warp disagreements with winding | Libigl disagreements with winding |
| --- | ---: | ---: | ---: | ---: |
| All original samples | 49,630,000 | 0 | 73 | 73 |
| `d > 1e-5 * bbox_diagonal` | 49,613,294 | 0 | 62 | 62 |
| `d > 1e-3 * bbox_diagonal` | 48,001,158 | 0 | 62 | 62 |

This validates the FP64 **pseudonormal helper**, using the original double
vertices and query points, libigl's cached FP64 closest face and point, and
the exact-zero barycentrics returned by libigl's closest-feature routine.
The offset is computed in FP64. It does not exercise a Warp FP64 BVH query.
Adjacency is freshly constructed by `wp.geometry.tri_tri_adjacency` on CUDA,
and all helper signs are freshly evaluated on CUDA. The original 4,963-model
selection and all 10,000 samples per mesh are retained.

The libigl sign reference is the existing audited
`pseudonormal-tests/results/pr2586-warp-cutoff-1e-5-4963` run, built from libigl
`e810369e42090e66fc805370f9969771e93b431f`. Its pseudonormal, closest-simplex,
and face/edge/vertex-normal implementations agree with the locally available
`625e4341c085f338758a2bb529f1c335add89831`. Barycentrics come from
`results/libigl-closest-feature-4963`; closest geometry and samples come from
`results/full-4963`. For every model, the validator checks the mesh hash,
agreement between both saved libigl sign/validity records, and exact agreement
of saved face indices, closest points, distances, and winding signs. The
comparison therefore reuses the audited libigl baseline rather than claiming
a fresh libigl search. Saved corpus sign conventions are reversed before
comparison to Warp's −1-inside/+1-outside convention.

The 62 shared disagreements beyond either cutoff consist of 59 on model
1452672 and three on 1652976. The existing
[libigl FP64 diagnosis](https://github.com/alecjacobson/pseudonormal-tests/blob/main/results/libigl-double-diagnostics-17/FINDINGS.md)
attributes these respectively to a self-intersecting, nearly collapsed mesh
and nearest-feature roundoff. Those prior diagnoses were not repeated here.
The remaining 11 unmasked disagreements are within the tighter surface cutoff.
Matching libigl's signs therefore does not mean every sample agrees with the
saved winding reference or that the floating-point predicate is exact.

Twenty batches of at most 256 meshes ran under shared cooperative GPU locks.
Their processing loops totaled 80.1 seconds, including input loading,
validation, adjacency construction, transfers, and output handling. This is a
correctness-run duration, not an FP64 query-throughput measurement.

### Focused tests

The focused suite passes on CPU and CUDA, including all existing topology
query, refit, gradient, cache-invalidation, and diagnostic tests. New coverage
checks both precisions against an independently accumulated NumPy reference
for every face, edge, and vertex of a tetrahedron, and open/closed vertex fans.
FP64-specific cases include coordinates translated by `2**40`, scales of
`1e-60` and `1e60`, and positive barycentrics and offsets of `1e-100`. These
exercise values that an FP32 conversion would destroy. FP64 undefined normals
and adjacency-length errors return NaNs with diagnostics. The prior API
rejects the FP64 call at compilation.
All 19 focused tests and all 30 doctests on the affected API/runtime pages pass.

## Reproduction artifacts

The retained experiment directory is
`outputs/sign-normal-topology/fp64-interface/`. It contains the original
source snapshot, `compare.py`, paired samples and orderings, input/source
provenance, kernel properties, extracted PTX, and `ptx-verification.json`.
`verify_results.py` performs the label/comment normalization, audits paired
round order, checks source hashes, and reconciles the full-corpus CSV.
The retained timing and audit scripts target commit `c3d208108`, before the
helper was renamed to `pseudonormal_test`; run those scripts at that revision
to reproduce the archived measurements. The reusable validator below uses
the current public name.
The baseline import omits only API registration to avoid registering two
functions under the same public name; its function bodies are unchanged.
`check_baseline_rejection.py` verifies that the old API rejects FP64 inputs.
`validation-summary.json` and `validation/batch-*/` retain the full-corpus
counts, provenance, and exceptional samples. The reusable validator is
[`tools/validate_mesh_pseudonormal_precision.py`](../tools/validate_mesh_pseudonormal_precision.py).

Run GPU programs through the machine's GPU admission wrapper. For example,
with the supplied machine wrapper and a new output directory:

```bash
bash outputs/sign-normal-topology/full-timing-topology-only/gpu_run.sh exclusive \
  uv run --no-sync outputs/sign-normal-topology/fp64-interface/compare.py \
  --output repeat --file-ids 93109 68372 237626 98763 472169 78251 274379 226633

bash outputs/sign-normal-topology/full-timing-topology-only/gpu_run.sh shared \
  uv run --no-sync tools/validate_mesh_pseudonormal_precision.py \
  --corpus /home/horde/projects/pseudonormal-tests \
  --output outputs/sign-normal-topology/fp64-interface/validation-repeat-0000 \
  --offset 0 --limit 256
```

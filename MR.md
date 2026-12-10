<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Group 3×3 BSR column reductions on CUDA [GH-2553]

## Context

Prepared conjugate gradient (CG) repeatedly multiplies a sparse matrix by several right-hand sides.
For 3×3 BSR blocks, the CUDA column kernel reduces one result component and conditionally stores it
before reducing the next. Warpack traced a small slowdown in its Anvil eigensolve to this ordering.
[NVIDIA/warp#2553](https://github.com/NVIDIA/warp/issues/2553)

## What does this change?

Specialize `columns_kernel()` for `wp.static(block == 3)`. All lanes first reduce the three
components. The lanes responsible for valid output columns then write all three results under one
condition. Warp selects this path when compiling the kernel. The specialization is worth revisiting
if a future compiler makes the generic loop as fast on the same workloads.

## Validation

### Bug reproducer

The issue is a performance regression. The paired benchmarks below compare the specialized kernel
with the generic kernel from `0174f0110`, using the same Warp native build, inputs, and solver work.

### Related-code audit

The specialization applies to the CUDA column strategy for square 3×3 blocks. The batched-product
tests exercised scalar, 2×2, and 3×3 blocks in FP32 and FP64, including compact and padded rows,
partial RHS groups, scaling, aliasing, and gradient handling.

### Other validation

All 7 batched sparse-product tests and 32 multiple-RHS solver tests passed across CPU and CUDA,
including captured replay.

| Fixed-work benchmark | Baseline median | Patched median | Paired time reduction (within-run 95% CI) |
| --- | ---: | ---: | ---: |
| Prepared CG, 24 RHSs × 25 iterations | 205.43 ms | 204.79 ms | 0.31% (0.30–0.32%) |
| Anvil eigensolve, 10 outer iterations | 3244.25 ms | 3238.11 ms | 0.20% (0.10–0.30%) |

These focused CUDA-event benchmarks ran on an RTX PRO 6000 Blackwell MIG 1g.24gb with NVRTC 13.2.
CG used 40 paired rounds and produced identical outputs and iteration counts. Anvil used 20 paired
rounds with two graph captures per version sharing one solver workspace. The issue reports
improvements on an L40 with CUDA 13.4 as well. [Benchmark reproduction](https://github.com/NVIDIA/warp/issues/2553)

In a separate run to convergence, both versions recovered all 20 Anvil modes. The patched solver
converged in 16 outer iterations and the baseline in 17. The patched maximum original-system
residual was `8.54e-9`, and the maximum relative eigenvalue difference between versions was `1.37e-13`.

## Deferred work

None.

## Checklist

- [x] The changes address the 3×3 BSR column-product regression.
- [x] Existing tests cover the affected dispatch, edge cases, and solver behavior.
- [x] Runtime was measured on Blackwell and compared with the L40 results in the issue.
- [~] API documentation and design updates are inapplicable to this internal kernel specialization.
- [x] Added `changelog/2553.changed.md`.

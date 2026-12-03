<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Function floating-point compilation options

**Status**: Implemented

**Issue**: [GH-2497](https://github.com/NVIDIA/warp/issues/2497)

## Motivation

Exact predicates and error-free transforms need specific intermediate roundings.
Requiring every calling kernel to disable contraction or CUDA fast math prevents
libraries from providing that guarantee locally. A function's registration module
also does not establish a compilation boundary: Warp normally emits its body in
the calling kernel's module.

## Design

`wp.func` accepts independently optional `fuse_fp` and `fast_math` values. A
non-`None` value overrides the call site's effective policy; an omitted value
inherits it. The policy covers nested helpers, generated adjoints, custom
gradients and replay bodies. Argument expressions and subsequent caller
arithmetic retain the caller's policy. In particular, strict computation of a
subnormal derivative does not change the caller's gradient accumulation policy
or the documented behavior of CUDA floating-point atomics.

The module builder specializes user functions by resolved policy. A specialization
has its own adjoint state and native symbol, so a generic or function-valued helper
can be reached through different policies in one module. Original functions remain
in use for the module's policy. Function options participate in dependency hashes,
including options on non-head overloads, and generated specializations have
stable names across processes.

When a module has different policies, generated source selects definitions or
external declarations with `WP_FP_SCOPE`. There are at most four translation
units, one per effective pair of booleans. The kernel entry points belong to the
module's policy. Ordinary modules retain the existing single-unit compilation
path.

### CPU

Each policy is compiled and optimized separately with the embedded Clang. Strict
units disable contraction in the frontend. Their optimized LLVM modules are then
linked before object emission. Discardable library function definitions are
internalized before linking, preventing inline helpers compiled under different
policies from being coalesced. No cross-unit IR optimization is run after linking.
CPU `fast_math` retains the existing module option's behavior: it is ignored.

### CUDA

Each policy is compiled to relocatable PTX with its own NVRTC options. Weak
library function symbols in helper units receive a policy-specific suffix before
linking. The kernel unit is also compiled to PTX when policy link inputs exist.
nvJitLink combines the PTX inputs into a CUBIN. Arithmetic has therefore been
lowered with its policy before the inputs meet at the device linker.

Passing separate LTO-IR inputs compiled with different flags did not preserve the
FP64 acceptance case with CUDA 12.9: linking could reintroduce contraction. PTX
inputs avoid that optimization stage at policy boundaries. Calls within a unit
remain eligible for ordinary inlining; a required `inline=True` call across a
policy boundary is rejected.

When the user has not selected an output format, modules using function options
select CUBIN and target the device's actual architecture. Explicit PTX output,
raw LTO-IR export and the experimental LLVM CUDA compiler are rejected when
separate policies are needed. The generated source is marked as requiring link
inputs, so APIC source fallback cannot silently rebuild only one policy.

### Current restrictions

Mixed-policy modules reject native snippets and tile parameters. A scoped body
cannot override a separately compiled external or LTO builtin. These combinations
need explicit implementations before their arithmetic can satisfy the same
contract. CUDA device linking currently uses the nvJitLink support in builds with
MathDx enabled. Unsupported builds fail compilation.

Function options can increase compilation time and code size, and crossing a
policy boundary can incur a device function call. The design favors a reliable
rounding contract over cross-policy inlining.

## Testing strategy

The regression module uses runtime FP64 values `1 + 2**-27` and `1 - 2**-27`,
with both strict and ordinary calls to a shared generic helper. It compares caller
arithmetic with a control kernel for all four flag combinations on CPU and CUDA,
and verifies the exact contracted CUDA result. It covers argument-expression
scope, independent option inheritance, CUDA FP32 subnormals, generated and custom
gradients, replay, `wp.grad`, function parameters, overloads, alternate compiler
modes, decorator-only cache invalidation, and fresh-interpreter cache reuse.
Unsupported output modes and forced inlining are checked for explicit errors.
An FP32 product-roundoff regression checks four fixed input pairs under a strict
helper inside a fused kernel on CPU and CUDA. It asserts exact residuals without
timing or a recurrence workload; the performance comparison remains a separate
benchmark.

## Local validation

On Linux x86-64 with CUDA 12.9 and an RTX PRO 6000 Blackwell MIG device, 173 tests
passed across the new tests and the existing function, inlining, function-target,
module-hashing, custom-gradient, CPU PCH, CPU vectorization, and parallel-load
suites. Disabling the decorator options produced five expected numerical
assertion failures. Removing the strict policy from the FP32 product-roundoff
helper also makes its CUDA regression fail on three of the four inputs. The
native build and pre-commit checks passed.

The HTML documentation build passed with warnings treated as errors. All 233
doctest examples passed, but the strict doctest command exited unsuccessfully
because Sphinx reported signature-formatting warnings (`pop from empty list`)
for existing APIs including `from_numpy`, `full`, `launch`, and `load_module`.

## Accuracy and runtime example

Run `warp/examples/benchmarks/benchmark_func_compile_options.py` to compare
three policies on identical source and runtime inputs. Each thread calls two
helpers:

- `product_roundoff` computes the exact residual of a rounded FP32 product using
  the splitting-based TwoProduct formula. It returns only the residual, so an
  optimizing compiler can otherwise contract away an intermediate rounding that
  the formula needs. The formula is described in Algorithm 2.4 of
  [*Accurate summation, dot product and polynomial evaluation in
  complex floating point arithmetic*](https://www-pequan.lip6.fr/~graillat/papers/IC2012.pdf).
- `affine_recurrence` advances eight independent FP32 values using
  `state = state * scale + offset`. This is a synthetic arithmetic-heavy workload
  with runtime coefficients, representative of repeated affine updates or Horner
  evaluation. It accepts ordinary FP32 rounding error and benefits from FMA.

The mixed case uses a fused kernel, overrides only `product_roundoff` with
`fuse_fp=False`, and lets `affine_recurrence` inherit `True`. The controls leave
both helpers at the kernel's setting, either `True` or `False`. All cases use
`fast_math=False`, CUBIN output, no backward code, and the default block size of
256. No explicit FMA intrinsic or native snippet is used.

For the first input pair, `a = 1 + 2**-13` and `b = 1 - 2**-13`, the exact product
is `1 - 2**-26`. Its FP32 rounding is `1`, so the exact product residual is
**`-2**-26`**. The all-fused helper instead returns **`+2**-26`**, the wrong sign.
Both all-unfused and mixed policies return the correct residual. This is a
failure of the error-recovery algorithm's rounding assumptions; it does not
mean an FMA is generally less accurate than separate multiplication and addition.
An explicitly FMA-based TwoProduct is another algorithm, outside this experiment.

### Measured results

Measured on December 3, 2026 with the current branch implementation, Warp
1.21.0.dev0, CUDA toolkit 12.9, driver 595.58 (CUDA 13.2), and an NVIDIA RTX PRO
6000 Blackwell Server Edition MIG 2g.48gb device (`sm_120`).

The 262,144-thread, 1,024-step case gave these times per kernel launch:

| Policy | Median | P10-P90 | Incorrect residuals |
| --- | ---: | ---: | ---: |
| Both fused | 91.70 us | 91.68-91.74 us | 262,143 / 262,144 |
| Both unfused | 175.81 us | 175.75-175.85 us | 0 |
| Strict residual, fused recurrence | 97.95 us | 97.92-97.97 us | 0 |

The mixed version is **1.795x faster** than the correct all-unfused version, and
**6.81% slower** than the incorrect all-fused version. Across these nine cases,
mixed compilation has measurable overhead, while recovering most of the benefit
of allowing FMA in the heavy helper:

| Threads | Recurrence steps | Fused (us) | Unfused (us) | Mixed (us) | Unfused / mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 32 | 2.38 | 3.04 | 2.56 | 1.188x |
| 65,536 | 256 | 7.21 | 12.47 | 7.73 | 1.613x |
| 65,536 | 1,024 | 23.91 | 45.17 | 25.74 | 1.755x |
| 262,144 | 32 | 5.59 | 8.21 | 6.00 | 1.368x |
| 262,144 | 256 | 24.97 | 46.01 | 26.82 | 1.716x |
| 262,144 | 1,024 | 91.70 | 175.81 | 97.95 | 1.795x |
| 1,048,576 | 32 | 17.90 | 27.66 | 19.35 | 1.429x |
| 1,048,576 | 256 | 90.36 | 169.17 | 97.33 | 1.738x |
| 1,048,576 | 1,024 | 339.36 | 654.44 | 364.77 | 1.794x |

Every residual from the two correct policies matches an independent FP64
reference exactly. FP64 can represent these FP32 input products exactly. The
recurrences are checked against their FP64 closed form, with `rtol=2e-5` and
`atol=1e-6`; every policy passes. The largest measured recurrence relative error
is `1.74e-5` for all-unfused and `7.37e-6` for fused/mixed. Correctness checks
cover every thread, outside the timed region. An initial PTX inspection also
confirmed FMA instructions in the fused recurrence loop and separate rounded
multiply/add instructions in its unfused counterpart.

### Reproduction and measurement limits

From the repository, with an exclusive GPU reservation, run:

```bash
uv run --no-sync -m warp.examples.benchmarks.benchmark_func_compile_options \
    --size 262144 --steps 1024 --rounds 31 --launches 100 \
    --output function-compilation-options-run.json
```

On this Horde machine, wrap that invocation with the `gpu_run exclusive` function
defined in the machine instructions. The defaults provide a shorter demonstration
with 256 steps, 15 rounds, and 10 launches per graph. Repeat with `--size` in
`65536, 262144, 1048576` and `--steps` in `32, 256, 1024` to reproduce the sweep.
The complete [raw samples and environment record](function-compilation-options-results.json)
include the script's SHA-256 at measurement time.

For each case, all three kernels are compiled and validated, then captured in
separate CUDA graphs of 100 launches. Each graph is replayed three times for
warmup. CUDA events time each graph and the duration is divided by 100. There are
31 rounds with deterministically shuffled policy order; the table reports the
median and empirical P10-P90 spread, not a confidence interval. Input generation,
allocations, transfers, compilation, graph capture, and validation are excluded.
Outputs are overwritten on every launch. This measures warmed device throughput;
it does not predict end-to-end speedup or compilation cost in an application.

The entire sweep held the machine-wide cooperative exclusive GPU lock, including
initialization and cleanup. Before running, the GPU process query reported
`Insufficient Permissions`, so hardware-wide isolation could not be established.
The container CPU quota was four cores (`cpu.max = 400000 100000`); during the
sweep `nr_throttled` and `throttled_usec` both increased by zero. Other workloads
can still contend for CPU resources. These measurements demonstrate this workload
on this device, not a general performance guarantee for mixed policies.

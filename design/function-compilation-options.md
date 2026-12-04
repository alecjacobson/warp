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
stable names across processes. Function-valued builtin arguments are dependencies
as well. Deferred static expressions evaluated in specializations participate in
the hash, and specializations retain the original source locations.

Policy specialization is deferred until the module is used, so declaring a unique
kernel does not require later function definitions to exist yet. A provisional
declaration hash cannot deduplicate kernels whose specialized static expressions
have not been evaluated. Provisional modules remain visible to preloading, then
share a canonical module and executable once their content hashes are resolved.
Matching declared options retain registration-time deduplication and do not
require policy analysis. Deferred statics in imported helpers are resolved before
choosing the output format and architecture.
Backend-specific restrictions are checked when building that backend; neutral
hash analysis does not reject a policy that the CPU ignores.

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
CPU `fast_math` is ignored and does not create a separate policy unit. CPU tile
operations in a helper share the tile-storage pointer initialized by the kernel.
Each policy can reuse a precompiled header keyed by its frontend flags and
tile-storage linkage. Strict module settings also disable frontend contraction
when the caller supplies `-ffp-contract=fast`.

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

The PTX kernel unit also prevents separately linked tile LTO builtins from being
inlined into the kernel. Mixed-policy modules can therefore cost more than a
device-function call when the kernel uses those builtins.

When the user has not selected an output format, modules requiring separate policies
select CUBIN and target the device's actual architecture. Explicit PTX output,
raw LTO-IR export and the experimental LLVM CUDA compiler are rejected when
separate policies are needed. The generated source is marked as requiring link
inputs, so APIC source fallback cannot silently rebuild only one policy.
Rejecting an unsupported export does not prevent subsequent ordinary launches.
Modules without policy boundaries retain the existing target-architecture selection.

### Current restrictions

Tile parameters cannot cross a policy boundary; calls within one policy remain
supported. Native snippets inherit their caller's policy. Mixed-policy modules
reject nonempty `extra_cpu_preamble` or `extra_cuda_preamble` on the corresponding
target because arbitrary definitions cannot be repeated in separate units.
A scoped body cannot override a separately compiled external builtin or CUDA LTO
builtin. CPU tile matrix multiplication is compiled with the helper. These combinations
need explicit implementations before their arithmetic can satisfy the same
contract. CUDA device linking currently uses the nvJitLink support in builds with
MathDx enabled. Unsupported builds fail compilation with a linking-support
diagnostic. cuTile export rejects function options because its external LTO
linker cannot preserve their rounding contract.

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

### Run the benchmark

Reserve an otherwise idle GPU, then run:

```bash
uv run -m warp.examples.benchmarks.benchmark_func_compile_options \
    --size 262144 --steps 1024 --rounds 31 --launches 100 \
    --output function-compilation-options-run.json
```

The defaults provide a shorter demonstration with 256 steps, 15 rounds, and
10 launches per graph. Sweep thread counts and recurrence lengths to measure
how policy-call overhead changes with the amount of arithmetic per thread.

The benchmark validates all outputs before timing, warms CUDA graphs for each
policy, and reports CUDA-event timings with shuffled policy order. Compilation,
allocation, transfers, and validation are excluded. Results measure warmed device
throughput, not end-to-end application speedup. Runtime comparisons belong in
benchmark reports; the unit tests assert numerical results without timing limits.

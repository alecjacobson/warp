<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

**Temporary file.** This branch tracks `./MR.md` while the description is under review. Copy the draft below into the MR description and commit the removal of `./MR.md` before opening the MR.

---

# Add in-kernel `wp.value_and_grad()` [GH-2422]

## Context

A kernel that needs both `f(x)` and its gradient currently calls `f` and `wp.grad(f)` separately. For many Warp functions, the adjoint already computes the value during its forward replay. One example is differentiating a jet’s directional derivative to get a Hessian-vector product. Returning the directional derivative alongside that product saves a separate evaluation. [NVIDIA/warp#2422](https://github.com/NVIDIA/warp/issues/2422)

## What does this change?

`wp.value_and_grad(f)` returns a callable for use inside Warp kernels and functions. For a differentiable function with one output, the result is a flat tuple containing the value followed by the same gradients, in the same argument order, as `wp.grad(f)`. A `wp.Function` argument selects a specialization and has no gradient entry.

```python
@wp.func
def energy(x: float, stiffness: float):
    return 0.5 * stiffness * x * x


@wp.kernel(enable_backward=False)
def evaluate(out: wp.array[float]):
    value, dx, dk = wp.value_and_grad(energy)(2.0, 3.0)
    out[0] = value  # 6
    out[1] = dx  # 6
    out[2] = dk  # 2
```

As with `wp.grad()`, ordinary kernel and function calls are forward-only. A custom gradient defined with `@wp.func_grad` can use the returned values in its backward computation.

## Validation

### Bug reproducer

N/A for this feature request.

### Related-code audit

- **Replay and early returns.** In `warp/_src/codegen.py`, start with `replay_returns_forward_value()` and `add_grad_call()`. When forward and replay statements match apart from recorded return jumps, the generated adjoint captures the value at the return site taken. A replay that omits a store or loop needs a separate forward call. Built-ins, native snippets, and functions with custom gradients or replay also use their forward and adjoint entry points.
- **Saved callables and custom gradients.** Review dependency tracking for a handle such as `g = wp.value_and_grad(f)`, especially when `g` takes a `wp.Function` argument. Its target affects the module cache key. The module builder also emits declarations for adjoints invoked inside custom gradients.

### Other validation

- All 378 selected unit tests passed across CPU and an RTX PRO 6000 Blackwell MIG slice. The runs used CUDA Toolkit 12.9 and driver 13.2. CUDA 13.x toolkit validation is pending.
- A counter test checks the number of forward evaluations and observes a store that replay omits. The jet test compares both the directional derivative and the Hessian-vector product against analytic values. Runtime, register use, and JIT compile time have not been benchmarked.
- Pre-commit and the HTML documentation build passed. The full single-worker doctest run passed 232 of 233 checks, including the new API example. The CPU mesh example passed in isolation. The same failure reproduced on the base commit when a CUDA-only kernel from an earlier page was registered in the same module.

## Deferred work

None for the API implementation.

## Checklist

- [x] Changes address the feature request.
- [x] Tests cover the new behavior, error paths, and edge cases.
- [ ] Measure runtime and compilation effects across GPU architectures.
- [x] Update the API reference and differentiability guide.
- [x] Add the changelog fragment in `changelog/2422.added.md`.

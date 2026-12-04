# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
import warp._src.build
from warp.tests.unittest_utils import (
    StdErrCapture,
    StdOutCapture,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
)


@wp.func
def mul_sub_one(a: Any, b: Any):
    return a * b - type(a)(1.0)


@wp.func(module="unique")
def shadowed_function(value: float):
    return value * value


@wp.func(fuse_fp=False, fast_math=False)
def strict_mul_sub_one(a: wp.float64, b: wp.float64):
    return mul_sub_one(a, b)


@wp.func(fuse_fp=True, fast_math=True)
def relaxed_mul_sub_one(a: wp.float64, b: wp.float64):
    return mul_sub_one(a, b)


@wp.func(fuse_fp=False, fast_math=False)
def subtract_one(value: wp.float64):
    return value - wp.float64(1.0)


@wp.func(fuse_fp=False, fast_math=False)
def strict_identity(value: wp.float64):
    return value


def make_compare_kernel(fuse_fp, fast_math):
    @wp.kernel(module="unique", module_options={"fuse_fp": fuse_fp, "fast_math": fast_math})
    def compare_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        a, b = values[0], values[1]
        output[0] = strict_mul_sub_one(a, b)
        output[1] = a * b - wp.float64(1.0)
        output[2] = mul_sub_one(a, b)
        output[3] = subtract_one(a * b)
        output[4] = relaxed_mul_sub_one(a, b)
        output[5] = strict_identity(a * b - wp.float64(1.0))

    return compare_kernel


def make_control_kernel(fuse_fp, fast_math):
    @wp.kernel(module="unique", module_options={"fuse_fp": fuse_fp, "fast_math": fast_math})
    def control_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = values[0] * values[1] - wp.float64(1.0)

    return control_kernel


def test_unique_policy_deduplication(test, device):
    """Share unique modules and executables after resolving function policies."""
    for fuse_fp in (True, False):

        @wp.func(module="unique", fuse_fp=fuse_fp)
        def unique_policy_product(value: float):
            return value * 2.0

        def make_unique_kernel(product):
            @wp.kernel(module="unique", enable_backward=False)
            def unique_policy_kernel(output: wp.array[float]):
                output[0] = product(3.0)

            return unique_policy_kernel

        kernels = [make_unique_kernel(unique_policy_product) for _ in range(3)]
        test.assertTrue(all(candidate is kernels[0] for candidate in kernels))
        registered = list(wp._src.context.user_modules.values())
        test.assertTrue(all(candidate.module in registered for candidate in kernels))
        wp.force_load(device=device, modules=[candidate.module for candidate in kernels], block_dim=1, max_workers=1)
        test.assertTrue(all(candidate.module is kernels[0].module for candidate in kernels))
        result_buffer = wp.empty(1, dtype=float, device=device)
        executables = []
        for candidate in kernels:
            wp.launch(candidate, dim=1, inputs=[result_buffer], block_dim=1, device=device)
            test.assertEqual(result_buffer.numpy()[0], 6.0)
            executables.append(candidate.module.load(device, block_dim=1))
        test.assertTrue(all(executable is executables[0] for executable in executables))

    # Deferred statics must be resolved before interning, while differing tables
    # must retain distinct content and executable identities.
    kernels = [make_static_sum_kernel([1.0, 2.0, last]) for last in (3.0, 3.0, 4.0)]
    original_modules = [candidate.module for candidate in kernels]
    registered = list(wp._src.context.user_modules.values())
    test.assertTrue(all(candidate.module in registered for candidate in kernels))
    wp.force_load(device=device, modules=[candidate.module for candidate in kernels], block_dim=1, max_workers=2)
    test.assertIs(kernels[0].module, kernels[1].module)
    test.assertIsNot(kernels[0].module, kernels[2].module)
    output = wp.empty(1, dtype=float, device=device)
    for candidate, expected in zip(kernels, (6.0, 6.0, 7.0), strict=True):
        wp.launch(candidate, dim=1, inputs=[output], block_dim=1, device=device)
        test.assertEqual(output.numpy()[0], expected)

    # Retained module handles remain usable after their kernels are interned.
    @wp.func(module=original_modules[1])
    def retained_identity(value: float):
        return value

    class RetainedValue:
        value: float

    RetainedValue = wp.struct(RetainedValue, module=original_modules[1])

    @wp.kernel(module=original_modules[1], enable_backward=False)
    def retained_module_kernel(output: wp.array[float]):
        value = RetainedValue()
        value.value = 9.0
        output[0] = retained_identity(value.value)

    test.assertIs(retained_module_kernel.module, kernels[0].module)
    test.assertIs(retained_identity.module, kernels[0].module)
    test.assertIs(RetainedValue.module, kernels[0].module)
    wp.launch(retained_module_kernel, dim=1, inputs=[output], block_dim=1, device=device)
    test.assertEqual(output.numpy()[0], 9.0)
    test.assertEqual(original_modules[1].hash_module(), kernels[0].module.hash_module())
    recreated_kernel = make_static_sum_kernel([1.0, 2.0, 3.0])
    wp.launch(recreated_kernel, dim=1, inputs=[output], block_dim=1, device=device)
    test.assertEqual(output.numpy()[0], 6.0)
    test.assertIn(retained_module_kernel.module, wp._src.context.user_modules.values())


def test_imported_static_policy(test, device):
    """Resolve policies selected by deferred statics in an imported function."""

    @wp.func(module="unique", fuse_fp=False)
    def other_strict_product(a: wp.float64, b: wp.float64):
        return a * b - wp.float64(1.0)

    operations = (strict_mul_sub_one, other_strict_product)

    @wp.func(module="unique")
    def imported_static_operation(a: wp.float64, b: wp.float64):
        result = wp.float64(0.0)
        for index in range(2):
            result += wp.static(operations[index])(a, b)
        return result

    @wp.kernel(module="unique", enable_backward=False)
    def imported_static_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = imported_static_operation(values[0], values[1])

    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(imported_static_kernel, dim=1, inputs=[values, output], device=device)
    test.assertEqual(output.numpy()[0], 0.0)
    if device.is_cuda:
        with tempfile.TemporaryDirectory() as module_dir:
            paths = wp.compile_aot_module(imported_static_kernel.module, device=device, module_dir=module_dir)
            test.assertTrue(paths[0].is_file())
            test.assertEqual(paths[0].suffix, ".cubin")


def test_policy_preamble_diagnostic(test, device):
    """Name the incompatible preamble when a module needs separate policies."""
    option = "extra_cpu_preamble" if device.is_cpu else "extra_cuda_preamble"

    @wp.kernel(
        module="unique",
        enable_backward=False,
        module_options={"extra_build_options": wp.ModuleBuildOptions(**{option: "int policy_global = 1;"})},
    )
    def preamble_policy_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_mul_sub_one(values[0], values[1])

    with test.assertRaisesRegex(ValueError, rf"{option}.*function-local floating-point"):
        wp.load_module(preamble_policy_kernel.module, device=device)


def test_fp64_scopes(test, device):
    """Preserve nested policies and caller arithmetic for every module flag combination."""
    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(6, dtype=wp.float64, device=device)
    control = wp.empty(1, dtype=wp.float64, device=device)
    for fuse_fp in (False, True):
        for fast_math in (False, True):
            with test.subTest(fuse_fp=fuse_fp, fast_math=fast_math):
                compare_kernel = make_compare_kernel(fuse_fp, fast_math)
                wp.launch(make_control_kernel(fuse_fp, fast_math), dim=1, inputs=[values, control], device=device)
                expected_caller = control.numpy()[0]
                wp.launch(compare_kernel, dim=1, inputs=[values, output], device=device)
                actual = output.numpy()
                test.assertEqual(actual[0], 0.0)
                test.assertEqual(actual[1], expected_caller)
                test.assertEqual(actual[2], expected_caller)
                test.assertEqual(actual[3], 0.0)
                test.assertEqual(actual[5], expected_caller)
                if device.is_cuda:
                    test.assertEqual(actual[4], -(2.0**-54))
                compare_kernel.module.unload()
                wp.launch(compare_kernel, dim=1, inputs=[values, output], device=device)
                np.testing.assert_array_equal(output.numpy(), actual)


@wp.func(fuse_fp=False)
def strict_product_roundoff(a: float, b: float):
    product = a * b
    split_a = 4097.0 * a
    high_a = split_a - (split_a - a)
    low_a = a - high_a
    split_b = 4097.0 * b
    high_b = split_b - (split_b - b)
    low_b = b - high_b
    return low_a * low_b - (((product - high_a * high_b) - low_a * high_b) - high_a * low_b)


@wp.kernel(module="unique", module_options={"fuse_fp": True, "fast_math": False}, enable_backward=False)
def product_roundoff_kernel(products: wp.array2d[float], residuals: wp.array[float]):
    tid = wp.tid()
    residuals[tid] = strict_product_roundoff(products[tid, 0], products[tid, 1])


def test_product_roundoff(test, device):
    """Recover exact FP32 product residuals inside a kernel that permits contraction."""
    delta = 2.0**-13
    products = wp.array(
        [[1.0 + delta, 1.0 - delta], [1.0 + delta, 1.0 + delta], [1.5 + delta, 1.5 - delta], [1.5, 1.5]],
        dtype=float,
        device=device,
    )
    residuals = wp.empty(4, dtype=float, device=device)
    wp.launch(product_roundoff_kernel, dim=4, inputs=[products, residuals], device=device)
    expected = np.array([-(2.0**-26), 2.0**-26, -(2.0**-26), 0.0], dtype=np.float32)
    np.testing.assert_array_equal(residuals.numpy(), expected)


@wp.func(fast_math=False)
def preserve_subnormal(a: float, b: float):
    return a * b


@wp.func(fuse_fp=False)
def inherit_fast_math(a: float, b: float):
    return a * b


@wp.func(fast_math=True)
def flush_subnormal(a: float, b: float):
    return a * b


def make_subnormal_kernel(fast_math):
    @wp.kernel(module="unique", module_options={"fast_math": fast_math, "fuse_fp": True})
    def subnormal_kernel(values: wp.array[float], output: wp.array[float]):
        output[0] = preserve_subnormal(values[0], values[1])
        output[1] = inherit_fast_math(values[0], values[1])
        output[2] = values[0] * values[1]
        output[3] = flush_subnormal(values[0], values[1])

    return subnormal_kernel


def test_fast_math_override(test, device):
    """Preserve FP32 subnormals while independently inheriting omitted options."""
    values = wp.array([2.0**-126, 0.5], dtype=float, device=device)
    output = wp.empty(4, dtype=float, device=device)
    for fast_math in (False, True):
        wp.launch(make_subnormal_kernel(fast_math), dim=1, inputs=[values, output], device=device)
        expected = 0.0 if fast_math else 2.0**-127
        np.testing.assert_array_equal(output.numpy(), np.array([2.0**-127, expected, expected, 0.0], dtype=np.float32))


@wp.kernel(module="unique", module_options={"fast_math": True}, enable_backward=False)
def subnormal_gradient_kernel(values: wp.array[float], output: wp.array[float]):
    derivative_a, derivative_b = wp.grad(preserve_subnormal)(values[0], values[1])
    output[0] = derivative_a
    output[1] = derivative_b


def test_subnormal_gradient(test, device):
    """Preserve subnormal derivatives returned directly from a strict adjoint."""
    values = wp.array([1.0, 2.0**-127], dtype=float, device=device)
    output = wp.empty(2, dtype=float, device=device)
    wp.launch(subnormal_gradient_kernel, dim=1, inputs=[values, output], device=device)
    np.testing.assert_array_equal(output.numpy(), np.array([2.0**-127, 1.0], dtype=np.float32))


@wp.func(fuse_fp=False, fast_math=False)
def strict_custom(a: wp.float64, b: wp.float64):
    return a + b


@wp.func_grad(strict_custom)
def strict_custom_grad(a: wp.float64, b: wp.float64, adj_ret: wp.float64):
    wp.adjoint[a] += mul_sub_one(a, b) * adj_ret
    wp.adjoint[b] += adj_ret


@wp.func_replay(strict_custom)
def strict_custom_replay(a: wp.float64, b: wp.float64):
    return mul_sub_one(a, b)


@wp.kernel(module="unique", module_options={"fast_math": True, "fuse_fp": True})
def custom_gradient_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
    value = strict_custom(values[0], values[1])
    output[0] = value * value
    output[1] = value


def test_custom_gradient_and_replay(test, device):
    """Inherit forward policies in custom gradient and replay bodies."""
    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device, requires_grad=True)
    output = wp.empty(2, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(custom_gradient_kernel, dim=1, inputs=[values, output], device=device)
    np.testing.assert_array_equal(output.numpy(), [4.0, 2.0])
    tape.backward(grads={output: wp.array([1.0, 0.0], dtype=wp.float64, device=device)})
    np.testing.assert_array_equal(values.grad.numpy(), [0.0, 0.0])
    tape.zero()
    tape.backward(grads={output: wp.array([0.0, 1.0], dtype=wp.float64, device=device)})
    np.testing.assert_array_equal(values.grad.numpy(), [0.0, 1.0])


@wp.func(fuse_fp=False, fast_math=False)
def strict_invoke(target: wp.Function, a: wp.float64, b: wp.float64):
    return target(a, b)


@wp.kernel(module="unique", module_options={"fast_math": True, "fuse_fp": True}, enable_backward=False)
def function_argument_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
    output[0] = strict_invoke(mul_sub_one, values[0], values[1])
    output[1] = wp.grad(strict_mul_sub_one)(values[0], values[1])[0]


def test_function_arguments_and_grad(test, device):
    """Resolve policies through function parameters and direct gradient calls."""
    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(2, dtype=wp.float64, device=device)
    wp.launch(function_argument_kernel, dim=1, inputs=[values, output], device=device)
    np.testing.assert_array_equal(output.numpy(), [0.0, 1.0 - 2.0**-27])


def test_policy_redefinition(test, device):
    """Invalidate cached code when only a decorator option changes."""

    def product_error(a: wp.float64, b: wp.float64):
        return a * b - wp.float64(1.0)

    def make_redefined_kernel(helper):
        @wp.kernel(module="unique")
        def redefined_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
            output[0] = helper(values[0], values[1])

        return redefined_kernel

    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(1, dtype=wp.float64, device=device)
    hashes = set()
    for fuse_fp in (False, True):
        for fast_math in (False, True):
            helper = wp.func(fuse_fp=fuse_fp, fast_math=fast_math, module="unique")(product_error)
            redefined_kernel = make_redefined_kernel(helper)
            hashes.add(redefined_kernel.module.hash_module())
            wp.launch(redefined_kernel, dim=1, inputs=[values, output], device=device)
            test.assertEqual(output.numpy()[0], -(2.0**-54) if fuse_fp else 0.0)
    test.assertEqual(len(hashes), 4)


def test_scoped_gradient(test, device):
    """Differentiate through strict and ordinary specializations of a shared helper."""
    values = wp.array([1.25, 0.75], dtype=wp.float64, device=device, requires_grad=True)
    output = wp.zeros(6, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(make_compare_kernel(True, True), dim=1, inputs=[values, output], device=device)
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_array_equal(values.grad.numpy(), [4.5, 7.5])


def test_compile_modes(test, device):
    """Preserve policy boundaries in debug and unoptimized builds."""
    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(2, dtype=wp.float64, device=device)
    for options in ({"mode": "debug"}, {"optimization_level": 0}):

        @wp.kernel(module="unique", module_options={"fast_math": True} | options, enable_backward=False)
        def modes_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
            output[0] = strict_mul_sub_one(values[0], values[1])
            output[1] = values[0] * values[1] - wp.float64(1.0)

        wp.launch(modes_kernel, dim=1, inputs=[values, output], device=device)
        test.assertEqual(output.numpy()[0], 0.0)


def test_overloaded_options(test, device):
    """Apply policy overrides on a non-head overload and preserve same-policy inlining."""

    @wp.func(module="unique")
    def overloaded(a: int, b: int):
        return a * b - 1

    @wp.func(fuse_fp=False, fast_math=False, inline=True)
    def inline_product_error(a: wp.float64, b: wp.float64):
        return a * b - wp.float64(1.0)

    @wp.func(fuse_fp=False, fast_math=False, module=overloaded.module)
    def overloaded(a: wp.float64, b: wp.float64):
        return inline_product_error(a, b)

    @wp.kernel(module="unique", module_options={"fast_math": True})
    def overloaded_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = overloaded(values[0], values[1])

    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(overloaded_kernel, dim=1, inputs=[values, output], device=device)
    test.assertEqual(output.numpy()[0], 0.0)


def test_compile_time_traces(test, device):
    """Retain compiler timing traces for each separately compiled policy."""
    if wp.get_cuda_toolkit_version() < (12, 8):
        test.skipTest("NVRTC compile-time traces require CUDA Toolkit 12.8 or later")

    @wp.kernel(module="unique", module_options={"fast_math": True, "compile_time_trace": True})
    def trace_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_mul_sub_one(values[0], values[1])

    with tempfile.TemporaryDirectory() as module_dir:
        # Force the cache-publication fallback on every platform.
        Path(module_dir, "keep.txt").write_text("Keep the existing directory.")
        wp.compile_aot_module(trace_kernel.module, arch=device.arch, module_dir=module_dir, use_ptx=False)
        traces = list(Path(module_dir).rglob("*_compile-time-trace.json"))
        test.assertGreaterEqual(len(traces), 2)


def test_rejected_ptx_then_launch(test, device):
    """Launch normally after rejecting a PTX export of the same module."""

    @wp.kernel(module="unique", module_options={"block_dim": 32})
    def export_then_launch_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_mul_sub_one(values[0], values[1])

    with tempfile.TemporaryDirectory() as parent_dir:
        with test.assertRaisesRegex(ValueError, "require NVRTC compilation to CUBIN"):
            wp.compile_aot_module(
                export_then_launch_kernel.module,
                device=device,
                module_dir=Path(parent_dir, "module"),
                use_ptx=True,
            )
    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
    output = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(export_then_launch_kernel, dim=1, inputs=[values, output], device=device, block_dim=32)
    test.assertEqual(output.numpy()[0], 0.0)


def test_deferred_policy_codegen(test, device):
    """Resolve forward function references at load time for unique policy kernels."""

    @wp.kernel(module="unique")
    def forward_reference_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_mul_sub_one(values[0], values[1]) + defined_later(values[0])

    @wp.func
    def defined_later(value: wp.float64):
        return value + wp.float64(2.0)

    values = wp.array([1.0, 1.0], dtype=wp.float64, device=device)
    output = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(forward_reference_kernel, dim=1, inputs=[values, output], device=device)
    test.assertEqual(output.numpy()[0], 3.0)


def test_builtin_local_hash(test, device):
    """Keep scalar builtin arguments out of callable dependencies and hashes."""

    @wp.kernel(module="unique")
    def builtin_local_kernel(values: wp.array[wp.vec3], output: wp.array[float]):
        length = wp.length(values[0])
        shadowed_function = wp.sqrt(length)
        output[0] = wp.sqrt(shadowed_function)

    test.assertNotIn(shadowed_function.module, builtin_local_kernel.module.references)
    original_hash = builtin_local_kernel.module.hash_module()
    values = wp.array([[16.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
    output = wp.empty(1, dtype=float, device=device)
    wp.launch(builtin_local_kernel, dim=1, inputs=[values, output], device=device, block_dim=256)
    test.assertEqual(output.numpy()[0], 2.0)
    test.assertEqual(original_hash, builtin_local_kernel.module.hash_module())


def test_constant_params_policy(test, device):
    """Link a single constant parameter buffer across all policy units."""

    @wp.struct
    class PolicyParams:
        values: wp.array[wp.float64]
        output: wp.array[wp.float64]

    @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
    def constant_policy_kernel(params: PolicyParams):
        params.output[0] = strict_mul_sub_one(params.values[0], params.values[1])

    with tempfile.TemporaryDirectory() as module_dir:
        capture = StdErrCapture()
        capture.begin()
        try:
            paths = wp.compile_aot_module(constant_policy_kernel.module, device=device, module_dir=module_dir)
        finally:
            diagnostics = capture.end()
        test.assertTrue(paths[0].is_file())
    test.assertNotIn("Multiple definition", diagnostics)


def test_policy_diagnostic_lines(test, device, helper=True):
    """Report policy-unit compiler errors at their cached source line."""
    comparison = "!=" if helper else "=="
    marker = f"\n#if WP_FP_SCOPE {comparison} WP_FP_ROOT_SCOPE\n#error policy_line_marker\n#endif\n"

    @wp.kernel(module="unique", enable_backward=False)
    def diagnostic_policy_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_mul_sub_one(values[0], values[1])

    with tempfile.TemporaryDirectory() as module_dir:
        paths = wp.compile_aot_module(diagnostic_policy_kernel.module, device=device, module_dir=module_dir)
        source_path = next(Path(module_dir).glob("*.cpp" if device.is_cpu else "*.cu"))
        source = source_path.read_text().replace('#include "builtin.h"', '#include "builtin.h"' + marker, 1)
        source_path.write_text(source)
        stderr_capture = StdErrCapture()
        stdout_capture = StdOutCapture()
        stderr_capture.begin()
        stdout_capture.begin()
        try:
            with test.assertRaisesRegex(Exception, "(?:CPU|CUDA) kernel build failed"):
                if device.is_cpu:
                    warp._src.build.build_cpu(str(paths[0]), str(source_path))
                else:
                    warp._src.build.build_cuda(str(source_path), device.arch, str(paths[0]), pch_dir=None)
        finally:
            diagnostics = stdout_capture.end() + stderr_capture.end()
        line_number = source.splitlines().index("#error policy_line_marker") + 1
        test.assertRegex(diagnostics, rf"{re.escape(source_path.name)}(?:\({line_number}\)|:{line_number}:)")


def test_cubin_target_arch(test, device):
    """Preserve the configured target architecture for single-policy CUBIN exports."""

    @wp.kernel(module="unique", module_options={"cuda_output": "cubin"}, enable_backward=False)
    def cubin_target_kernel(values: wp.array[float]):
        values[0] = values[0] + 1.0

    previous_arch = wp.config.ptx_target_arch
    try:
        wp.config.ptx_target_arch = 75
        # Exercise the older-driver fallback without requiring a second driver installation.
        for driver_version in (device.runtime.driver_version, (12, 0)):
            with mock.patch.object(device.runtime, "driver_version", driver_version):
                with tempfile.TemporaryDirectory() as module_dir:
                    paths = wp.compile_aot_module(cubin_target_kernel.module, device=device, module_dir=module_dir)
                    test.assertTrue(paths[0].is_file())
                    test.assertIn(f".sm{device.get_cuda_compile_arch()}.", paths[0].name)
    finally:
        wp.config.ptx_target_arch = previous_arch


@wp.func(fuse_fp=False)
def strict_tile_body(values: wp.array[float]):
    tile = wp.tile_load(values, shape=4)
    return wp.tile_sum(tile)[0]


@wp.kernel(module="unique")
def tile_body_kernel(values: wp.array[float], output: wp.array[float]):
    output[0] = strict_tile_body(values)


@wp.func(fuse_fp=False)
def strict_texture_sample(texture: wp.Texture2D, uv: wp.vec2f):
    return (
        wp.texture_sample(texture, uv, dtype=float)
        + 2.0 * wp.texture_sample(texture, uv + wp.vec2f(0.01, 0.0), dtype=float)
        + 3.0 * wp.texture_sample(texture, uv - wp.vec2f(0.01, 0.0), dtype=float)
    )


@wp.kernel(module="unique", enable_backward=False)
def texture_scopes_kernel(textures: wp.array[wp.Texture2D], uv: wp.vec2f, output: wp.array2d[float]):
    tid = wp.tid()
    texture = textures[tid]
    output[tid, 0] = (
        wp.texture_sample(texture, uv, dtype=float)
        + 2.0 * wp.texture_sample(texture, uv + wp.vec2f(0.01, 0.0), dtype=float)
        + 3.0 * wp.texture_sample(texture, uv - wp.vec2f(0.01, 0.0), dtype=float)
    )
    output[tid, 1] = strict_texture_sample(texture, uv)


def test_texture_scopes(test, device):
    """Preserve lane-varying texture samples in both policy units."""
    textures = [
        wp.Texture2D(
            np.full((4, 4), value, dtype=np.float32),
            filter_mode=wp.TextureFilterMode.CLOSEST,
            address_mode=wp.TextureAddressMode.CLAMP,
            num_mip_levels=2,
            device=device,
        )
        for value in (1.5, 3.0, 4.5, 6.0)
    ]
    texture_array = wp.array(textures, dtype=wp.Texture2D, device=device)
    output = wp.empty((4, 2), dtype=float, device=device)
    wp.launch(texture_scopes_kernel, dim=4, inputs=[texture_array, wp.vec2f(0.5), output], device=device)
    np.testing.assert_array_equal(output.numpy(), [[9.0, 9.0], [18.0, 18.0], [27.0, 27.0], [36.0, 36.0]])


def test_specialized_static_hash(test, device):
    """Invalidate specialized code when a loop-dependent static value changes."""
    hashes = []
    for table in ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]):
        static_sum_kernel = make_static_sum_kernel(table)

        output = wp.empty(1, dtype=float, device=device)
        wp.launch(static_sum_kernel, dim=1, inputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [sum(table)])
        hashes.append(static_sum_kernel.module.get_module_hash())
    test.assertNotEqual(*hashes)


def make_static_sum_kernel(table):
    @wp.func(fuse_fp=False, module="unique")
    def strict_table_sum():
        total = 0.0
        for index in range(3):
            total += wp.static(table[index])
        return total

    @wp.kernel(module="unique", enable_backward=False)
    def static_sum_kernel(output: wp.array[float]):
        output[0] = strict_table_sum()

    return static_sum_kernel


def make_static_gradient_kernel(table):
    @wp.func(fuse_fp=False, module="unique")
    def identity_with_custom_gradient(value: float):
        return value

    @wp.func_grad(identity_with_custom_gradient)
    def custom_gradient(value: float, adj_ret: float):
        scale = 0.0
        for index in range(3):
            scale += wp.static(table[index])
        wp.adjoint[value] += scale * adj_ret

    @wp.kernel(module="unique")
    def static_gradient_kernel(values: wp.array[float], output: wp.array[float]):
        output[0] = identity_with_custom_gradient(values[0])

    return static_gradient_kernel


def test_specialized_gradient_static_hash(test, device):
    """Invalidate specialized custom gradients when their deferred static values change."""
    hashes = []
    for table in ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]):
        gradient_kernel = make_static_gradient_kernel(table)
        values = wp.ones(1, dtype=float, device=device, requires_grad=True)
        output = wp.empty(1, dtype=float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(gradient_kernel, dim=1, inputs=[values, output], device=device)
        tape.backward(output)
        np.testing.assert_array_equal(values.grad.numpy(), [sum(table)])
        hashes.append(gradient_kernel.module.get_module_hash())
    test.assertNotEqual(*hashes)


def test_crlf_policy_source(test, device):
    """Compile policy units from source files with Windows line endings."""
    evaluate_kernel = make_compare_kernel(True, False)
    wp.set_module_options({"block_dim": 1}, module=evaluate_kernel.module)
    with tempfile.TemporaryDirectory() as module_dir:
        paths = wp.compile_aot_module(evaluate_kernel.module, device=device, module_dir=module_dir, use_ptx=False)
        binary_path = paths[0]
        source_path = next(Path(module_dir).glob("*.cpp" if device.is_cpu else "*.cu"))
        source_path.write_bytes(source_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        if device.is_cpu:
            warp._src.build.build_cpu(str(binary_path), str(source_path), block_dim=1, use_precompiled_headers=False)
        else:
            warp._src.build.build_cuda(
                str(source_path), device.arch, str(binary_path), pch_dir=None, use_precompiled_headers=False
            )
        evaluate_kernel.module.load(
            device,
            binary_path=str(binary_path),
            meta_path=str(next(Path(module_dir).glob("*.meta"))),
            output_arch=None if device.is_cpu else device.arch,
        )
        values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device)
        output = wp.empty(6, dtype=wp.float64, device=device)
        wp.launch(evaluate_kernel, dim=1, inputs=[values, output], device=device, block_dim=1)
        test.assertEqual(output.numpy()[0], 0.0)


def test_tile_map_function_hash(test, device):
    """Hash function implementations and policies passed only to tile_map."""
    for fuse_fp in (None, False):
        hashes = []
        for offset in (1.0, 2.0):
            map_values_kernel = make_tile_map_kernel(fuse_fp, offset)

            values = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float, device=device)
            output = wp.empty(4, dtype=float, device=device)
            wp.launch_tiled(map_values_kernel, dim=1, inputs=[values, output], block_dim=1, device=device)
            np.testing.assert_array_equal(output.numpy(), np.arange(1, 5) + offset)
            hashes.append(map_values_kernel.module.get_module_hash(1))
        test.assertNotEqual(*hashes)


def make_tile_map_kernel(fuse_fp, offset):
    @wp.func(module="unique", fuse_fp=fuse_fp)
    def mapped_offset(value: float):
        return value + offset

    @wp.kernel(module="unique", enable_backward=False)
    def map_values_kernel(values: wp.array[float], output: wp.array[float]):
        tile = wp.tile_load(values, shape=4)
        wp.tile_store(output, wp.tile_map(mapped_offset, tile))

    return map_values_kernel


def test_aot_policy_artifact(test, device):
    """Return the actual CUBIN artifact when the configured PTX target differs."""
    previous_arch = wp.config.ptx_target_arch
    try:
        wp.config.ptx_target_arch = 75
        for strip_hash in (False, True):

            @wp.kernel(module="unique", enable_backward=False)
            def aot_policy_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
                output[0] = strict_mul_sub_one(values[0], values[1])

            with tempfile.TemporaryDirectory() as module_dir:
                paths = wp.compile_aot_module(
                    aot_policy_kernel.module, device=device, module_dir=module_dir, strip_hash=strip_hash
                )
                test.assertEqual(len(paths), 1)
                test.assertTrue(paths[0].is_file(), str(paths[0]))
                test.assertIn(f".sm{device.arch}", paths[0].name)
                test.assertEqual(paths[0].suffix, ".cubin")
    finally:
        wp.config.ptx_target_arch = previous_arch


def test_matching_policy_ptx(test, device):
    """Keep the default CUDA output format when a declared policy matches its caller."""

    @wp.func(fuse_fp=True, fast_math=False)
    def matching_product(a: float, b: float):
        return a * b

    @wp.kernel(module="unique", module_options={"fuse_fp": True, "fast_math": False}, enable_backward=False)
    def matching_policy_kernel(values: wp.array[float]):
        values[0] = matching_product(values[0], values[1])

    with tempfile.TemporaryDirectory() as module_dir:
        paths = wp.compile_aot_module(matching_policy_kernel.module, device=device, module_dir=module_dir)
        test.assertEqual(paths[0].suffix, "." + device.get_cuda_output_format(None))
        paths = wp.compile_aot_module(matching_policy_kernel.module, device=device, module_dir=module_dir, use_ptx=True)
        test.assertTrue(paths[0].is_file())
        test.assertEqual(paths[0].suffix, ".ptx")


def test_cached_process_reload(test, device):
    """Reuse one policy module in fresh interpreters without rewriting its binary."""
    command = [
        sys.executable,
        "-c",
        "\n".join(
            [
                "import json, sys",
                "import numpy as np",
                "import warp as wp",
                "wp.config.log_level = wp.LOG_WARNING",
                "from warp.tests.test_func_compile_options import product_roundoff_kernel",
                "device = wp.get_device(sys.argv[1])",
                "if device.is_cpu:",
                "    wp.set_module_options({'block_dim': 1}, module=product_roundoff_kernel.module)",
                "values = wp.array([[1.0 + 2.0**-13, 1.0 - 2.0**-13]], dtype=float, device=device)",
                "output = wp.empty(1, dtype=float, device=device)",
                "wp.launch(product_roundoff_kernel, dim=1, inputs=[values, output], device=device)",
                "np.testing.assert_array_equal(output.numpy(), [-(2.0**-26)])",
                "path = wp.compile_aot_module(product_roundoff_kernel.module, device=device)[0]",
                "print(json.dumps({'path': str(path), 'mtime': path.stat().st_mtime_ns}))",
            ]
        ),
        device.alias,
    ]
    records = []
    for _ in range(2):
        result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
        test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records.append(json.loads(result.stdout))
    test.assertEqual(records[0], records[1])


def test_native_snippet_policy(test, device):
    """Compile native snippets under each caller's floating-point policy."""
    if device.is_cpu and not {"fma", "fp-armv8"}.intersection(wp._src.context._get_cpu_feature_set()):
        test.skipTest("The CPU does not expose hardware FMA")

    @wp.func_native("return a * b - 1.0;", adj_snippet="adj_a += b * adj_ret; adj_b += a * adj_ret;")
    def native_product(a: wp.float64, b: wp.float64) -> wp.float64: ...

    @wp.func(fuse_fp=False)
    def strict_native_product(a: wp.float64, b: wp.float64):
        return native_product(a, b)

    @wp.kernel(module="unique", module_options={"cpu_compiler_flags": "-march=native -ffp-contract=fast"})
    def native_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
        output[0] = strict_native_product(values[0], values[1])
        output[1] = native_product(values[0], values[1])

    values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device=device, requires_grad=True)
    output = wp.empty(2, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(native_kernel, dim=1, inputs=[values, output], device=device)
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_array_equal(output.numpy(), [0.0, -(2.0**-54)])
    np.testing.assert_array_equal(values.grad.numpy(), 2.0 * values.numpy()[::-1])


def test_same_policy_tile_parameter(test, device):
    """Allow tile parameters within one policy of a mixed-policy module."""

    @wp.func
    def sum_tile(values: wp.tile[float, 2]):
        return wp.tile_sum(values)

    @wp.func(fuse_fp=False)
    def strict_sum(values: wp.array[float]):
        return sum_tile(wp.tile_load(values, shape=2))[0]

    @wp.kernel(module="unique")
    def same_policy_tile_kernel(values: wp.array[float], output: wp.array[float]):
        output[0] = sum_tile(wp.tile_load(values, shape=2))[0]
        output[1] = strict_sum(values)

    values = wp.array([2.0, 3.0], dtype=float, device=device, requires_grad=True)
    output = wp.empty(2, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch_tiled(same_policy_tile_kernel, dim=1, inputs=[values, output], device=device, block_dim=1)
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_array_equal(output.numpy(), [5.0, 5.0])
    np.testing.assert_array_equal(values.grad.numpy(), [2.0, 2.0])


class TestFuncCompileOptions(unittest.TestCase):
    def test_cpu_policy_precompiled_headers(self):
        """Reuse policy-specific headers without weakening strict CPU arithmetic."""
        if not {"fma", "fp-armv8"}.intersection(wp._src.context._get_cpu_feature_set()):
            self.skipTest("The CPU does not expose hardware FMA")
        comparison_kernel = make_compare_kernel(True, False)
        flags = "-march=native -ffp-contract=fast"
        wp.set_module_options({"cpu_compiler_flags": flags, "block_dim": 1}, module=comparison_kernel.module)
        with tempfile.TemporaryDirectory() as module_dir, tempfile.TemporaryDirectory() as pch_dir:
            paths = wp.compile_aot_module(comparison_kernel.module, device="cpu", module_dir=module_dir)
            source_path = next(Path(module_dir).glob("*.cpp"))
            for cached in (False, True):
                capture = StdOutCapture()
                capture.begin()
                try:
                    warp._src.build.build_cpu(
                        str(paths[0]),
                        str(source_path),
                        extra_flags=flags,
                        block_dim=1,
                        use_precompiled_headers=True,
                        pch_dir=pch_dir,
                        verbose=True,
                    )
                finally:
                    diagnostics = capture.end()
                self.assertEqual(len(list(Path(pch_dir).glob("*.pch"))), 2)
                if cached:
                    self.assertEqual(diagnostics.count("Using existing precompiled header:"), 2)
            comparison_kernel.module.unload()
            comparison_kernel.module.load(
                wp.get_device("cpu"), block_dim=1, binary_path=paths[0], meta_path=next(Path(module_dir).glob("*.meta"))
            )
            values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device="cpu")
            output = wp.empty(6, dtype=wp.float64, device="cpu")
            wp.launch(comparison_kernel, dim=1, inputs=[values, output], device="cpu", block_dim=1)
            self.assertEqual(output.numpy()[0], 0.0)
            self.assertEqual(output.numpy()[4], -(2.0**-54))

    def test_cpu_contraction_flags(self):
        """Honor module and function contraction policies over frontend flags."""
        if not {"fma", "fp-armv8"}.intersection(wp._src.context._get_cpu_feature_set()):
            self.skipTest("The CPU does not expose hardware FMA")
        values = wp.array([1.0 + 2.0**-27, 1.0 - 2.0**-27], dtype=wp.float64, device="cpu")
        output = wp.empty(6, dtype=wp.float64, device="cpu")
        for fuse_fp in (True, False):
            control_kernel = make_control_kernel(fuse_fp, False)
            wp.set_module_options(
                {"cpu_compiler_flags": "-march=native -ffp-contract=fast"}, module=control_kernel.module
            )
            wp.launch(control_kernel, dim=1, inputs=[values, output], device="cpu")
            self.assertEqual(output.numpy()[0], -(2.0**-54) if fuse_fp else 0.0)
        comparison_kernel = make_compare_kernel(True, False)
        wp.set_module_options(
            {"cpu_compiler_flags": "-march=native -ffp-contract=fast"}, module=comparison_kernel.module
        )
        wp.launch(comparison_kernel, dim=1, inputs=[values, output], device="cpu")
        np.testing.assert_array_equal(output.numpy(), [0.0, -(2.0**-54), -(2.0**-54), 0.0, -(2.0**-54), -(2.0**-54)])

    def test_cpu_strict_tile_matmul(self):
        """Compile CPU tile matrix multiplication under a strict helper policy."""

        @wp.func(fuse_fp=False)
        def strict_tile_product(values: wp.array2d[float], output: wp.array2d[float]):
            value_tile = wp.tile_load(values, shape=(2, 2))
            wp.tile_store(output, wp.tile_matmul(value_tile, value_tile))

        @wp.kernel(module="unique", enable_backward=False)
        def strict_tile_kernel(values: wp.array2d[float], output: wp.array2d[float]):
            strict_tile_product(values, output)

        values = wp.array([[1.0, 2.0], [3.0, 4.0]], dtype=float, device="cpu")
        output = wp.empty((2, 2), dtype=float, device="cpu")
        wp.launch_tiled(strict_tile_kernel, dim=1, inputs=[values, output], device="cpu", block_dim=1)
        np.testing.assert_array_equal(output.numpy(), [[7.0, 10.0], [15.0, 22.0]])

    def test_cpu_fast_math_tile_matmul(self):
        """Ignore function fast_math when compiling CPU tile matrix multiplication."""

        @wp.func(fast_math=True)
        def fast_tile_product(values: wp.array2d[float], output: wp.array2d[float]):
            value_tile = wp.tile_load(values, shape=(2, 2))
            wp.tile_store(output, wp.tile_matmul(value_tile, value_tile))

        @wp.kernel(module="unique", enable_backward=False)
        def fast_tile_kernel(values: wp.array2d[float], output: wp.array2d[float]):
            fast_tile_product(values, output)

        values = wp.array([[1.0, 2.0], [3.0, 4.0]], dtype=float, device="cpu")
        output = wp.empty((2, 2), dtype=float, device="cpu")
        wp.launch_tiled(fast_tile_kernel, dim=1, inputs=[values, output], device="cpu", block_dim=1)
        np.testing.assert_array_equal(output.numpy(), [[7.0, 10.0], [15.0, 22.0]])

    def test_cpu_fast_math_only(self):
        """Keep a single CPU policy when only the CUDA fast-math setting differs."""

        @wp.func(fast_math=True, inline=True)
        def fast_product(a: float, b: float):
            return a * b

        @wp.kernel(module="unique", module_options={"fast_math": False})
        def fast_product_kernel(values: wp.array[float]):
            values[0] = fast_product(values[0], values[1])

        with tempfile.TemporaryDirectory() as module_dir:
            wp.compile_aot_module(fast_product_kernel.module, device="cpu", module_dir=module_dir)
            source = next(Path(module_dir).glob("*.cpp")).read_text()
            self.assertNotIn("wp_function_fp_scopes", source)

    def test_specialized_source_lines(self):
        """Preserve source locations for separately compiled forward and adjoint functions."""
        evaluate_kernel = make_compare_kernel(True, False)
        wp.set_module_options({"lineinfo": True}, module=evaluate_kernel.module)
        with tempfile.TemporaryDirectory() as module_dir:
            wp.compile_aot_module(evaluate_kernel.module, device="cpu", module_dir=module_dir)
            source = next(Path(module_dir).glob("*.cpp")).read_text()
            lines, first_line = inspect.getsourcelines(strict_mul_sub_one.func)
            body_line = first_line + next(index for index, line in enumerate(lines) if "return " in line)
            self.assertIn(f'#line {body_line} "{Path(__file__).as_posix()}"', source)

    def test_cpu_tile_body(self):
        """Share CPU tile storage with a separately compiled helper without crashing."""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "\n".join(
                    [
                        "import numpy as np",
                        "import warp as wp",
                        "from warp.tests.test_func_compile_options import tile_body_kernel",
                        "values = wp.array([1., 2., 3., 4.], dtype=float, device='cpu', requires_grad=True)",
                        "output = wp.empty(1, device='cpu', requires_grad=True)",
                        "with wp.Tape() as tape:",
                        "    wp.launch_tiled(tile_body_kernel, dim=1, inputs=[values, output], device='cpu', block_dim=1)",
                        "tape.backward(output)",
                        "np.testing.assert_array_equal(output.numpy(), [10.])",
                        "np.testing.assert_array_equal(values.grad.numpy(), np.ones(4))",
                    ]
                ),
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalid_options(self):
        """Reject floating-point options that are neither booleans nor None."""
        for option in ("fuse_fp", "fast_math"):
            for value in (1, "false", 0.0):
                with self.subTest(option=option, value=value), self.assertRaisesRegex(TypeError, option):
                    wp.func(**{option: value})

    def test_forceinline_boundary(self):
        """Reject an inline requirement across incompatible floating-point policies."""

        @wp.func(fuse_fp=False, inline=True)
        def forced(a: float, b: float):
            return a * b

        with self.assertRaisesRegex(RuntimeError, "cannot require inlining across"):

            @wp.kernel(module="unique")
            def forced_kernel(values: wp.array[float]):
                values[0] = forced(values[0], values[1])

            wp.load_module(module=forced_kernel.module, device="cpu")

    def test_ptx_export_rejected(self):
        """Reject an explicit PTX export that cannot preserve policy boundaries."""
        with tempfile.TemporaryDirectory() as module_dir:
            with self.assertRaisesRegex(ValueError, "require NVRTC compilation to CUBIN"):
                wp.compile_aot_module(
                    make_compare_kernel(True, True).module,
                    arch=80,
                    module_dir=module_dir,
                    use_ptx=True,
                )

    def test_tile_parameter_rejected(self):
        """Reject a tile parameter crossing floating-point policies."""

        @wp.func(fuse_fp=False)
        def strict_tile_sum(values: wp.tile[float, 2]):
            return wp.tile_sum(values)

        @wp.kernel(module="unique")
        def tile_kernel(values: wp.array[float], output: wp.array[float]):
            value_tile = wp.tile_load(values, shape=2)
            output[0] = strict_tile_sum(value_tile)[0]

        with self.assertRaisesRegex(RuntimeError, "strict_tile_sum.*do not support tile parameters"):
            wp.load_module(module=tile_kernel.module, device="cpu")

    def test_llvm_cuda_rejected(self):
        """Reject function policies on the experimental LLVM CUDA backend."""

        @wp.kernel(module="unique", module_options={"fuse_fp": True})
        def llvm_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
            output[0] = strict_mul_sub_one(values[0], values[1])

        previous_llvm_cuda = wp.config.llvm_cuda
        try:
            wp.config.llvm_cuda = True
            with tempfile.TemporaryDirectory() as module_dir:
                with self.assertRaisesRegex(ValueError, "not supported by llvm_cuda"):
                    wp.compile_aot_module(llvm_kernel.module, arch=80, module_dir=module_dir, use_ptx=True)
        finally:
            wp.config.llvm_cuda = previous_llvm_cuda

    def test_matching_policy_llvm_cuda(self):
        """Allow LLVM CUDA compilation when a function policy matches its caller."""

        @wp.kernel(module="unique", module_options={"fuse_fp": False, "fast_math": False})
        def matching_llvm_kernel(values: wp.array[wp.float64], output: wp.array[wp.float64]):
            output[0] = strict_mul_sub_one(values[0], values[1])

        previous_llvm_cuda = wp.config.llvm_cuda
        try:
            wp.config.llvm_cuda = True
            with tempfile.TemporaryDirectory() as module_dir:
                paths = wp.compile_aot_module(matching_llvm_kernel.module, arch=80, module_dir=module_dir, use_ptx=True)
                self.assertTrue(paths[0].is_file())
        finally:
            wp.config.llvm_cuda = previous_llvm_cuda


devices = get_test_devices()
add_function_test(
    TestFuncCompileOptions, "test_same_policy_tile_parameter", test_same_policy_tile_parameter, devices=devices
)
add_function_test(TestFuncCompileOptions, "test_native_snippet_policy", test_native_snippet_policy, devices=devices)
add_function_test(
    TestFuncCompileOptions, "test_unique_policy_deduplication", test_unique_policy_deduplication, devices=devices
)
add_function_test(TestFuncCompileOptions, "test_imported_static_policy", test_imported_static_policy, devices=devices)
add_function_test(
    TestFuncCompileOptions, "test_policy_preamble_diagnostic", test_policy_preamble_diagnostic, devices=devices
)
add_function_test(TestFuncCompileOptions, "test_deferred_policy_codegen", test_deferred_policy_codegen, devices=devices)
add_function_test(TestFuncCompileOptions, "test_builtin_local_hash", test_builtin_local_hash, devices=devices)
add_function_test(TestFuncCompileOptions, "test_policy_diagnostic_lines", test_policy_diagnostic_lines, devices=devices)
add_function_test(
    TestFuncCompileOptions,
    "test_root_policy_diagnostic_lines",
    test_policy_diagnostic_lines,
    devices=get_cuda_test_devices(),
    helper=False,
)
add_function_test(
    TestFuncCompileOptions,
    "test_rejected_ptx_then_launch",
    test_rejected_ptx_then_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestFuncCompileOptions, "test_constant_params_policy", test_constant_params_policy, devices=get_cuda_test_devices()
)
add_function_test(
    TestFuncCompileOptions, "test_cubin_target_arch", test_cubin_target_arch, devices=get_cuda_test_devices()
)
add_function_test(TestFuncCompileOptions, "test_tile_map_function_hash", test_tile_map_function_hash, devices=devices)
add_function_test(
    TestFuncCompileOptions, "test_aot_policy_artifact", test_aot_policy_artifact, devices=get_cuda_test_devices()
)
add_function_test(
    TestFuncCompileOptions, "test_matching_policy_ptx", test_matching_policy_ptx, devices=get_cuda_test_devices()
)
add_function_test(TestFuncCompileOptions, "test_cached_process_reload", test_cached_process_reload, devices=devices)
add_function_test(TestFuncCompileOptions, "test_texture_scopes", test_texture_scopes, devices=get_cuda_test_devices())
add_function_test(TestFuncCompileOptions, "test_specialized_static_hash", test_specialized_static_hash, devices=devices)
add_function_test(
    TestFuncCompileOptions,
    "test_specialized_gradient_static_hash",
    test_specialized_gradient_static_hash,
    devices=devices,
)
add_function_test(TestFuncCompileOptions, "test_crlf_policy_source", test_crlf_policy_source, devices=devices)
add_function_test(TestFuncCompileOptions, "test_fp64_scopes", test_fp64_scopes, devices=devices)
add_function_test(TestFuncCompileOptions, "test_product_roundoff", test_product_roundoff, devices=devices)
add_function_test(TestFuncCompileOptions, "test_scoped_gradient", test_scoped_gradient, devices=devices)
add_function_test(
    TestFuncCompileOptions, "test_fast_math_override", test_fast_math_override, devices=get_cuda_test_devices()
)
add_function_test(
    TestFuncCompileOptions, "test_subnormal_gradient", test_subnormal_gradient, devices=get_cuda_test_devices()
)
add_function_test(
    TestFuncCompileOptions, "test_custom_gradient_and_replay", test_custom_gradient_and_replay, devices=devices
)
add_function_test(
    TestFuncCompileOptions, "test_function_arguments_and_grad", test_function_arguments_and_grad, devices=devices
)
add_function_test(
    TestFuncCompileOptions, "test_policy_redefinition", test_policy_redefinition, devices=get_cuda_test_devices()
)
add_function_test(TestFuncCompileOptions, "test_compile_modes", test_compile_modes, devices=devices)
add_function_test(TestFuncCompileOptions, "test_overloaded_options", test_overloaded_options, devices=devices)
add_function_test(
    TestFuncCompileOptions, "test_compile_time_traces", test_compile_time_traces, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.func
def mul_sub_one(a: Any, b: Any):
    return a * b - type(a)(1.0)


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
        wp.compile_aot_module(trace_kernel.module, arch=device.arch, module_dir=module_dir, use_ptx=False)
        traces = list(Path(module_dir).rglob("*_compile-time-trace.json"))
        test.assertGreaterEqual(len(traces), 2)


class TestFuncCompileOptions(unittest.TestCase):
    def test_invalid_options(self):
        """Reject floating-point options that are neither booleans nor None."""
        for option in ("fuse_fp", "fast_math"):
            for value in (1, "false", 0.0):
                with self.subTest(option=option, value=value), self.assertRaisesRegex(TypeError, option):
                    wp.func(**{option: value})

    def test_cached_process_reload(self):
        """Reuse compiled policies from a fresh Python interpreter."""
        command = [
            sys.executable,
            "-m",
            "unittest",
            "warp.tests.test_func_compile_options.TestFuncCompileOptions.test_fp64_scopes_cpu",
        ]
        if get_cuda_test_devices():
            command.append("warp.tests.test_func_compile_options.TestFuncCompileOptions.test_fp64_scopes_cuda_0")
        for _ in range(2):
            result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("(compiled)", result.stdout)
        self.assertIn("(cached)", result.stdout)

    def test_forceinline_boundary(self):
        """Reject an inline requirement across incompatible floating-point policies."""

        @wp.func(fuse_fp=False, inline=True)
        def forced(a: float, b: float):
            return a * b

        @wp.kernel(module="unique")
        def forced_kernel(values: wp.array[float]):
            values[0] = forced(values[0], values[1])

        with self.assertRaisesRegex(RuntimeError, "cannot require inlining across"):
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

    def test_native_snippet_rejected(self):
        """Reject a native snippet reached through a different floating-point policy."""

        @wp.func_native("return a * b;")
        def native_product(a: float, b: float) -> float: ...

        @wp.func(fuse_fp=False)
        def strict_native_product(a: float, b: float):
            return native_product(a, b)

        @wp.kernel(module="unique")
        def native_kernel(values: wp.array[float]):
            values[0] = strict_native_product(values[0], values[1])

        with self.assertRaisesRegex(RuntimeError, "do not support native snippets"):
            wp.load_module(module=native_kernel.module, device="cpu")

    def test_tile_parameter_rejected(self):
        """Reject a tile parameter crossing floating-point policies."""

        @wp.func(fuse_fp=False)
        def strict_tile_sum(values: wp.tile[float, 2]):
            return wp.tile_sum(values)

        @wp.kernel(module="unique")
        def tile_kernel(values: wp.array[float], output: wp.array[float]):
            value_tile = wp.tile_load(values, shape=2)
            output[0] = strict_tile_sum(value_tile)[0]

        with self.assertRaisesRegex(RuntimeError, "do not support tile parameters"):
            wp.load_module(module=tile_kernel.module, device="cpu")

    def test_llvm_cuda_rejected(self):
        """Reject function policies on the experimental LLVM CUDA backend."""

        @wp.kernel(module="unique", module_options={"fuse_fp": False})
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


devices = get_test_devices()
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

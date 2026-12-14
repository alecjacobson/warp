# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
from warp._src.context import ModuleBuilder
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def make_factor_kernel(dtype, inplace, upper, zero_opposite, mathdx, backward=False):
    @wp.kernel(module="unique", enable_backward=backward, module_options={"enable_mathdx_solver": mathdx})
    def checked_factor_kernel(
        source: wp.array2d[dtype],
        output: wp.array2d[dtype],
        status: wp.array[int],
        successful: wp.array[int],
    ):
        values = wp.tile_load(source, shape=(7, 7))
        if wp.static(inplace):
            if wp.static(upper):
                info = wp.tile_cholesky_inplace(values, fill_mode="upper", zero_opposite=zero_opposite)
            else:
                info = wp.tile_cholesky_inplace(values, fill_mode="lower", zero_opposite=zero_opposite)
            wp.tile_store(output, values)
        else:
            if wp.static(upper):
                factor, info = wp.tile_cholesky(values, fill_mode="upper")
            else:
                factor, info = wp.tile_cholesky(values, fill_mode="lower")
            wp.tile_store(output, factor)
        wp.tile_store(status, info)
        # Exercise block-uniform branching on the device result, without readback.
        if info[0] == 0:
            wp.tile_store(successful, wp.tile_ones(shape=(1,), dtype=int))
        else:
            wp.tile_store(successful, wp.tile_zeros(shape=(1,), dtype=int))

    return checked_factor_kernel


def check_status(dtype, mathdx):
    def test(test, device):
        """Check failure classification, ignored storage and recovery on the same captured graph."""
        n = 7
        rng = np.random.default_rng(42)
        host_dtype = np.float64 if dtype == wp.float64 else np.float32
        tolerance = 5e-13 if dtype == wp.float64 else 2e-6
        with wp.ScopedDevice(device):
            for upper in (False, True):
                for inplace, zero_opposite in ((False, True), (True, True), (True, False)):
                    kernel = make_factor_kernel(dtype, inplace, upper, zero_opposite, mathdx)
                    source_storage = wp.full((n, n + 3), 91.0, dtype=dtype)
                    output_storage = wp.full((n, n + 3), 91.0, dtype=dtype)
                    source, output = source_storage[:, :n], output_storage[:, :n]
                    status, successful = wp.full(1, 123, dtype=int), wp.full(1, 123, dtype=int)
                    block_dim = 64 if wp.get_device(device).is_cuda else 8
                    source.assign(np.eye(n, dtype=host_dtype))
                    # Inspect fresh code generation even when execution uses a cached binary.
                    # No cache files need to be removed to prove the selected backend.
                    selected = wp.get_device(device)
                    if selected.is_cuda and wp._src.context.runtime.core.wp_is_mathdx_enabled():
                        options = kernel.module.resolve_options(wp.config, block_dim=block_dim) | {
                            "output_arch": selected.arch
                        }
                        builder = ModuleBuilder(kernel.module, options, target="cuda")
                        test.assertEqual(bool(builder.ltoirs), mathdx)
                    wp.launch_tiled(kernel, dim=1, inputs=[source, output, status, successful], block_dim=block_dim)
                    graph = None
                    if wp.get_device(device).is_cuda:
                        with wp.ScopedCapture() as capture:
                            wp.launch_tiled(
                                kernel, dim=1, inputs=[source, output, status, successful], block_dim=block_dim
                            )
                        graph = capture.graph
                    sample = rng.normal(size=(n, n))
                    spd = (sample @ sample.T + np.eye(n)).astype(host_dtype)
                    cases = [(spd, 0), (spd * host_dtype(1e-10), 0), (spd * host_dtype(1e10), 0)]
                    # A successful factorization must not clamp tiny positive pivots.
                    cases.append((np.diag(np.geomspace(1e-32, 1, n)).astype(host_dtype), 0))
                    for pivot in (0, n - 1):
                        for value in (0.0, -1.0):
                            invalid = np.eye(n, dtype=host_dtype)
                            invalid[pivot, pivot] = value
                            cases.extend(((invalid, pivot + 1), (spd, 0)))
                    # This fails only after subtraction of a previous column.
                    indefinite = np.eye(n, dtype=host_dtype)
                    indefinite[0, 1] = indefinite[1, 0] = 2
                    cases.extend(((indefinite, 2), (spd, 0)))
                    # Exact dependence and a resolvable nearly dependent pair.
                    dependent = np.eye(n, dtype=host_dtype)
                    dependent[0, 1] = dependent[1, 0] = 1
                    cases.extend(((dependent.copy(), 2), (spd, 0)))
                    dependent[1, 1] += host_dtype(1e-10 if dtype == wp.float64 else 1e-4)
                    cases.append((dependent, 0))
                    for original, expected in cases:
                        consumed = original.copy()
                        opposite = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
                        consumed[opposite] = np.nan
                        source.assign(consumed)
                        if graph is None:
                            wp.launch_tiled(
                                kernel, dim=1, inputs=[source, output, status, successful], block_dim=block_dim
                            )
                        else:
                            wp.capture_launch(graph)
                        test.assertEqual(int(status.numpy()[0]), expected)
                        test.assertEqual(int(successful.numpy()[0]), int(expected == 0))
                        np.testing.assert_array_equal(source.numpy(), consumed)
                        np.testing.assert_array_equal(source_storage.numpy()[:, n:], 91.0)
                        np.testing.assert_array_equal(output_storage.numpy()[:, n:], 91.0)
                        if expected == 0:
                            actual = output.numpy()
                            factor = np.triu(actual) if upper else np.tril(actual)
                            np.testing.assert_allclose(
                                np.diag(factor), np.diag(np.linalg.cholesky(original)), rtol=tolerance, atol=0
                            )
                            product = factor.T @ factor if upper else factor @ factor.T
                            scale = np.linalg.norm(original)
                            np.testing.assert_allclose(
                                product / scale, original / scale, atol=tolerance, rtol=tolerance
                            )
                            if inplace and not zero_opposite:
                                test.assertTrue(np.all(np.isnan(actual[opposite])))
                            else:
                                np.testing.assert_array_equal(actual[opposite], 0)

    return test


def make_gradient_kernel(n, upper, mathdx):
    @wp.kernel(module="unique", module_options={"enable_mathdx_solver": mathdx})
    def factor_kernel(
        source: wp.array2d[wp.float64],
        checked: wp.array2d[wp.float64],
        original: wp.array2d[wp.float64],
        status: wp.array[int],
    ):
        values = wp.tile_load(source, shape=(n, n))
        if wp.static(upper):
            factor, info = wp.tile_cholesky(values, fill_mode="upper")
            legacy = wp.tile_cholesky(values, fill_mode="upper")
        else:
            factor, info = wp.tile_cholesky(values)
            legacy = wp.tile_cholesky(values)
        wp.tile_store(checked, factor)
        wp.tile_store(original, legacy)
        wp.tile_store(status, info)

    return factor_kernel


def check_gradients(mathdx):
    def test(test, device):
        """Differentiate both output arities and compare with finite differences."""
        n = 7
        rng = np.random.default_rng(128)
        sample = rng.normal(size=(n, n))
        host = sample @ sample.T + np.eye(n) * 2
        for upper in (False, True):
            factor_kernel = make_gradient_kernel(n, upper, mathdx)

            source = wp.array(host, dtype=wp.float64, device=device, requires_grad=True)
            checked = wp.empty_like(source, requires_grad=True)
            original = wp.empty_like(source, requires_grad=True)
            status = wp.empty(1, dtype=int, device=device)
            weight_host = rng.normal(size=(n, n))
            weight = wp.array(weight_host, dtype=wp.float64, device=device)
            with wp.Tape() as tape:
                wp.launch_tiled(
                    factor_kernel, dim=1, inputs=[source, checked, original, status], block_dim=32, device=device
                )
            test.assertEqual(int(status.numpy()[0]), 0)
            np.testing.assert_allclose(checked.numpy(), original.numpy(), rtol=1e-13, atol=1e-13)
            tape.backward(grads={checked: weight})
            actual = source.grad.numpy().copy()
            tape.zero()
            tape.backward(grads={original: weight})
            np.testing.assert_allclose(actual, source.grad.numpy(), rtol=1e-12, atol=1e-12)
            # Independently differentiate the selected-triangle parameterization.
            for i, j in ((0, 0), (3, 3), (0, 2) if upper else (2, 0)):
                delta = np.zeros_like(host)
                delta[i, j] = delta[j, i] = 1e-5
                plus = np.linalg.cholesky(host + delta)
                minus = np.linalg.cholesky(host - delta)
                if upper:
                    plus, minus = plus.T, minus.T
                expected = np.sum((plus - minus) * weight_host) / 2e-5
                test.assertAlmostEqual(actual[i, j], expected, delta=2e-8)

    return test


def test_ignored_status_dispatch(test, device):
    """Select the void implementation without allocating a discarded status tile."""
    for mathdx in (False, True) if wp.get_device(device).is_cuda else (False,):

        @wp.kernel(module="unique", enable_backward=False)
        def ignored_status_kernel(source: wp.array2d[wp.float64], output: wp.array2d[wp.float64]):
            values = wp.tile_load(source, shape=(8, 8))
            wp.tile_cholesky_inplace(values)
            wp.tile_store(output, values)

        wp.set_module_options({"enable_mathdx_solver": mathdx}, module=ignored_status_kernel.module)
        selected = wp.get_device(device)
        block_dim = 32 if selected.is_cuda else 8
        options = ignored_status_kernel.module.resolve_options(wp.config, block_dim=block_dim)
        options["output_arch"] = selected.arch if selected.is_cuda else None
        ModuleBuilder(ignored_status_kernel.module, options, target="cuda" if selected.is_cuda else "cpu")
        calls = [
            line.strip()
            for line in ignored_status_kernel.adj.blocks[0].body_forward
            if "wp::tile_cholesky_inplace<" in line
        ]
        test.assertEqual(len(calls), 1)
        test.assertTrue(calls[0].startswith("wp::tile_cholesky_inplace<"), calls[0])
        source = wp.array(np.eye(8) * 4, dtype=wp.float64, device=device)
        output = wp.empty_like(source)
        wp.launch_tiled(ignored_status_kernel, dim=1, inputs=[source, output], block_dim=block_dim, device=device)
        np.testing.assert_array_equal(output.numpy(), np.eye(8) * 2)


class TestTileCholeskyChecked(unittest.TestCase):
    pass


for dtype in (wp.float32, wp.float64):
    for mathdx in (False, True):
        add_function_test(
            TestTileCholeskyChecked,
            f"test_status_{dtype.__name__}_{'mathdx' if mathdx else 'native'}",
            check_status(dtype, mathdx),
            devices=get_cuda_test_devices() if mathdx else get_test_devices(),
        )
for mathdx in (False, True):
    add_function_test(
        TestTileCholeskyChecked,
        f"test_gradients_{'mathdx' if mathdx else 'native'}",
        check_gradients(mathdx),
        devices=get_cuda_test_devices() if mathdx else get_test_devices(),
    )

add_function_test(
    TestTileCholeskyChecked, "test_ignored_status_dispatch", test_ignored_status_dispatch, devices=get_test_devices()
)

if __name__ == "__main__":
    unittest.main(verbosity=2)

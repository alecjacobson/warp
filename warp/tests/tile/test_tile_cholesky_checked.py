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
                info = wp.tile_cholesky_inplace_ex(values, fill_mode="upper", zero_opposite=zero_opposite)
            else:
                info = wp.tile_cholesky_inplace_ex(values, fill_mode="lower", zero_opposite=zero_opposite)
            wp.tile_store(output, values)
        else:
            if wp.static(upper):
                factor, info = wp.tile_cholesky_ex(values, fill_mode="upper")
            else:
                factor, info = wp.tile_cholesky_ex(values, fill_mode="lower")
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
                        options = kernel.module.resolve_options(wp.config, block_dim=block_dim) | {"output_arch": selected.arch}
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
                        for value in (0.0, -1.0, np.nan, np.inf):
                            invalid = np.eye(n, dtype=host_dtype)
                            invalid[pivot, pivot] = value
                            cases.extend(((invalid, -1 if not np.isfinite(value) else pivot + 1), (spd, 0)))
                    invalid = np.eye(n, dtype=host_dtype)
                    invalid[0, n - 1] = invalid[n - 1, 0] = np.inf
                    cases.extend(((invalid, -1), (spd, 0)))
                    # This fails only after subtraction of a previous column.
                    indefinite = np.eye(n, dtype=host_dtype)
                    indefinite[0, 1] = indefinite[1, 0] = 2
                    cases.extend(((indefinite, 2), (spd, 0)))
                    overflow = np.eye(n, dtype=host_dtype)
                    overflow[0, 1] = overflow[1, 0] = np.finfo(host_dtype).max / 4
                    cases.extend(((overflow, 2), (spd, 0)))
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


def test_checked_backward_rejection(test, device):
    """Reject checked factorization when backward generation is enabled."""
    with wp.ScopedDevice(device):
        for inplace in (False, True):
            kernel = make_factor_kernel(wp.float32, inplace, False, True, False, backward=True)
            with test.assertRaisesRegex(TypeError, "Checked Cholesky does not support differentiation"):
                wp.load_module(module=kernel.module, device=device)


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
add_function_test(
    TestTileCholeskyChecked, "test_backward_rejection", test_checked_backward_rejection, devices=get_test_devices()
)

if __name__ == "__main__":
    unittest.main(verbosity=2)

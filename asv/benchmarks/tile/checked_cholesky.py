# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

import warp as wp

from ..benchmarks_utils import LAUNCHES_PER_SAMPLE, CudaEventTimer, capture_launches, setup_once
from .cholesky import make_cholesky_kernel


def make_checked_kernel(n, dtype, mathdx):
    @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": mathdx})
    def checked_kernel(matrices: wp.array3d[dtype], factors: wp.array3d[dtype], status: wp.array[int]):
        batch = wp.tid()
        values = wp.tile_load(matrices[batch], shape=(n, n))
        info = wp.tile_cholesky_inplace(values)
        wp.tile_store(factors[batch], values)
        wp.tile_store(status, info, offset=batch)

    return checked_kernel


class TileCholeskyChecked:
    """Compare ignored and stored status for projected and batched SPD tiles."""

    params = (
        [(24, 1, 128), (48, 1, 128), (96, 1, 128), (8, 4096, 128)],
        ["float32", "float64"],
        [False, True],
        [False, True],
    )
    param_names = ["workload", "precision", "mathdx", "checked"]
    timer = CudaEventTimer()
    number = 1
    repeat = 5

    @setup_once
    def setup(self, workload, precision, mathdx, checked):
        wp.init()
        if not wp.is_cuda_available():
            raise NotImplementedError("Requires CUDA")
        if mathdx and not wp._src.context.runtime.core.wp_is_mathdx_enabled():
            raise NotImplementedError("Requires MathDx")
        n, batches, block_dim = workload
        dtype = getattr(wp, precision)
        self.device = wp.get_device("cuda:0")
        rng = np.random.default_rng(42)
        random = rng.standard_normal((batches, n, n))
        source = wp.array(random @ random.transpose(0, 2, 1) / n + np.eye(n), dtype=dtype, device=self.device)
        factors = wp.empty_like(source)
        inputs = [source, factors]
        if checked:
            status = wp.empty(batches, dtype=int, device=self.device)
            inputs.append(status)
            kernel = make_checked_kernel(n, dtype, mathdx)
        else:
            kernel = make_cholesky_kernel(n, dtype, mathdx, inplace=True)
        self.command = wp.launch_tiled(
            kernel, dim=batches, inputs=inputs, block_dim=block_dim, device=self.device, record_cmd=True
        )
        self.command.launch()
        if checked:
            np.testing.assert_array_equal(status.numpy(), 0)
        self.graph = capture_launches(self.command.launch, LAUNCHES_PER_SAMPLE, self.device)

    def time_cuda(self, workload, precision, mathdx, checked):
        wp.capture_launch(self.graph)

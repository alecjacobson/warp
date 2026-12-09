# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import re
import unittest
import warnings
from unittest import mock

import numpy as np

import warp as wp
import warp._src.codegen as warp_codegen
import warp._src.context as warp_context
from warp._src.context import _smem_shortfall_clause
from warp.tests.unittest_utils import *

# Nearly every kernel in this file is declared inside its test body with module="unique", and any test-body
# kernel added here needs that marker: without it the kernel joins this file's module and changes its kernel
# set, forcing a rebuild of every kernel in the file on the next launch. Prefer module scope for new kernels,
# as static_query_kernel does, so they share one module and compile together. The shared memory message tests
# cannot, because their tile size comes from device.max_shared_memory_per_block, which is only known once a
# test is running.

CPU_SHARED_ARENA_OVERSIZE = 65537


@wp.kernel
def tile_shared_mem_oversize_kernel(out: wp.array[float]):
    tile = wp.tile_zeros(shape=CPU_SHARED_ARENA_OVERSIZE, dtype=float, storage="shared")
    out[0] = tile[0]


def _run_oversize_cpu_shared_memory():
    out = wp.empty(1, dtype=float, device="cpu")
    wp.launch_tiled(
        tile_shared_mem_oversize_kernel,
        dim=1,
        outputs=[out],
        block_dim=1,
        device="cpu",
    )


def test_tile_shared_mem_cpu_limit(test, device):
    result = run_python_subprocess(
        "import warp.tests.tile.test_tile_shared_memory as m; m._run_oversize_cpu_shared_memory()",
        timeout=60,
        hide_gpu=True,
    )
    test.assertNotEqual(result.returncode, 0, "oversized CPU tile shared-memory allocation unexpectedly succeeded")
    test.assertIn("exceeds the 256 KiB arena", result.stderr)


# checks that we can configure shared memory to the expected size
def test_tile_shared_mem_size(test, device):
    """Report the forward and backward shared-memory requirements."""
    DIM_M = 32
    DIM_N = 32

    BLOCK_DIM = 256

    @wp.kernel(module="unique")
    def compute(out: wp.array2d[float]):
        a = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared")
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 2.0

        c = a + b
        wp.tile_store(out, c)

    out = wp.empty((DIM_M, DIM_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    # check output
    assert_np_equal(out.numpy(), np.ones((DIM_M, DIM_N)) * 3.0)

    # check required shared memory
    expected_forward_bytes = DIM_M * DIM_N * 4 * 2
    expected_backward_bytes = expected_forward_bytes * 2

    # check shared memory for kernel on the device
    module_exec = compute.module.load(device, BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(compute)

    test.assertEqual(hooks.forward_smem_bytes, expected_forward_bytes)
    test.assertEqual(hooks.backward_smem_bytes, expected_backward_bytes)


# checks that we can configure shared memory > 48kb default
def test_tile_shared_memory_supports_64_kib_allocation(test, device):
    """Configure and report a 64 KiB dynamic shared-memory allocation."""
    # set dimensions that require 64kb for the forward kernel
    DIM_M = 64
    DIM_N = 128

    BLOCK_DIM = 256

    # we disable backward kernel gen since 128k is not supported on most architectures
    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array2d[float]):
        a = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared")
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 2.0

        c = a + b
        wp.tile_store(out, c)

    out = wp.empty((DIM_M, DIM_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    # check output
    assert_np_equal(out.numpy(), np.ones((DIM_M, DIM_N)) * 3.0)

    # check required shared memory
    expected_forward_bytes = DIM_M * DIM_N * 4 * 2
    expected_backward_bytes = 0

    test.assertEqual(expected_forward_bytes, 2**16)

    # check shared memory for kernel on the device
    module_exec = compute.module.load(device, BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(compute)

    test.assertEqual(hooks.forward_smem_bytes, expected_forward_bytes)
    test.assertEqual(hooks.backward_smem_bytes, expected_backward_bytes)


STATIC_QUERY_DIM = 32
STATIC_QUERY_BLOCK_DIM = 64


@wp.kernel(enable_backward=False)
def static_query_kernel(out: wp.array2d[float]):
    t = wp.tile_zeros(shape=(STATIC_QUERY_DIM, STATIC_QUERY_DIM), dtype=float, storage="shared")
    wp.tile_store(out, t)


def test_tile_static_shared_memory_query(test, device):
    """Check that the static shared memory query reports the per-block reservation."""
    BLOCK_DIM = STATIC_QUERY_BLOCK_DIM

    out = wp.zeros((STATIC_QUERY_DIM, STATIC_QUERY_DIM), dtype=float, device=device)
    wp.launch_tiled(static_query_kernel, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    module_exec = static_query_kernel.module.load(device, BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(static_query_kernel)

    static_bytes = warp_context.runtime.core.wp_cuda_get_kernel_static_shared_memory(device.context, hooks.forward)

    # every tile kernel reserves at least one unsigned int per thread for smem_base
    # (warp/native/tile.h); kernels pulling in tile_cholesky.h, bvh.h, tile_mesh.h, or
    # tile_radix_sort.h reserve more on top of that
    test.assertGreaterEqual(static_bytes, 4 * BLOCK_DIM)
    test.assertLess(static_bytes, device.max_shared_memory_per_block)

    # a null kernel handle reports failure rather than a plausible-looking zero
    test.assertEqual(warp_context.runtime.core.wp_cuda_get_kernel_static_shared_memory(device.context, None), -1)


@wp.kernel
def no_shared_tile_kernel(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def test_kernel_without_shared_tiles_reserves_no_shared_memory(test, device):
    """Check that a kernel without shared tiles reserves no static shared memory."""
    module_exec = no_shared_tile_kernel.module.load(device, STATIC_QUERY_BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(no_shared_tile_kernel)

    for entry_point in (hooks.forward, hooks.backward):
        static_bytes = warp_context.runtime.core.wp_cuda_get_kernel_static_shared_memory(device.context, entry_point)
        test.assertEqual(static_bytes, 0)


def test_tile_shared_mem_overflow_message(test, device):
    """Check that the over-budget warning names a maximum the kernel can actually reach."""
    BLOCK_DIM = 64

    # A request of the full device maximum cannot fit, because every tile kernel also
    # reserves static shared memory. Sizing from the device keeps this true on every
    # architecture, where the maximum ranges from 101,376 to 232,448 bytes.
    TILE_N = device.max_shared_memory_per_block // 4

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        t = wp.tile_zeros(shape=TILE_N, dtype=float, storage="shared")
        wp.tile_store(out, t)

    out = wp.zeros(TILE_N, dtype=float, device=device)

    # Warp's default logger routes warnings through its own showwarning, so capture
    # stderr rather than warnings.catch_warnings(record=True), which never sees them.
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as stderr:
        warnings.simplefilter("always")
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

    messages = [line for line in stderr.getvalue().splitlines() if "shared memory" in line]
    test.assertEqual(len(messages), 1, f"expected one shared memory warning, got {messages}")
    warning = messages[0]

    test.assertIn("(forward)", warning)
    test.assertIn(f"block_dim={BLOCK_DIM}", warning)
    test.assertIn(f"requests {hooks.forward_smem_bytes} bytes", warning)

    # the reported maximum must be the budget the kernel can reach, not the device limit
    available = int(re.search(r"only (\d+) bytes are available", warning).group(1))
    static = int(re.search(r"minus (\d+) bytes of static", warning).group(1))
    test.assertGreater(static, 0)
    test.assertEqual(available, device.max_shared_memory_per_block - static)
    test.assertLess(available, hooks.forward_smem_bytes)

    test.assertIsNotNone(hooks.forward_smem_shortfall)
    # Verify that the stored value is the clause fragment, not the entire warning line.
    # A regression storing the full warning would pass this test gate and produce doubled messages.
    test.assertTrue(hooks.forward_smem_shortfall.startswith("but only "))
    test.assertNotIn("Failed to configure", hooks.forward_smem_shortfall)
    test.assertIsNone(hooks.backward_smem_shortfall)

    # every launch reports the shortfall, not just the first: the warning above fires once
    # because get_kernel_hooks caches, so the error is the only diagnostic from launch two on
    for attempt in range(2):
        with suppress_native_error_output(), test.assertRaises(RuntimeError) as raised:
            wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

        message = str(raised.exception)
        test.assertIn("forward kernel requests", message, f"attempt {attempt}")
        test.assertIn("dynamic shared memory", message, f"attempt {attempt}")
        test.assertIn(f"block_dim={BLOCK_DIM}", message, f"attempt {attempt}")
        test.assertIn("tile-shared-memory-budget", message, f"attempt {attempt}")
        test.assertNotIn("invalid argument", message, f"attempt {attempt}")


def test_tile_shared_mem_backward_overflow_message(test, device):
    """Check that a forward kernel that fits is not blamed for a backward kernel that does not."""
    BLOCK_DIM = 64

    # The backward kernel needs twice the owning-tile bytes (Adjoint.get_total_required_shared_backward),
    # so 60% of the device maximum fits going forward and overflows coming back.
    TILE_N = int(device.max_shared_memory_per_block * 0.6) // 4

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        t = wp.tile_load(inp, shape=TILE_N, storage="shared")
        wp.tile_store(out, t)

    inp = wp.ones(TILE_N, dtype=float, requires_grad=True, device=device)
    out = wp.zeros(TILE_N, dtype=float, requires_grad=True, device=device)

    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as stderr:
        warnings.simplefilter("always")
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

    # the premise of this test: forward fits, backward is exactly twice as large
    test.assertEqual(hooks.backward_smem_bytes, 2 * hooks.forward_smem_bytes)
    test.assertIsNone(hooks.forward_smem_shortfall)
    test.assertIsNotNone(hooks.backward_smem_shortfall)
    # Verify that the stored value is the clause fragment, not the entire warning line.
    # A regression storing the full warning would pass this test gate and produce doubled messages.
    test.assertTrue(hooks.backward_smem_shortfall.startswith("but only "))
    test.assertNotIn("Failed to configure", hooks.backward_smem_shortfall)

    messages = [line for line in stderr.getvalue().splitlines() if "shared memory" in line]
    test.assertEqual(len(messages), 1, f"expected one shared memory warning, got {messages}")
    test.assertIn("(backward)", messages[0])

    # the forward kernel still runs
    wp.launch_tiled(compute, dim=[1], inputs=[inp], outputs=[out], block_dim=BLOCK_DIM, device=device)
    assert_np_equal(out.numpy(), np.ones(TILE_N, dtype=np.float32))

    # only the backward kernel fails, and it says why
    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp], outputs=[out], block_dim=BLOCK_DIM, device=device)

    out.grad = wp.ones(TILE_N, dtype=float, device=device)
    with suppress_native_error_output(), test.assertRaises(RuntimeError) as raised:
        tape.backward()

    message = str(raised.exception)
    test.assertIn("backward kernel requests", message)
    test.assertIn("dynamic shared memory", message)
    test.assertNotIn("invalid argument", message)


def test_tile_shared_mem_unknown_static_message(test, device):
    """Check that an unreadable static size leaves the warning generic instead of naming a wrong budget."""
    BLOCK_DIM = 64

    # same over-budget request as test_tile_shared_mem_overflow_message, so the configure
    # call genuinely fails; only the static shared memory query is faulted
    TILE_N = device.max_shared_memory_per_block // 4

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        t = wp.tile_zeros(shape=TILE_N, dtype=float, storage="shared")
        wp.tile_store(out, t)

    out = wp.zeros(TILE_N, dtype=float, device=device)

    # this kernel is unique to this test, so its hooks are resolved for the first time inside
    # the patch; a cached ModuleExec would skip the configure path and assert nothing
    with (
        mock.patch.object(
            warp_context.runtime.core, "wp_cuda_get_kernel_static_shared_memory", return_value=-1
        ) as static_query,
        warnings.catch_warnings(),
        contextlib.redirect_stderr(io.StringIO()) as stderr,
    ):
        warnings.simplefilter("always")
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

    # the premise of this test: the configure failed and the static size came back unknown
    test.assertEqual(static_query.call_count, 1)

    messages = [line for line in stderr.getvalue().splitlines() if "shared memory" in line]
    test.assertEqual(len(messages), 1, f"expected one shared memory warning, got {messages}")
    warning = messages[0]

    test.assertIn(f"Failed to configure {hooks.forward_smem_bytes} bytes", warning)
    test.assertIn("(forward)", warning)

    # with no static size there is no budget to report, so the warning must not name one
    test.assertNotIn("bytes are available", warning)
    test.assertNotIn("block_dim=", warning)

    # and nothing is retained for the launch failure to blame on shared memory
    test.assertIsNone(hooks.forward_smem_shortfall)
    test.assertIsNone(hooks.backward_smem_shortfall)


def test_tile_shared_mem_launch_error_without_shortfall(test, device):
    """Check that a launch failure with no recorded shortfall keeps the generic CUDA error."""
    BLOCK_DIM = 64

    # same over-budget request as test_tile_shared_mem_overflow_message, so the configure
    # genuinely fails and every launch fails with it; faulting only the static shared memory
    # query leaves no shortfall clause, which is also what an unrelated driver failure looks like
    TILE_N = device.max_shared_memory_per_block // 4

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        t = wp.tile_zeros(shape=TILE_N, dtype=float, storage="shared")
        wp.tile_store(out, t)

    out = wp.zeros(TILE_N, dtype=float, device=device)

    # this kernel is unique to this test, so its hooks are resolved for the first time inside
    # the patch; a cached ModuleExec would skip the configure path and assert nothing
    with (
        mock.patch.object(
            warp_context.runtime.core, "wp_cuda_get_kernel_static_shared_memory", return_value=-1
        ) as static_query,
        warnings.catch_warnings(),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        warnings.simplefilter("always")
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

    # the premise of this test: the configure failed and left nothing to blame on shared memory
    test.assertEqual(static_query.call_count, 1)
    test.assertIsNone(hooks.forward_smem_shortfall)

    # the launch fails, and the driver's own error is reported unembellished
    with suppress_native_error_output(), test.assertRaises(RuntimeError) as raised:
        wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    message = str(raised.exception)
    test.assertIn("Error launching kernel", message)
    test.assertIn("invalid argument", message)
    test.assertNotIn("dynamic shared memory", message)
    test.assertNotIn("bytes are available", message)
    test.assertNotIn("tile-shared-memory-budget", message)


def test_tile_shared_mem_occupancy_query_message(test, device):
    """Check that a failed occupancy query explains an over-budget kernel too."""
    TILE_N = device.max_shared_memory_per_block // 4

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        t = wp.tile_zeros(shape=TILE_N, dtype=float, storage="shared")
        wp.tile_store(out, t)

    # get_suggested_block_size loads at the module's default block_dim, so resolve the hooks the
    # same way here and swallow the load-time warning
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("always")
        hooks = compute.module.load(device).get_kernel_hooks(compute)

    test.assertIsNotNone(hooks.forward_smem_shortfall)

    # cuOccupancyMaxPotentialBlockSize reports success with a block size of zero on some drivers
    # rather than failing, so fault the query itself to reach the failure branch
    with (
        mock.patch.object(warp_context.runtime.core, "wp_cuda_get_suggested_block_size", return_value=False),
        test.assertRaises(RuntimeError) as raised,
    ):
        wp.get_suggested_block_size(compute, device=device)

    message = str(raised.exception)
    test.assertIn("CUDA occupancy query failed", message)
    test.assertIn(f"forward kernel requests {hooks.forward_smem_bytes} bytes", message)
    test.assertIn(hooks.forward_smem_shortfall, message)
    test.assertIn("tile-shared-memory-budget", message)


def test_tile_shared_mem_deterministic_launch_message(test, device):
    """Check that deterministic mode's separate launch path explains an over-budget kernel too."""
    BLOCK_DIM = 64

    TILE_N = device.max_shared_memory_per_block // 4

    # The scatter atomic is what routes this launch through launch_deterministic, which owns a
    # launch site of its own. Setting the mode per module keeps it off warp.config.
    @wp.kernel(
        enable_backward=False,
        module="unique",
        module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN},
    )
    def compute(out: wp.array[float], dest: wp.array[int], acc: wp.array[float]):
        t = wp.tile_zeros(shape=TILE_N, dtype=float, storage="shared")
        wp.tile_store(out, t)
        wp.atomic_add(acc, dest[0], 1.0)

    out = wp.zeros(TILE_N, dtype=float, device=device)
    dest = wp.zeros(1, dtype=int, device=device)
    acc = wp.zeros(1, dtype=float, device=device)

    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("always")
        hooks = compute.module.load(device, BLOCK_DIM).get_kernel_hooks(compute)

    # the premise of this test: the request is over budget, and launch() dispatches on exactly
    # these two conditions, so meeting them is what proves the deterministic path is taken
    test.assertIsNotNone(hooks.forward_smem_shortfall)
    test.assertIsNotNone(hooks.det_launch_meta)
    test.assertTrue(hooks.det_launch_meta.needs_deterministic)

    with suppress_native_error_output(), test.assertRaises(RuntimeError) as raised:
        wp.launch_tiled(compute, dim=[1], inputs=[out, dest, acc], block_dim=BLOCK_DIM, device=device)

    message = str(raised.exception)
    test.assertIn("forward kernel requests", message)
    test.assertIn(hooks.forward_smem_shortfall, message)
    test.assertIn("tile-shared-memory-budget", message)
    test.assertNotIn("invalid argument", message)


# checks shared tile state during graph replay and CUDA dynamic shared memory configuration
def test_tile_shared_mem_graph(test, device):
    """Preserve block dimensions and shared-memory requirements during graph replay."""
    DIM_M = 32
    DIM_N = 32

    BLOCK_DIM = 256

    @wp.kernel(module="unique")
    def compute(out: wp.array2d[float]):
        a = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared")
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 2.0

        # Every lane contributes to the same shared element, so replaying the
        # graph correctly requires preserving the captured block dimension and
        # synchronizing the lanes around the shared tile operation.
        wp.tile_scatter_add(a, 0, 0, 1.0, True)
        c = a + b
        wp.tile_store(out, c)

    out = wp.empty((DIM_M, DIM_N), dtype=float, device=device)

    # preload the unique module
    wp.load_module(compute.module, device=device, block_dim=BLOCK_DIM)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    wp.capture_launch(capture.graph)

    # check output
    expected = np.ones((DIM_M, DIM_N), dtype=np.float32) * 3.0
    expected[0, 0] += BLOCK_DIM
    assert_np_equal(out.numpy(), expected)

    if wp.get_device(device).is_cuda:
        # check required dynamic shared memory
        expected_forward_bytes = DIM_M * DIM_N * 4 * 2
        expected_backward_bytes = expected_forward_bytes * 2

        # check shared memory for kernel on the device
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

        test.assertEqual(hooks.forward_smem_bytes, expected_forward_bytes)
        test.assertEqual(hooks.backward_smem_bytes, expected_backward_bytes)


# checks that stack allocations work for user functions
def test_tile_function_allocations_use_peak_shared_memory(test, device):
    """Report the peak shared-memory allocation across tile function calls."""
    DIM_M = 64
    DIM_N = 64

    SMALL_DIM_M = 64 // 4
    SMALL_DIM_N = 64 // 4

    BLOCK_DIM = 256

    @wp.func
    def add_tile_small():
        a = wp.tile_ones(shape=(SMALL_DIM_M, SMALL_DIM_N), dtype=float, storage="shared")
        b = wp.tile_ones(shape=(SMALL_DIM_M, SMALL_DIM_N), dtype=float, storage="shared") * 2.0

        return a + b

    @wp.func
    def add_tile_big():
        a = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared")
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 2.0

        return a + b

    @wp.kernel(module="unique")
    def compute(out: wp.array2d[float]):
        s = add_tile_small()
        b = add_tile_big()

        wp.tile_store(out, b)

    out = wp.empty((DIM_M, DIM_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    # check shared memory for kernel on the device
    module_exec = compute.module.load(device, BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(compute)

    # ensure that total required dynamic shared is the larger of the two tiles
    expected_required_shared = 64 * 64 * 4 * 2

    test.assertEqual(hooks.forward_smem_bytes, expected_required_shared)
    test.assertEqual(hooks.backward_smem_bytes, expected_required_shared * 2)


def test_tile_function_returned_tile_reserves_shared_memory(test, device):
    """Reserve shared memory for a returned tile that the caller moves to shared storage."""
    DIM = 16
    BLOCK_DIM = 128

    @wp.func
    def double_tile(a: wp.array[float]):
        t = wp.tile_load(a, shape=DIM)
        return wp.tile_map(wp.add, t, t)

    @wp.kernel(module="unique")
    def compute(a: wp.array[float], out: wp.array2d[float]):
        t = double_tile(a)
        # broadcasting needs its input in shared memory, which also moves the callee's tile there
        wp.tile_store(out, wp.tile_broadcast(t, shape=(DIM, DIM)))

    a = wp.array(np.arange(DIM, dtype=np.float32), device=device, requires_grad=True)
    out = wp.zeros((DIM, DIM), dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[a], outputs=[out], block_dim=BLOCK_DIM, device=device)

    assert_np_equal(out.numpy(), np.tile(2.0 * np.arange(DIM, dtype=np.float32), (DIM, 1)))

    tape.backward(grads={out: wp.ones_like(out)})
    assert_np_equal(a.grad.numpy(), np.full(DIM, 2.0 * DIM, dtype=np.float32))

    if wp.get_device(device).is_cuda:
        module_exec = compute.module.load(device, BLOCK_DIM)
        hooks = module_exec.get_kernel_hooks(compute)

        # the tile in the kernel and the tile in the function
        expected_forward_bytes = 2 * DIM * 4

        test.assertEqual(hooks.forward_smem_bytes, expected_forward_bytes)
        test.assertEqual(hooks.backward_smem_bytes, expected_forward_bytes * 2)


def test_tile_grad_call_reserves_shared_memory(test, device):
    """Reserve shared memory for the adjoint that a ``wp.grad()`` call runs."""
    DIM = 16
    BLOCK_DIM = 64

    @wp.func
    def sum_squares(x: float):
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
        return wp.tile_sum(t * t)[0]

    @wp.func
    def scaled(x: float):
        return float(DIM * DIM) * x

    @wp.func_grad(scaled)
    def adj_scaled(x: float, adj_ret: float):
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * adj_ret
        wp.adjoint[x] += wp.tile_sum(t)[0]

    # The four kernels share a module and a block dimension, so a cold cache compiles once.
    module = "test_tile_grad_call_reserves_shared_memory"

    # The reverse pass of this kernel runs the adjoint of sum_squares(), so its
    # backward size is the size of that adjoint's frame.
    @wp.kernel(module=module)
    def call(x: wp.array[float], out: wp.array[float]):
        out[0] = sum_squares(x[0])

    @wp.kernel(module=module, enable_backward=False)
    def grad(x: wp.array[float], out: wp.array[float]):
        out[0] = wp.grad(sum_squares)(x[0])

    # With its backward pass enabled, a kernel replays the wp.grad() call.
    @wp.kernel(module=module)
    def replayed_grad(x: wp.array[float], out: wp.array[float]):
        out[0] = wp.grad(sum_squares)(x[0])

    # Only the custom gradient of scaled() owns a tile.
    @wp.kernel(module=module, enable_backward=False)
    def custom_grad(x: wp.array[float], out: wp.array[float]):
        out[0] = wp.grad(scaled)(x[0])

    x = wp.array([0.5], dtype=float, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    def launch(kernel):
        # several kernels write the same value, so no launch may pass on what the last one left
        out.zero_()
        with warnings.catch_warnings():
            # replayed_grad warns that gradients do not flow through wp.grad()
            warnings.simplefilter("ignore")
            wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
            return kernel.module.load(device, BLOCK_DIM).get_kernel_hooks(kernel)

    adjoint_bytes = launch(call).backward_smem_bytes
    test.assertGreater(adjoint_bytes, 0)

    hooks = launch(grad)
    assert_np_equal(out.numpy(), np.array([DIM * DIM], dtype=np.float32))
    test.assertEqual(hooks.forward_smem_bytes, adjoint_bytes)

    hooks = launch(replayed_grad)
    assert_np_equal(out.numpy(), np.array([DIM * DIM], dtype=np.float32))
    test.assertEqual(hooks.forward_smem_bytes, adjoint_bytes)
    test.assertEqual(hooks.backward_smem_bytes, adjoint_bytes)

    # The backward kernel runs the adjoint of sum_squares() again, in the shared memory it reserved.
    x_grad = wp.array([0.5], dtype=float, device=device, requires_grad=True)
    out_grad = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with wp.Tape() as tape:
            wp.launch_tiled(
                replayed_grad, dim=[1], inputs=[x_grad], outputs=[out_grad], block_dim=BLOCK_DIM, device=device
            )
        tape.backward(grads={out_grad: wp.ones_like(out_grad)})
    assert_np_equal(out_grad.numpy(), np.array([DIM * DIM], dtype=np.float32))
    # gradients do not flow through wp.grad()
    assert_np_equal(x_grad.grad.numpy(), np.zeros(1, dtype=np.float32))

    hooks = launch(custom_grad)
    assert_np_equal(out.numpy(), np.array([DIM * DIM], dtype=np.float32))
    test.assertGreaterEqual(hooks.forward_smem_bytes, DIM * DIM * 4)

    # wp.value_and_grad() takes the value of sum_squares() from the replay inside its adjoint,
    # and calls scaled() before its custom gradient.
    @wp.kernel(module="unique", enable_backward=False)
    def value_and_grad(x: wp.array[float], out: wp.array[float]):
        value, dx = wp.value_and_grad(sum_squares)(x[0])
        out[0] = value + dx

    @wp.kernel(module="unique", enable_backward=False)
    def custom_value_and_grad(x: wp.array[float], out: wp.array[float]):
        value, dx = wp.value_and_grad(scaled)(x[0])
        out[0] = value + dx

    hooks = launch(value_and_grad)
    assert_np_equal(out.numpy(), np.array([0.25 * DIM * DIM + DIM * DIM], dtype=np.float32))
    test.assertEqual(hooks.forward_smem_bytes, adjoint_bytes)

    hooks = launch(custom_value_and_grad)
    assert_np_equal(out.numpy(), np.array([0.5 * DIM * DIM + DIM * DIM], dtype=np.float32))
    test.assertGreaterEqual(hooks.forward_smem_bytes, DIM * DIM * 4)


def test_tile_stack_adjoint_reserves_stack_once(test, device):
    """Run the adjoint of a function that owns a tile stack with the stack reserved once."""
    DIM = 16
    BLOCK_DIM = 64

    @wp.func
    def sum_squares(x: float):
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
        return wp.tile_sum(t * t)[0]

    # The stack sits below the tile and its gradient buffer in the adjoint's frame.
    @wp.func
    def sum_squares_with_stack(x: float):
        s = wp.tile_stack(capacity=BLOCK_DIM, dtype=int)
        wp.tile_stack_push(s, 1, True)
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
        return wp.tile_sum(t * t)[0]

    module = "test_tile_stack_adjoint_reserves_stack_once"

    @wp.kernel(module=module)
    def without_stack(x: wp.array[float], out: wp.array[float]):
        out[0] = sum_squares(x[0])

    @wp.kernel(module=module)
    def with_stack(x: wp.array[float], out: wp.array[float]):
        out[0] = sum_squares_with_stack(x[0])

    @wp.kernel(module=module, enable_backward=False)
    def grad_with_stack(x: wp.array[float], out: wp.array[float]):
        out[0] = wp.grad(sum_squares_with_stack)(x[0])

    def launch_backward(kernel):
        x = wp.array([0.5], dtype=float, device=device, requires_grad=True)
        out = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
        tape.backward(grads={out: wp.ones_like(out)})
        return kernel.module.load(device, BLOCK_DIM).get_kernel_hooks(kernel), out.numpy()[0], x.grad.numpy()[0]

    plain, plain_out, plain_grad = launch_backward(without_stack)
    stacked, stacked_out, stacked_grad = launch_backward(with_stack)
    test.assertEqual(stacked_out, plain_out)
    test.assertEqual(stacked_grad, plain_grad)

    # the forward frame holds the stack once, and so does the reverse frame
    stack_bytes = stacked.forward_smem_bytes - plain.forward_smem_bytes
    test.assertGreaterEqual(stack_bytes, BLOCK_DIM * 4)
    test.assertEqual(stacked.backward_smem_bytes, plain.backward_smem_bytes + stack_bytes)

    # a wp.grad() call runs the same adjoint from a forward launch
    x = wp.array([0.5], dtype=float, device=device)
    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(grad_with_stack, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
    assert_np_equal(out.numpy(), np.array([DIM * DIM], dtype=np.float32))
    hooks = grad_with_stack.module.load(device, BLOCK_DIM).get_kernel_hooks(grad_with_stack)
    test.assertEqual(hooks.forward_smem_bytes, stacked.backward_smem_bytes)


def test_tile_grad_call_in_replay_reserves_shared_memory(test, device):
    """Reserve shared memory for a ``wp.grad()`` call in a custom replay that another kernel sized first."""
    DIM = 16
    BLOCK_DIM = 64

    @wp.func
    def sum_squares(x: float):
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
        return wp.tile_sum(t * t)[0]

    # Owns no tile: its adjoint needs the frame of sum_squares().
    @wp.func
    def nested(x: float):
        return sum_squares(x) + 1.0

    @wp.func
    def replayed_square(x: float):
        return x * x

    @wp.func_grad(replayed_square)
    def adj_replayed_square(x: float, adj_ret: float):
        wp.adjoint[x] += 2.0 * x * adj_ret

    @wp.func_replay(replayed_square)
    def replay_replayed_square(x: float):
        return wp.grad(nested)(x)

    # Only the replay calls nested(), so it is built after this caller.
    @wp.func
    def calls_replayed_square(x: float):
        return replayed_square(x) + 1.0

    @wp.kernel(module="unique")
    def reference(x: wp.array[float], out: wp.array[float]):
        out[0] = nested(x[0])

    # The forward-only kernel sizes calls_replayed_square() before the backward kernel
    # of the same module sizes replayed_square().
    shared_module = "test_tile_grad_call_in_replay_reserves_shared_memory"

    @wp.kernel(module=shared_module, enable_backward=False)
    def forward_only(x: wp.array[float], out: wp.array[float]):
        out[0] = calls_replayed_square(x[0])

    @wp.kernel(module=shared_module)
    def replayed(x: wp.array[float], out: wp.array[float]):
        out[0] = replayed_square(x[0])

    def launch_backward(kernel):
        x = wp.array([0.5], dtype=float, device=device, requires_grad=True)
        out = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with warnings.catch_warnings():
            # the kernels warn that gradients do not flow through wp.grad()
            warnings.simplefilter("ignore")
            with wp.Tape() as tape:
                wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            hooks = kernel.module.load(device, BLOCK_DIM).get_kernel_hooks(kernel)
        return hooks.backward_smem_bytes, x.grad.numpy()[0]

    # every lane of the block adds its gradient at x = 0.5
    adjoint_bytes, grad = launch_backward(reference)
    test.assertGreater(adjoint_bytes, 0)
    test.assertEqual(grad, float(DIM * DIM * BLOCK_DIM))

    smem_bytes, grad = launch_backward(replayed)
    test.assertEqual(smem_bytes, adjoint_bytes)
    test.assertEqual(grad, float(BLOCK_DIM))


def test_tile_grad_call_reuses_builtin_workspace(test, device):
    """Run a ``wp.grad()`` call in the shared memory that the built-in of its target already reserves."""
    if wp.config.llvm_cuda and wp._src.context.runtime.core.wp_is_mathdx_enabled():
        test.skipTest("The Clang CUDA backend cannot link MathDx code")

    FFT_SIZE = 256
    BLOCK_DIM = 64

    # the transform of a constant signal has all its energy in the first bin
    @wp.func
    def spectrum_sum(x: float):
        t = wp.tile_ones(shape=(1, FFT_SIZE), dtype=wp.vec2f) * x
        wp.tile_fft(t)
        return wp.tile_sum(t)[0][0]

    module = "test_tile_grad_call_reuses_builtin_workspace"

    @wp.kernel(module=module, enable_backward=False)
    def call(x: wp.array[float], out: wp.array[float]):
        out[0] = spectrum_sum(x[0])

    # The adjoint of spectrum_sum() replays the transform, which releases its workspace before the
    # adjoint of the transform takes the same amount. The transformed tile lives in registers, so
    # every lane of the block holds its own part of the gradient.
    @wp.kernel(module=module, enable_backward=False)
    def call_and_grad(x: wp.array[float], out: wp.array[float]):
        out[0] = spectrum_sum(x[0])
        out[1] += wp.grad(spectrum_sum)(x[0])

    @wp.kernel(module=module)
    def differentiated(x: wp.array[float], out: wp.array[float]):
        out[0] = spectrum_sum(x[0])

    # the gradient that a tape accumulates over the lanes of the block
    x_tape = wp.array([0.5], dtype=float, device=device, requires_grad=True)
    out_tape = wp.zeros(2, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch_tiled(
            differentiated, dim=[1], inputs=[x_tape], outputs=[out_tape], block_dim=BLOCK_DIM, device=device
        )
    tape.backward(grads={out_tape: wp.ones_like(out_tape)})
    tape_grad = x_tape.grad.numpy()[0]
    test.assertGreater(tape_grad, 0.0)

    x = wp.array([0.5], dtype=float, device=device)
    out = wp.zeros(2, dtype=float, device=device)

    def launch(kernel):
        out.zero_()
        wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
        return kernel.module.load(device, BLOCK_DIM).get_kernel_hooks(kernel)

    call_bytes = launch(call).forward_smem_bytes
    np.testing.assert_allclose(out.numpy(), [0.5 * FFT_SIZE, 0.0], rtol=1.0e-5)
    test.assertGreaterEqual(call_bytes, FFT_SIZE * 8)

    hooks = launch(call_and_grad)
    np.testing.assert_allclose(out.numpy(), [0.5 * FFT_SIZE, tape_grad], rtol=1.0e-5)
    # the adjoint adds the gradient of the one-element tile that tile_sum() returns, and no second workspace
    test.assertLess(hooks.forward_smem_bytes, call_bytes + FFT_SIZE * 8)


def test_tile_grad_call_in_custom_grad_reserves_shared_memory(test, device):
    """Reserve shared memory for a ``wp.grad()`` call in a custom gradient that a caller sized first."""
    DIM = 16
    BLOCK_DIM = 64

    @wp.func
    def sum_squares(x: float):
        t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
        return wp.tile_sum(t * t)[0]

    # Owns no tile: its adjoint needs the frame of sum_squares().
    @wp.func
    def nested(x: float):
        return sum_squares(x) + 1.0

    @wp.func
    def custom_square(x: float):
        return x * x

    @wp.func_grad(custom_square)
    def adj_custom_square(x: float, adj_ret: float):
        wp.adjoint[x] += wp.grad(nested)(x) * adj_ret

    # Only the custom gradient calls nested(), so it is built after this caller.
    @wp.func
    def calls_custom_square(x: float):
        return custom_square(x) + 1.0

    @wp.kernel(module="unique")
    def reference(x: wp.array[float], out: wp.array[float]):
        out[0] = nested(x[0])

    @wp.kernel(module="unique")
    def through_caller(x: wp.array[float], out: wp.array[float]):
        out[0] = calls_custom_square(x[0])

    def launch_backward(kernel):
        x = wp.array([0.5], dtype=float, device=device, requires_grad=True)
        out = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with warnings.catch_warnings():
            # the kernels warn that gradients do not flow through wp.grad()
            warnings.simplefilter("ignore")
            with wp.Tape() as tape:
                wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            hooks = kernel.module.load(device, BLOCK_DIM).get_kernel_hooks(kernel)
        return hooks.backward_smem_bytes, x.grad.numpy()[0]

    # every lane of the block adds the gradient of nested() at x = 0.5
    nested_grad = float(DIM * DIM * BLOCK_DIM)

    adjoint_bytes, grad = launch_backward(reference)
    test.assertGreater(adjoint_bytes, 0)
    test.assertEqual(grad, nested_grad)

    smem_bytes, grad = launch_backward(through_caller)
    test.assertEqual(smem_bytes, adjoint_bytes)
    test.assertEqual(grad, nested_grad)


def round_up(a, b):
    return b * ((a + b - 1) // b)


# checks that using non-16B aligned sizes work
def test_tile_shared_non_aligned(test, device):
    """Allocate non-16-byte-aligned shared tiles without corrupting the stack."""
    # Tile size = 4 (float) * 1 * 3 = 12B % 16 != 0
    DIM_M = 1
    DIM_N = 3

    BLOCK_DIM = 256

    @wp.func
    def foo():
        a = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 2.0
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared") * 3.0
        return a + b

    @wp.kernel(module="unique")
    def compute(out: wp.array2d[float]):
        # This test the logic in the stack allocator, which should increment and
        # decrement the stack pointer each time foo() is called
        # Failing to do so correct will make b out of bounds and corrupt the results
        for _ in range(4096):
            foo()
        b = wp.tile_ones(shape=(DIM_M, DIM_N), dtype=float, storage="shared")
        wp.tile_store(out, b)

    out = wp.empty((DIM_M, DIM_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    assert_np_equal(out.numpy(), np.ones((DIM_M, DIM_N), dtype=float))

    # check shared memory for kernel on the device
    module_exec = compute.module.load(device, BLOCK_DIM)
    hooks = module_exec.get_kernel_hooks(compute)

    # ensure that total required dynamic shared is the larger of the two tiles
    expected_required_shared = 3 * round_up(DIM_M * DIM_N * 4, 16)

    test.assertEqual(hooks.forward_smem_bytes, expected_required_shared)
    test.assertEqual(hooks.backward_smem_bytes, expected_required_shared * 2)


def test_tile_shared_vec_accumulation(test, device):
    BLOCK_DIM = 256

    @wp.kernel(module="unique")
    def compute(indices: wp.array[int], vecs: wp.array[wp.vec3], output: wp.array2d[float]):
        i, j = wp.tid()

        idx_tile = wp.tile_load(indices, shape=BLOCK_DIM, offset=i * BLOCK_DIM)
        idx = idx_tile[j]

        s = wp.tile_zeros(shape=(1, 3), dtype=float)

        s[0, 0] += vecs[idx].x
        s[0, 1] += vecs[idx].y
        s[0, 2] += vecs[idx].z

        wp.tile_store(output, s, offset=(i, 0))

    N = BLOCK_DIM * 3

    basis_vecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    vecs = wp.array(basis_vecs, dtype=wp.vec3, requires_grad=True, device=device)

    rng = np.random.default_rng(42)
    indices_np = rng.integers(0, 3, size=N)

    indices = wp.array(indices_np, dtype=int, requires_grad=True, device=device)

    output = wp.zeros(shape=(3, 3), dtype=float, requires_grad=True, device=device)

    tape = wp.Tape()
    with tape:
        wp.launch_tiled(compute, dim=3, inputs=[indices, vecs, output], block_dim=BLOCK_DIM, device=device)

    output.grad = wp.ones_like(output)

    tape.backward()

    n0 = np.count_nonzero(indices_np == 0)
    n1 = np.count_nonzero(indices_np == 1)
    n2 = np.count_nonzero(indices_np == 2)
    true_grads = np.array([[n0, n0, n0], [n1, n1, n1], [n2, n2, n2]])

    indices_np = indices_np.reshape((3, BLOCK_DIM))

    def compute_row(idx):
        n0 = np.count_nonzero(indices_np[idx, :] == 0)
        n1 = np.count_nonzero(indices_np[idx, :] == 1)
        n2 = np.count_nonzero(indices_np[idx, :] == 2)
        return np.array([1, 0, 0]) * n0 + np.array([0, 1, 0]) * n1 + np.array([0, 0, 1]) * n2

    row_0 = compute_row(0)
    row_1 = compute_row(1)
    row_2 = compute_row(2)

    true_vecs = np.stack([row_0, row_1, row_2])

    assert_np_equal(output.numpy(), true_vecs)
    assert_np_equal(vecs.grad.numpy(), true_grads)


def test_tile_shared_manual_reduction_add(test, device):
    """Reduce a shared tile manually with in-place addition."""
    BLOCK_DIM = 256

    @wp.kernel(module="unique")
    def compute(x: wp.array[float], y: wp.array[float]):
        i, j = wp.tid()

        t = wp.tile_load(x, shape=BLOCK_DIM, offset=BLOCK_DIM * i)

        k = BLOCK_DIM // 2
        while k > 0:
            if j < k:
                t[j] += t[j + k]
            k //= 2

        wp.tile_store(y, wp.tile_view(t, offset=(0,), shape=(1,)), i)

    N = BLOCK_DIM * 4
    x_np = np.arange(N, dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.zeros(4, dtype=float, device=device)

    wp.launch_tiled(compute, dim=4, inputs=[x], outputs=[y], block_dim=BLOCK_DIM, device=device)

    assert_np_equal(np.sum(y.numpy()), np.sum(x_np))


def test_tile_shared_manual_reduction_sub(test, device):
    """Reduce a shared tile manually with in-place subtraction."""
    BLOCK_DIM = 256

    @wp.kernel(module="unique")
    def compute(x: wp.array[float], y: wp.array[float]):
        i, j = wp.tid()

        t = wp.tile_load(x, shape=BLOCK_DIM, offset=BLOCK_DIM * i)

        k = BLOCK_DIM // 2
        while k > 0:
            if j < k:
                t[j] -= t[j + k]
            k //= 2

        wp.tile_store(y, wp.tile_view(t, offset=(0,), shape=(1,)), i)

    N = BLOCK_DIM * 4
    x_np = np.arange(N, dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.zeros(4, dtype=float, device=device)

    wp.launch_tiled(compute, dim=4, inputs=[x], outputs=[y], block_dim=BLOCK_DIM, device=device)

    assert_np_equal(np.sum(y.numpy()), 0.0)


def test_tile_scatter_add_distinct_indices(test, device):
    """Write distinct per-thread values with ``tile_scatter_add()``."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, float(i + 1), True)
        out[i] = wp.tile_extract(t, i)

    out = wp.zeros(TILE_SIZE, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    assert_np_equal(out.numpy(), np.arange(1, TILE_SIZE + 1, dtype=np.float32))


def test_tile_scatter_add_conflicting(test, device):
    """Sum conflicting per-thread scatter additions at one index."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, 0, 1.0, True)
        val = wp.tile_extract(t, 0)
        if i == 0:
            out[0] = val

    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    assert_np_equal(out.numpy()[0], float(TILE_SIZE))


def test_tile_scatter_add_partial(test, device):
    """Verify that only even-indexed threads add; odd slots stay zero."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, float(i + 1), (i % 2) == 0)
        out[i] = wp.tile_extract(t, i)

    out = wp.zeros(TILE_SIZE, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    result = out.numpy()
    for i in range(TILE_SIZE):
        if i % 2 == 0:
            assert_np_equal(result[i], float(i + 1))
        else:
            assert_np_equal(result[i], 0.0)


def test_tile_scatter_add_2d(test, device):
    """Test scatter-add with a 2D shared tile."""
    ROWS = 8
    COLS = 8
    BLOCK_DIM = ROWS * COLS

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array2d[float]):
        _tile, idx = wp.tid()
        row = idx // COLS
        col = idx % COLS
        t = wp.tile_zeros(shape=(ROWS, COLS), dtype=float, storage="shared")
        wp.tile_scatter_add(t, row, col, float(idx + 1), True)
        out[row, col] = wp.tile_extract(t, row, col)

    out = wp.zeros((ROWS, COLS), dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    expected = np.arange(1, BLOCK_DIM + 1, dtype=np.float32).reshape(ROWS, COLS)
    assert_np_equal(out.numpy(), expected)


def test_tile_scatter_add_grad_distinct_indices(test, device):
    """Propagate gradients through distinct per-thread ``tile_scatter_add()`` writes."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * 2.0
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, val, True)
        out[i] = wp.tile_extract(t, i)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    assert_np_equal(out.numpy(), np.full(TILE_SIZE, 2.0))
    assert_np_equal(inp.grad.numpy(), np.full(TILE_SIZE, 2.0))


def test_tile_scatter_add_grad_partial(test, device):
    """Verify that has_value gates the adjoint: only participating threads receive gradients."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * 2.0
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, val, (i % 2) == 0)
        out[i] = wp.tile_extract(t, i)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    expected_grad = np.zeros(TILE_SIZE, dtype=np.float32)
    expected_grad[0::2] = 2.0
    assert_np_equal(inp.grad.numpy(), expected_grad)


def test_tile_scatter_add_grad_conflicting(test, device):
    """Verify that gradient fans out correctly when multiple threads scatter-add to the same index."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i]
        t = wp.tile_zeros(shape=1, dtype=float, storage="shared")
        wp.tile_scatter_add(t, 0, val, True)
        result = wp.tile_extract(t, 0)
        if i == 0:
            out[0] = result

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(1, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    # Forward: out[0] = sum of all inp[i] = 64.0
    assert_np_equal(out.numpy()[0], float(TILE_SIZE))
    # Backward: d(out[0])/d(inp[i]) = 1.0 for all i
    assert_np_equal(inp.grad.numpy(), np.ones(TILE_SIZE, dtype=np.float32))


# ---- Non-atomic scatter-add tests (atomic=False) ----


def test_tile_scatter_add_non_atomic_1d(test, device):
    """Test non-atomic scatter-add with unique indices per thread (1D)."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, float(i + 1), True, atomic=False)
        out[i] = wp.tile_extract(t, i)

    out = wp.zeros(TILE_SIZE, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    assert_np_equal(out.numpy(), np.arange(1, TILE_SIZE + 1, dtype=np.float32))


def test_tile_scatter_add_non_atomic_2d(test, device):
    """Test non-atomic scatter-add with unique (row, col) per thread (2D)."""
    ROWS = 4
    COLS = 16
    TILE_SIZE = ROWS * COLS

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array2d[float]):
        _tile, i = wp.tid()
        row = i // COLS
        col = i % COLS
        t = wp.tile_zeros(shape=(ROWS, COLS), dtype=float, storage="shared")
        wp.tile_scatter_add(t, row, col, float(i + 1), True, atomic=False)
        out[row, col] = wp.tile_extract(t, row, col)

    out = wp.zeros((ROWS, COLS), dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    expected = np.arange(1, TILE_SIZE + 1, dtype=np.float32).reshape(ROWS, COLS)
    assert_np_equal(out.numpy(), expected)


def test_tile_scatter_add_non_atomic_grad(test, device):
    """Verify that gradient flows correctly through non-atomic tile_scatter_add."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * 2.0
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_add(t, i, val, True, atomic=False)
        out[i] = wp.tile_extract(t, i)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    assert_np_equal(out.numpy(), np.full(TILE_SIZE, 2.0))
    assert_np_equal(inp.grad.numpy(), np.full(TILE_SIZE, 2.0))


def test_tile_shared_coalesced_mat33(test, device):
    """Verify that shared tile load/store of mat33 exercises the coalesced byte-copy path (sizeof(mat33) = 36 > 16)."""
    TILE_SIZE = 8
    BLOCK_DIM = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        inp: wp.array[wp.mat33],
        out: wp.array[wp.mat33],
    ):
        i = wp.tid()
        t = wp.tile_load(inp, shape=TILE_SIZE, offset=0, storage="shared")
        wp.tile_store(out, t, offset=0)

    inp_np = np.arange(TILE_SIZE * 9, dtype=np.float32).reshape(TILE_SIZE, 3, 3)
    inp = wp.array(inp_np, dtype=wp.mat33, device=device)
    out = wp.zeros(TILE_SIZE, dtype=wp.mat33, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), inp_np)


def test_tile_shared_coalesced_mat44(test, device):
    """Verify that shared tile load/store of mat44 exercises the coalesced byte-copy path (sizeof(mat44) = 64 > 16)."""
    TILE_SIZE = 4
    BLOCK_DIM = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        inp: wp.array[wp.mat44],
        out: wp.array[wp.mat44],
    ):
        i = wp.tid()
        t = wp.tile_load(inp, shape=TILE_SIZE, offset=0, storage="shared")
        wp.tile_store(out, t, offset=0)

    inp_np = np.arange(TILE_SIZE * 16, dtype=np.float32).reshape(TILE_SIZE, 4, 4)
    inp = wp.array(inp_np, dtype=wp.mat44, device=device)
    out = wp.zeros(TILE_SIZE, dtype=wp.mat44, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), inp_np)


def test_tile_register_from_shared_reassign(test, device):
    TILE_SIZE = 8
    BLOCK_DIM = 64

    @wp.kernel(module="unique")
    def compute(
        src: wp.array[float],
        overwritten: wp.array[float],
        reassigned: wp.array[float],
        direct: wp.array[float],
        iters: int,
    ):
        t = wp.tile_load(overwritten, shape=TILE_SIZE, offset=0, storage="register")
        s = wp.tile_load(src, shape=TILE_SIZE, offset=0, storage="shared")

        for _ in range(iters):
            t = s

        wp.tile_store(reassigned, t, offset=0)
        wp.tile_store(direct, s, offset=0)

    src_np = np.arange(TILE_SIZE, dtype=np.float32) + 1.0
    overwritten_np = np.arange(TILE_SIZE, dtype=np.float32) + 101.0

    src = wp.array(src_np, requires_grad=True, device=device)
    overwritten = wp.array(overwritten_np, requires_grad=True, device=device)
    reassigned = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)
    direct = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            compute,
            dim=[1],
            inputs=[src, overwritten, reassigned, direct, 2],
            block_dim=BLOCK_DIM,
            device=device,
        )

    np.testing.assert_allclose(reassigned.numpy(), src_np)
    np.testing.assert_allclose(direct.numpy(), src_np)

    tape.backward(
        grads={
            reassigned: wp.ones_like(reassigned, device=device),
            direct: wp.ones_like(direct, device=device),
        }
    )

    np.testing.assert_allclose(src.grad.numpy(), np.full(TILE_SIZE, 2.0, dtype=np.float32))
    np.testing.assert_allclose(overwritten.grad.numpy(), np.zeros(TILE_SIZE, dtype=np.float32))


def test_tile_scatter_masked_distinct_indices(test, device):
    """Write distinct per-thread values with ``tile_scatter_masked()``."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[int]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=int, storage="shared")
        wp.tile_scatter_masked(t, i, i + 1, True)
        out[i] = wp.tile_extract(t, i)

    out = wp.zeros(TILE_SIZE, dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    np.testing.assert_array_equal(out.numpy(), np.arange(1, TILE_SIZE + 1))


def test_tile_scatter_masked_partial(test, device):
    """Verify that only even-indexed threads write; odd slots stay zero."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[int]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=int, storage="shared")
        wp.tile_scatter_masked(t, i, i + 1, (i % 2) == 0)
        out[i] = wp.tile_extract(t, i)

    out = wp.zeros(TILE_SIZE, dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    result = out.numpy()
    for i in range(TILE_SIZE):
        if i % 2 == 0:
            test.assertEqual(result[i], i + 1)
        else:
            test.assertEqual(result[i], 0)


def test_tile_scatter_masked_cross_thread(test, device):
    """Verify that each thread reads a neighbor's slot, verifying the sync barrier works."""
    TILE_SIZE = 64

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[int]):
        _tile, i = wp.tid()
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=int, storage="shared")
        wp.tile_scatter_masked(t, i, i * 10, True)
        neighbor = (i + 1) % TILE_SIZE
        out[i] = wp.tile_extract(t, neighbor)

    out = wp.zeros(TILE_SIZE, dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=TILE_SIZE, device=device)

    expected = np.array([((i + 1) % TILE_SIZE) * 10 for i in range(TILE_SIZE)], dtype=np.int32)
    np.testing.assert_array_equal(out.numpy(), expected)


def test_tile_scatter_masked_2d(test, device):
    """Verify that tile_scatter_masked works with a 2-D shared tile."""
    ROWS = 8
    COLS = 8
    BLOCK_DIM = ROWS * COLS

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array2d[int]):
        _tile, idx = wp.tid()
        row = idx // COLS
        col = idx % COLS
        t = wp.tile_zeros(shape=(ROWS, COLS), dtype=int, storage="shared")
        wp.tile_scatter_masked(t, row, col, idx + 1, True)
        out[row, col] = wp.tile_extract(t, row, col)

    out = wp.zeros((ROWS, COLS), dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    expected = np.arange(1, BLOCK_DIM + 1, dtype=np.int32).reshape(ROWS, COLS)
    np.testing.assert_array_equal(out.numpy(), expected)


def test_tile_scatter_masked_3d(test, device):
    """Verify that tile_scatter_masked works with a 3-D shared tile."""
    D0 = 4
    D1 = 4
    D2 = 4
    BLOCK_DIM = D0 * D1 * D2

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array3d[int]):
        _tile, idx = wp.tid()
        i = idx // (D1 * D2)
        j = (idx // D2) % D1
        k = idx % D2
        t = wp.tile_zeros(shape=(D0, D1, D2), dtype=int, storage="shared")
        wp.tile_scatter_masked(t, i, j, k, idx + 1, True)
        out[i, j, k] = wp.tile_extract(t, i, j, k)

    out = wp.zeros((D0, D1, D2), dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    expected = np.arange(1, BLOCK_DIM + 1, dtype=np.int32).reshape(D0, D1, D2)
    np.testing.assert_array_equal(out.numpy(), expected)


def test_tile_scatter_masked_4d(test, device):
    """Verify that tile_scatter_masked works with a 4-D shared tile."""
    D0 = 2
    D1 = 2
    D2 = 2
    D3 = 4
    BLOCK_DIM = D0 * D1 * D2 * D3

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array4d[int]):
        _tile, idx = wp.tid()
        i = idx // (D1 * D2 * D3)
        j = (idx // (D2 * D3)) % D1
        k = (idx // D3) % D2
        l = idx % D3
        t = wp.tile_zeros(shape=(D0, D1, D2, D3), dtype=int, storage="shared")
        wp.tile_scatter_masked(t, i, j, k, l, idx + 1, True)
        out[i, j, k, l] = wp.tile_extract(t, i, j, k, l)

    out = wp.zeros((D0, D1, D2, D3), dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[out], block_dim=BLOCK_DIM, device=device)

    expected = np.arange(1, BLOCK_DIM + 1, dtype=np.int32).reshape(D0, D1, D2, D3)
    np.testing.assert_array_equal(out.numpy(), expected)


def test_tile_scatter_masked_grad_distinct_indices(test, device):
    """Propagate gradients through distinct per-thread ``tile_scatter_masked()`` writes."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * 2.0
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_masked(t, i, val, True)
        out[i] = wp.tile_extract(t, i)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    np.testing.assert_allclose(out.numpy(), np.full(TILE_SIZE, 2.0))
    np.testing.assert_allclose(inp.grad.numpy(), np.full(TILE_SIZE, 2.0))


def test_tile_scatter_masked_grad_partial(test, device):
    """Verify that has_value gates the adjoint: only writing threads receive gradients."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * 2.0
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_masked(t, i, val, (i % 2) == 0)
        out[i] = wp.tile_extract(t, i)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    expected_grad = np.zeros(TILE_SIZE, dtype=np.float32)
    expected_grad[0::2] = 2.0
    np.testing.assert_allclose(inp.grad.numpy(), expected_grad)


def test_tile_scatter_masked_grad_cross_thread(test, device):
    """Verify that gradient flows correctly when threads read each other's slots."""
    TILE_SIZE = 64

    @wp.kernel(module="unique")
    def compute(inp: wp.array[float], out: wp.array[float]):
        _tile, i = wp.tid()
        val = inp[i] * float(i + 1)
        t = wp.tile_zeros(shape=TILE_SIZE, dtype=float, storage="shared")
        wp.tile_scatter_masked(t, i, val, True)
        neighbor = (i + 1) % TILE_SIZE
        out[i] = wp.tile_extract(t, neighbor)

    inp = wp.array(np.ones(TILE_SIZE, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(TILE_SIZE, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=TILE_SIZE, device=device)

    out.grad = wp.ones_like(out, device=device)
    tape.backward()

    expected_fwd = np.array([((i + 1) % TILE_SIZE + 1) for i in range(TILE_SIZE)], dtype=np.float32)
    np.testing.assert_allclose(out.numpy(), expected_fwd)

    expected_grad = np.arange(1, TILE_SIZE + 1, dtype=np.float32)
    np.testing.assert_allclose(inp.grad.numpy(), expected_grad)


def test_tile_custom_grad_extra_shared(test, device):
    """Test a custom func_grad whose backward needs more shared memory than its elementwise forward."""
    NUM_TILES = 4
    M = 4
    EXTRA = 8  # backward-only shared scratch is EXTRA x EXTRA, dwarfing the M x M forward tile

    @wp.func
    def scale2x(x: wp.array2d[float], y: wp.array2d[float], i: int):
        # forward: y = 2x elementwise -> tiny shared footprint
        wp.tile_store(y, wp.tile_load(x, shape=(M, M), offset=(i * M, 0)) * float(2.0), offset=(i * M, 0))

    @wp.func_grad(scale2x)
    def adj_scale2x(x: wp.array2d[float], y: wp.array2d[float], i: int):
        # backward is dL/dx = 2*dL/dy, but routed through a large shared scratch tile (the
        # trigger); *0.0 keeps the value at 2 while the scratch still feeds the scatter.
        g = wp.tile_load(wp.adjoint[y], shape=(M, M), offset=(i * M, 0))
        scratch = wp.tile_ones(shape=(EXTRA, EXTRA), dtype=float, storage="shared")
        pad = wp.tile_broadcast(wp.tile_sum(scratch), shape=(M, M))
        wp.tile_atomic_add(wp.adjoint[x], g * float(2.0) + pad * float(0.0), offset=(i * M, 0))

    @wp.kernel(module="unique")
    def run(x: wp.array2d[float], y: wp.array2d[float]):
        scale2x(x, y, wp.tid())

    x = wp.array(np.ones((NUM_TILES * M, M), dtype=np.float32), requires_grad=True, device=device)
    y = wp.zeros_like(x)

    with wp.Tape() as tape:
        wp.launch_tiled(run, dim=(NUM_TILES,), inputs=[x], outputs=[y], block_dim=64, device=device)

    tape.backward(grads={y: wp.ones_like(y)})

    # backward must not have corrupted memory (or crashed with CUDA 700): dL/dx == 2 everywhere
    assert_np_equal(x.grad.numpy(), np.full((NUM_TILES * M, M), 2.0, dtype=np.float32))

    # the reservation must be split: the custom grad frame sizes the backward kernel only
    hooks = next(iter(run.module.execs.values())).get_kernel_hooks(run)
    scratch_bytes = EXTRA * EXTRA * 4
    # the forward tile working set is register-only; the backward-only scratch must not leak in
    test.assertEqual(hooks.forward_smem_bytes, 0)
    # the backward reservation covers the scratch, added once (x1) rather than doubled
    test.assertGreaterEqual(hooks.backward_smem_bytes, scratch_bytes)
    test.assertLess(hooks.backward_smem_bytes, 2 * scratch_bytes)

    # likewise, only the backward entry point carries the allocator's per-thread offsets
    get_static_bytes = warp_context.runtime.core.wp_cuda_get_kernel_static_shared_memory
    test.assertEqual(get_static_bytes(device.context, hooks.forward), 0)
    test.assertGreaterEqual(get_static_bytes(device.context, hooks.backward), 4 * 64)


def test_tile_custom_grad_shared_forward(test, device):
    """Test a custom func_grad on a function whose forward itself owns a shared tile.

    The forward frame's auto-generated adjoint is replaced by the custom grad, so in the
    backward it only ever runs as a replay (no gradient buffers): the reservation must be
    the larger of the replay and custom grad frames, not their doubled sum.
    """
    NUM_TILES = 4
    M = 4
    EXTRA = 8

    @wp.func
    def scale2x(x: wp.array2d[float], y: wp.array2d[float], i: int):
        # forward stages through an owning shared tile
        t = wp.tile_load(x, shape=(M, M), offset=(i * M, 0), storage="shared")
        wp.tile_store(y, t * float(2.0), offset=(i * M, 0))

    @wp.func_grad(scale2x)
    def adj_scale2x(x: wp.array2d[float], y: wp.array2d[float], i: int):
        g = wp.tile_load(wp.adjoint[y], shape=(M, M), offset=(i * M, 0))
        scratch = wp.tile_ones(shape=(EXTRA, EXTRA), dtype=float, storage="shared")
        pad = wp.tile_broadcast(wp.tile_sum(scratch), shape=(M, M))
        wp.tile_atomic_add(wp.adjoint[x], g * float(2.0) + pad * float(0.0), offset=(i * M, 0))

    @wp.kernel(module="unique")
    def run(x: wp.array2d[float], y: wp.array2d[float]):
        scale2x(x, y, wp.tid())

    x = wp.array(np.ones((NUM_TILES * M, M), dtype=np.float32), requires_grad=True, device=device)
    y = wp.zeros_like(x)

    with wp.Tape() as tape:
        wp.launch_tiled(run, dim=(NUM_TILES,), inputs=[x], outputs=[y], block_dim=64, device=device)

    tape.backward(grads={y: wp.ones_like(y)})

    assert_np_equal(x.grad.numpy(), np.full((NUM_TILES * M, M), 2.0, dtype=np.float32))

    hooks = next(iter(run.module.execs.values())).get_kernel_hooks(run)
    forward_tile_bytes = M * M * 4
    scratch_bytes = EXTRA * EXTRA * 4
    test.assertEqual(hooks.forward_smem_bytes, forward_tile_bytes)
    # the custom grad frame dominates the replayed forward frame; neither is doubled
    test.assertGreaterEqual(hooks.backward_smem_bytes, scratch_bytes)
    test.assertLess(hooks.backward_smem_bytes, 2 * hooks.forward_smem_bytes + scratch_bytes)


class TestTileSharedMemoryMessages(unittest.TestCase):
    """Message formatting for over-budget shared memory requests, independent of any device."""

    def test_clause_none_when_request_fits(self):
        """Return no clause when the request fits, so an unrelated driver failure stays generic."""
        # No device test reaches this branch: it needs cuFuncSetAttribute to fail for some reason
        # other than overflow, which cannot be provoked on real hardware. The other two branches
        # are covered through the real path by test_tile_shared_mem_overflow_message and
        # test_tile_shared_mem_unknown_static_message.
        self.assertIsNone(_smem_shortfall_clause(block_dim=64, requested=101120, static=256, device_max=101376))


def _cuda_smem_bytes(module, **options):
    """Return functions that give the shared-memory bytes CUDA code generation reserves for a kernel.

    The first is for the kernel's forward launch, the second for its backward launch. They read the
    metadata of ``module`` at ``block_dim=64``, which needs no device.
    """
    options = module.resolve_options(wp.config) | {"block_dim": 64} | options
    meta = warp_context.ModuleBuilder(module, options, target="cuda").build_meta()

    def forward_bytes(kernel):
        return meta[warp_codegen.cuda_kernel_forward_name(kernel) + "_smem_bytes"]

    def backward_bytes(kernel):
        return meta[warp_codegen.cuda_kernel_backward_name(kernel) + "_smem_bytes"]

    return forward_bytes, backward_bytes


class TestTileSharedMemorySizing(unittest.TestCase):
    """Shared-memory sizing of a module, independent of any device."""

    def test_sizing_follows_emitted_reverse_calls(self):
        """Size a module whose custom gradient differentiates the caller of its argument-free function."""

        @wp.func
        def constant():
            return 2.0

        @wp.func
        def scaled(x: float):
            return x * constant()

        # The adjoint of scaled() replays constant() but emits no reverse call for it, because it
        # takes no arguments. Its custom gradient never runs from there, and following it anyway
        # would lead back to scaled().
        @wp.func_grad(constant)
        def adj_constant(adj_ret: float):
            _dx = wp.grad(scaled)(1.0)

        @wp.kernel(module="unique")
        def evaluate(x: wp.array[float], out: wp.array[float]):
            out[0] = scaled(x[0])
            out[1] = wp.grad(scaled)(x[0])

        module = evaluate.module
        options = module.resolve_options(wp.config) | {"block_dim": 64}
        with warnings.catch_warnings():
            # the kernel warns that gradients do not flow through wp.grad()
            warnings.simplefilter("ignore")
            builder = warp_context.ModuleBuilder(module, options, target="cuda")

        sizes = [size for name, size in builder.build_meta().items() if name.endswith("_smem_bytes")]
        self.assertEqual(sizes, [0, 0])

    def test_sizing_skips_adjoint_below_argument_free_call(self):
        """Size a module whose custom gradient differentiates a caller above an argument-free function."""
        DIM = 16

        @wp.func
        def leaf(x: float):
            return 2.0 * x

        @wp.func
        def argument_free():
            return leaf(1.0)

        @wp.func
        def outer(x: float):
            t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
            return wp.tile_sum(t)[0] * argument_free()

        # The adjoint of outer() replays argument_free() but emits no reverse call for it, because
        # it takes no arguments. The adjoint of argument_free() never runs from there, and neither
        # does this gradient. Following them anyway would lead back to outer().
        @wp.func_grad(leaf)
        def adj_leaf(x: float, adj_ret: float):
            wp.adjoint[x] += wp.grad(outer)(x) * adj_ret

        module_name = "test_sizing_skips_adjoint_below_argument_free_call"

        @wp.kernel(module=module_name, enable_backward=False)
        def call(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0])

        @wp.kernel(module=module_name, enable_backward=False)
        def call_and_grad(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0]) + wp.grad(outer)(x[0])

        @wp.kernel(module=module_name)
        def differentiated(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0])

        forward_bytes, backward_bytes = _cuda_smem_bytes(call.module)

        # the adjoint of outer() holds its tile and the gradient of that tile
        tile_bytes = forward_bytes(call)
        self.assertGreaterEqual(tile_bytes, DIM * DIM * 4)
        self.assertEqual(forward_bytes(call_and_grad), 2 * tile_bytes)
        # a backward kernel reserves an upper bound, which counts reverse frames that do not run
        self.assertGreaterEqual(backward_bytes(differentiated), 2 * tile_bytes)

    def test_sizing_skips_reverse_call_of_loop_condition(self):
        """Size a module whose custom gradient differentiates a function that calls it in a loop condition."""
        DIM = 16

        @wp.func
        def condition(x: float):
            return x - 1.0

        @wp.func
        def outer(x: float):
            t = wp.tile_ones(shape=(DIM, DIM), dtype=float, storage="shared") * x
            while condition(x) > 0.0:
                break
            return wp.tile_sum(t)[0]

        # The adjoint of outer() replays condition() to decide the loop again, but a loop keeps no
        # reverse statements of its condition. This gradient never runs from there, and following
        # it anyway would lead back to outer().
        @wp.func_grad(condition)
        def adj_condition(x: float, adj_ret: float):
            wp.adjoint[x] += wp.grad(outer)(x) * adj_ret

        module_name = "test_sizing_skips_reverse_call_of_loop_condition"

        @wp.kernel(module=module_name, enable_backward=False)
        def call(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0])

        @wp.kernel(module=module_name, enable_backward=False)
        def call_and_grad(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0]) + wp.grad(outer)(x[0])

        @wp.kernel(module=module_name)
        def differentiated(x: wp.array[float], out: wp.array[float]):
            out[0] = outer(x[0])

        forward_bytes, backward_bytes = _cuda_smem_bytes(call.module)

        # the adjoint of outer() holds its tile and the gradient of that tile
        tile_bytes = forward_bytes(call)
        self.assertGreaterEqual(tile_bytes, DIM * DIM * 4)
        self.assertEqual(forward_bytes(call_and_grad), 2 * tile_bytes)
        # a backward kernel reserves an upper bound, which counts reverse frames that do not run
        self.assertGreaterEqual(backward_bytes(differentiated), 2 * tile_bytes)

    def test_sizing_skips_unexecuted_adjoint_in_grad_call(self):
        """Reserve nothing for the adjoint of an argument-free helper below a ``wp.grad()`` target."""
        SIZE = 64

        @wp.func
        def tile_total():
            tile = wp.tile_ones(shape=(SIZE,), dtype=float, storage="shared")
            return wp.tile_sum(tile)[0]

        @wp.func
        def scaled(x: float):
            return x * tile_total()

        module_name = "test_sizing_skips_unexecuted_adjoint_in_grad_call"

        @wp.kernel(module=module_name, enable_backward=False)
        def call(out: wp.array[float]):
            out[0] = scaled(2.0)

        # The adjoint of scaled() replays tile_total(), which releases its tile, and emits no
        # reverse call for it, because it takes no arguments.
        @wp.kernel(module=module_name, enable_backward=False)
        def call_and_grad(out: wp.array[float]):
            out[0] = scaled(2.0)
            out[1] = wp.grad(scaled)(2.0)

        # A backward kernel reserves an upper bound, which counts the reverse frame of tile_total()
        # although it does not run.
        @wp.kernel(module=module_name)
        def differentiated(out: wp.array[float]):
            out[0] = scaled(2.0)

        forward_bytes, backward_bytes = _cuda_smem_bytes(call.module)

        tile_bytes = forward_bytes(call)
        self.assertGreaterEqual(tile_bytes, SIZE * 4)
        self.assertEqual(forward_bytes(call_and_grad), tile_bytes)
        self.assertEqual(backward_bytes(differentiated), 2 * tile_bytes)

    def test_sizing_counts_builtin_workspace_once_in_grad_call(self):
        """Reserve the workspace of a built-in once for a ``wp.grad()`` call of the function that uses it."""
        FFT_SIZE = 256

        @wp.func
        def transformed(x: float):
            t = wp.tile_ones(shape=(1, FFT_SIZE), dtype=wp.vec2f) * x
            wp.tile_fft(t)
            return x * x

        module_name = "test_sizing_counts_builtin_workspace_once_in_grad_call"

        @wp.kernel(module=module_name, enable_backward=False)
        def call(x: wp.array[float], out: wp.array[float]):
            out[0] = transformed(x[0])

        # The adjoint of transformed() replays the transform, which releases its workspace before
        # the adjoint of the transform takes the same amount.
        @wp.kernel(module=module_name, enable_backward=False)
        def call_and_grad(x: wp.array[float], out: wp.array[float]):
            out[0] = transformed(x[0]) + wp.grad(transformed)(x[0])

        # a backward kernel reserves an upper bound of twice the workspace
        @wp.kernel(module=module_name)
        def differentiated(x: wp.array[float], out: wp.array[float]):
            out[0] = transformed(x[0])

        # without an architecture, the transform takes its workspace from shared memory on any machine
        forward_bytes, backward_bytes = _cuda_smem_bytes(call.module, output_arch=None)

        workspace_bytes = forward_bytes(call)
        self.assertGreaterEqual(workspace_bytes, FFT_SIZE * 8)
        self.assertEqual(forward_bytes(call_and_grad), workspace_bytes)
        self.assertEqual(backward_bytes(differentiated), 2 * workspace_bytes)

    def test_sizing_counts_tile_stack_once_in_adjoint(self):
        """Reserve a tile stack once for the adjoint of the function that owns it."""
        capacity = 64

        @wp.func
        def square(x: float):
            s = wp.tile_stack(capacity=capacity, dtype=int)
            wp.tile_stack_push(s, 1, True)
            return x * x

        module_name = "test_sizing_counts_tile_stack_once_in_adjoint"

        @wp.kernel(module=module_name, enable_backward=False)
        def call(x: wp.array[float], out: wp.array[float]):
            out[0] = square(x[0])

        # square() releases its stack before the adjoint of square() allocates its own
        @wp.kernel(module=module_name, enable_backward=False)
        def call_and_grad(x: wp.array[float], out: wp.array[float]):
            out[0] = square(x[0]) + wp.grad(square)(x[0])

        @wp.kernel(module=module_name)
        def differentiated(x: wp.array[float], out: wp.array[float]):
            out[0] = square(x[0])

        forward_bytes, backward_bytes = _cuda_smem_bytes(call.module)

        stack_bytes = forward_bytes(call)
        self.assertGreaterEqual(stack_bytes, capacity * 4)
        self.assertEqual(forward_bytes(call_and_grad), stack_bytes)
        self.assertEqual(forward_bytes(differentiated), stack_bytes)
        self.assertEqual(backward_bytes(differentiated), stack_bytes)


devices = get_cuda_test_devices()


class TestTileSharedMemory(unittest.TestCase):
    pass


add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_cpu_limit",
    test_tile_shared_mem_cpu_limit,
    devices=get_cpu_test_devices(),
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_register_from_shared_reassign_cpu_blocks",
    test_tile_register_from_shared_reassign,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_cross_thread_cpu_blocks",
    test_tile_scatter_masked_cross_thread,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileSharedMemory, "test_tile_shared_mem_size", test_tile_shared_mem_size, devices=devices, check_output=False
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_memory_supports_64_kib_allocation",
    test_tile_shared_memory_supports_64_kib_allocation,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_static_shared_memory_query",
    test_tile_static_shared_memory_query,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_kernel_without_shared_tiles_reserves_no_shared_memory",
    test_kernel_without_shared_tiles_reserves_no_shared_memory,
    devices=devices,
)
add_function_test(TestTileSharedMemory, "test_tile_shared_mem_graph", test_tile_shared_mem_graph, devices=devices)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_graph_cpu_blocks",
    test_tile_shared_mem_graph,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_function_allocations_use_peak_shared_memory",
    test_tile_function_allocations_use_peak_shared_memory,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_function_returned_tile_reserves_shared_memory",
    test_tile_function_returned_tile_reserves_shared_memory,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_grad_call_reserves_shared_memory",
    test_tile_grad_call_reserves_shared_memory,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_stack_adjoint_reserves_stack_once",
    test_tile_stack_adjoint_reserves_stack_once,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_grad_call_in_replay_reserves_shared_memory",
    test_tile_grad_call_in_replay_reserves_shared_memory,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_grad_call_reuses_builtin_workspace",
    test_tile_grad_call_reuses_builtin_workspace,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_grad_call_in_custom_grad_reserves_shared_memory",
    test_tile_grad_call_in_custom_grad_reserves_shared_memory,
    devices=devices,
)
add_function_test(TestTileSharedMemory, "test_tile_shared_non_aligned", test_tile_shared_non_aligned, devices=devices)
add_function_test(
    TestTileSharedMemory, "test_tile_shared_vec_accumulation", test_tile_shared_vec_accumulation, devices=devices
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_manual_reduction_add",
    test_tile_shared_manual_reduction_add,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_manual_reduction_sub",
    test_tile_shared_manual_reduction_sub,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_distinct_indices",
    test_tile_scatter_add_distinct_indices,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory, "test_tile_scatter_add_conflicting", test_tile_scatter_add_conflicting, devices=devices
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_conflicting_cpu_blocks",
    test_tile_scatter_add_conflicting,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(TestTileSharedMemory, "test_tile_scatter_add_partial", test_tile_scatter_add_partial, devices=devices)
add_function_test(TestTileSharedMemory, "test_tile_scatter_add_2d", test_tile_scatter_add_2d, devices=devices)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_grad_distinct_indices",
    test_tile_scatter_add_grad_distinct_indices,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory, "test_tile_scatter_add_grad_partial", test_tile_scatter_add_grad_partial, devices=devices
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_grad_conflicting",
    test_tile_scatter_add_grad_conflicting,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_grad_conflicting_cpu_blocks",
    test_tile_scatter_add_grad_conflicting,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_non_atomic_1d",
    test_tile_scatter_add_non_atomic_1d,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_non_atomic_2d",
    test_tile_scatter_add_non_atomic_2d,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_add_non_atomic_grad",
    test_tile_scatter_add_non_atomic_grad,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_coalesced_mat33",
    test_tile_shared_coalesced_mat33,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_coalesced_mat44",
    test_tile_shared_coalesced_mat44,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_register_from_shared_reassign",
    test_tile_register_from_shared_reassign,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_distinct_indices",
    test_tile_scatter_masked_distinct_indices,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory, "test_tile_scatter_masked_partial", test_tile_scatter_masked_partial, devices=devices
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_cross_thread",
    test_tile_scatter_masked_cross_thread,
    devices=devices,
)
add_function_test(TestTileSharedMemory, "test_tile_scatter_masked_2d", test_tile_scatter_masked_2d, devices=devices)
add_function_test(TestTileSharedMemory, "test_tile_scatter_masked_3d", test_tile_scatter_masked_3d, devices=devices)
add_function_test(TestTileSharedMemory, "test_tile_scatter_masked_4d", test_tile_scatter_masked_4d, devices=devices)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_grad_distinct_indices",
    test_tile_scatter_masked_grad_distinct_indices,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_grad_partial",
    test_tile_scatter_masked_grad_partial,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_scatter_masked_grad_cross_thread",
    test_tile_scatter_masked_grad_cross_thread,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_custom_grad_extra_shared",
    test_tile_custom_grad_extra_shared,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_custom_grad_shared_forward",
    test_tile_custom_grad_shared_forward,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_overflow_message",
    test_tile_shared_mem_overflow_message,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_backward_overflow_message",
    test_tile_shared_mem_backward_overflow_message,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_unknown_static_message",
    test_tile_shared_mem_unknown_static_message,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_launch_error_without_shortfall",
    test_tile_shared_mem_launch_error_without_shortfall,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_occupancy_query_message",
    test_tile_shared_mem_occupancy_query_message,
    devices=devices,
)
add_function_test(
    TestTileSharedMemory,
    "test_tile_shared_mem_deterministic_launch_message",
    test_tile_shared_mem_deterministic_launch_message,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)

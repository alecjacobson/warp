# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for passing tiles of various storage types to @wp.func."""

import unittest
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

BLOCK_DIM = 64
TILE_M = 4
TILE_N = 4


# ---- Helper functions used by tests ----


@wp.func
def scale_tile(t: wp.tile[float, TILE_M, TILE_N]):
    """Multiply every element of a tile by 2."""
    return t * 2.0


@wp.func
def pass_through_tile(t: wp.tile[float, TILE_M, TILE_N]):
    """Return a tile unchanged (tests direct return of parameter)."""
    return t


@wp.func
def add_tiles(
    a: wp.tile[float, TILE_M, TILE_N],
    b: wp.tile[float, TILE_M, TILE_N],
):
    """Add two tiles element-wise."""
    return a + b


@wp.func
def scale_then_pass_through(t: wp.tile[float, TILE_M, TILE_N]):
    """Chain two @wp.func calls: scale then pass through."""
    s = scale_tile(t)
    return pass_through_tile(s)


@wp.func
def inplace_add_func(
    a: wp.tile[float, TILE_M, TILE_N],
    b: wp.tile[float, TILE_M, TILE_N],
):
    """Modify a in place (a += b) and return a."""
    a += b
    return a


@wp.func
def modify_tile_no_return(t: wp.tile[float, TILE_M, TILE_N]):
    """Write into a tile in place without returning it. Used for both register and shared tiles."""
    t += wp.tile_ones(dtype=float, shape=(TILE_M, TILE_N), storage="register") * 5.0


# ---- Forward tests ----


def test_shared_tile_func_arg(test, device):
    """Pass a shared tile into a @wp.func, get a scaled copy back."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_tile(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 6.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_register_tile_func_arg(test, device):
    """Pass a register tile into a @wp.func, get a scaled copy back."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = scale_tile(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 10.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_pass_through_shared_tile(test, device):
    """Return a shared tile directly from a @wp.func (tests cross-storage assignment)."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = pass_through_tile(t)
        wp.tile_store(out, r)

    inp_data = np.arange(TILE_M * TILE_N, dtype=np.float32).reshape(TILE_M, TILE_N)
    inp = wp.array(inp_data, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_array_equal(out.numpy(), inp_data)


def test_mixed_storage_func_args(test, device):
    """Pass one shared tile and one register tile to the same @wp.func."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        out: wp.array2d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = add_tiles(a, b)
        wp.tile_store(out, r)

    inp_a = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 2.0, device=device)
    inp_b = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_nested_func_calls(test, device):
    """Chain two @wp.func calls with tile args (tests template propagation)."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_then_pass_through(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 4.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_shared_tile_inplace_no_return(test, device):
    """Modify a shared tile inside a @wp.func without returning it.

    The caller should see the mutation because shared tiles live in shared memory.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        modify_tile_no_return(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0  # 3.0 + 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_register_tile_inplace_no_return(test, device):
    """Modify a register tile inside a @wp.func without returning it.

    Register tiles are now passed by reference (previously by value), so the
    caller should see the in-place mutation.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        modify_tile_no_return(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0  # 3.0 + 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


# ---- Gradient tests ----


def test_nested_func_calls_grad(test, device):
    """Test gradient propagation through chained tile functions.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_then_pass_through(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 4.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_shared_tile_func_grad(test, device):
    """Test gradient propagation through a function with a shared tile argument.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_tile(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_register_tile_func_grad(test, device):
    """Test gradient propagation through a function with a register tile argument.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = scale_tile(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_mixed_storage_func_grad(test, device):
    """Test gradient propagation through mixed tile storage.

    f(a, b) = sum(a + b), df/da = df/db = 1.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        loss: wp.array1d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = add_tiles(a, b)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp_a = wp.array(np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), device=device, requires_grad=True)
    inp_b = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    expected_grad = np.ones((TILE_M, TILE_N), dtype=np.float32)
    np.testing.assert_allclose(inp_a.grad.numpy(), expected_grad, rtol=1e-5)
    np.testing.assert_allclose(inp_b.grad.numpy(), expected_grad, rtol=1e-5)


def test_inplace_modify_func_grad(test, device):
    """Test gradient propagation through an in-place tile update.

    f(a, b) = sum(a + b) computed via a += b; return a.
    df/da = df/db = 1.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        loss: wp.array1d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = inplace_add_func(a, b)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp_a = wp.array(np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), device=device, requires_grad=True)
    inp_b = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    expected_grad = np.ones((TILE_M, TILE_N), dtype=np.float32)
    np.testing.assert_allclose(inp_a.grad.numpy(), expected_grad, rtol=1e-5)
    np.testing.assert_allclose(inp_b.grad.numpy(), expected_grad, rtol=1e-5)


# ---- @wp.func_native tests ----


def test_native_func_shared_tile(test, device):
    """Pass a shared tile to a @wp.func_native and read from it."""

    snippet = """
    // Extract element [0,0] of the tile and write to out[0]
    auto val = tile_extract(t, 0, 0);
    if (threadIdx.x == 0) {
        out[0] = val;
    }
    """

    @wp.func_native(snippet)
    def read_tile_native(t: wp.tile[float, TILE_M, TILE_N], out: wp.array[float]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        read_tile_native(t, out)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 7.0, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy()[0], 7.0)


def test_native_func_register_tile(test, device):
    """Pass a register tile to a @wp.func_native and read from it."""

    snippet = """
    auto val = tile_extract(t, 0, 0);
    if (threadIdx.x == 0) {
        out[0] = val;
    }
    """

    @wp.func_native(snippet)
    def read_tile_native(t: wp.tile[float, TILE_M, TILE_N], out: wp.array[float]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        read_tile_native(t, out)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy()[0], 3.0)


def test_native_func_inplace_modify_tile(test, device):
    """Modify a shared tile in-place inside a @wp.func_native via reference."""

    snippet = """
    // Add 10.0 to element [0,0] of the tile via shared memory pointer
    auto& data = t.data;
    if (threadIdx.x == 0) {
        data.ptr[0] += wp::float32(10.0);
    }
    __syncthreads();
    """

    @wp.func_native(snippet)
    def modify_tile_native(t: wp.tile[float, TILE_M, TILE_N]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        modify_tile_native(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    result = out.numpy()
    test.assertAlmostEqual(result[0, 0], 15.0)  # 5.0 + 10.0
    test.assertAlmostEqual(result[0, 1], 5.0)  # unchanged


@wp.func
def scale_any_tile(t: Any, scale: float):
    """Multiply every element of a tile of any shape."""
    return t * scale


@wp.func
def untile_lane(t: Any):
    """Return the calling lane's value of a tile with one element per lane."""
    return wp.untile(t)


@wp.func
def tile_orientation_code(t: wp.tile[float, 1, 11]):
    """Return 1 for a row tile."""
    return 1


@wp.func
def tile_orientation_code(t: wp.tile[float, 11, 1]):
    return 2


@wp.func
def tile_orientation_code_with_value(t: wp.tile[float, 1, 11], value: Any):
    """Return 1 for a row tile and a value of any type."""
    return 1


@wp.func
def tile_orientation_code_with_value(t: wp.tile[float, 11, 1], value: Any):
    return 2


@wp.func
def query_kind_code(t: wp.tile[float, 4], query: wp.MeshQuery):
    """Return 1 for a mesh query of any kind."""
    return 1


@wp.func
def query_kind_code(t: wp.tile[float, 8], query: wp.MeshQueryAABB):
    return 2


@wp.func
def double_any_shape(t: wp.tile[float]):
    """Multiply every element of a float tile of any shape by 2."""
    return t * 2.0


@wp.func_replay(double_any_shape)
def replay_double_any_shape(t: wp.tile[float, TILE_M]):
    return t * 2.0


def test_generic_func_two_tile_shapes(test, device):
    """Call one generic function with tiles of two shapes in one kernel."""

    short_size = 4
    long_size = 8

    @wp.kernel(module="unique")
    def compute(short: wp.array[float], long: wp.array[float], out: wp.array[float]):
        a = wp.tile_load(short, shape=short_size)
        b = wp.tile_load(long, shape=long_size)
        wp.tile_store(out, wp.tile_sum(scale_any_tile(a, 2.0)) + wp.tile_sum(scale_any_tile(b, 3.0)))

    short = wp.array(np.arange(short_size, dtype=np.float32), requires_grad=True, device=device)
    long = wp.array(np.arange(long_size, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(1, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[short, long], outputs=[out], block_dim=BLOCK_DIM, device=device)
    tape.backward(loss=out)

    np.testing.assert_allclose(out.numpy(), [2.0 * short.numpy().sum() + 3.0 * long.numpy().sum()])
    np.testing.assert_allclose(short.grad.numpy(), np.full(short_size, 2.0))
    np.testing.assert_allclose(long.grad.numpy(), np.full(long_size, 3.0))


def test_generic_func_tile_shapes_with_equal_digits(test, device):
    """Call one generic function with tile shapes (1, 11) and (11, 1) in one kernel."""

    @wp.func
    def scale_local_tile(t: Any, scale: float):
        return t * scale

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        row = wp.tile_ones(dtype=float, shape=(1, 11))
        column = wp.tile_ones(dtype=float, shape=(11, 1))
        wp.tile_store(out, wp.tile_sum(scale_local_tile(row, 2.0)) + wp.tile_sum(scale_local_tile(column, 3.0)))

    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), [55.0])


def test_generic_func_keyword_tile_shape(test, device):
    """Pass a tile of a second shape to a generic function by keyword."""

    @wp.func
    def scale_local_tile(t: Any, scale: float):
        return t * scale

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        short = wp.tile_ones(dtype=float, shape=4)
        long = wp.tile_ones(dtype=float, shape=8)
        wp.tile_store(out, wp.tile_sum(scale_local_tile(short, 2.0)) + wp.tile_sum(scale_local_tile(scale=3.0, t=long)))

    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), [32.0])


def test_generic_func_list_and_tuple_tile_shape(test, device):
    """Call a generic function with one tile shape written as a list and as a tuple."""

    @wp.func
    def scale_local_tile(t: Any, scale: float):
        return t * scale

    # The factory annotation is what carries a shape written as a list.
    @wp.func
    def sum_both(t: wp.tile(dtype=float, shape=[TILE_M])):
        ones = wp.tile_ones(dtype=float, shape=TILE_M)
        return wp.tile_sum(scale_local_tile(t, 2.0)) + wp.tile_sum(scale_local_tile(ones, 3.0))

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        t = wp.tile_ones(dtype=float, shape=TILE_M)
        wp.tile_store(out, sum_both(t))

    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), [5.0 * TILE_M])


def test_generic_func_tuple_of_tiles_two_shapes(test, device):
    """Call one generic function with tuples that hold tiles of two shapes."""

    @wp.func
    def double_first(pair: Any):
        return pair[0] + pair[0]

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[float]):
        short = wp.tile_ones(dtype=float, shape=4)
        long = wp.tile_ones(dtype=float, shape=8)
        wp.tile_store(out, wp.tile_sum(double_first((short, 1.0))) + wp.tile_sum(double_first((long, 1.0))))

    out = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy(), [24.0])


def test_declared_tile_overloads_by_shape(test, device):
    """Resolve declared overloads that differ only in the order of their tile dimensions."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array[int]):
        out[0] = tile_orientation_code(wp.tile_ones(dtype=float, shape=(1, 11)))
        out[1] = tile_orientation_code(wp.tile_ones(dtype=float, shape=(11, 1)))

    out = wp.zeros(2, dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=BLOCK_DIM, device=device)

    assert_np_equal(out.numpy(), np.array([1, 2]))


def test_generic_tile_overloads_by_shape(test, device):
    """Resolve generic overloads that differ only in the order of their tile dimensions."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute():
        row = wp.tile_ones(dtype=float, shape=(1, 11))
        column = wp.tile_ones(dtype=float, shape=(11, 1))
        # The second call finds the first overload already instantiated for a row tile.
        wp.expect_eq(tile_orientation_code_with_value(row, 1), 1)
        wp.expect_eq(tile_orientation_code_with_value(column, 1), 2)
        wp.expect_eq(tile_orientation_code_with_value(column, 1.0), 2)
        wp.expect_eq(tile_orientation_code_with_value(row, 1.0), 1)

    wp.launch_tiled(compute, dim=[1], block_dim=BLOCK_DIM, device=device)


def test_declared_tile_overloads_query_kind_first(test, device):
    """Choose a declared overload by the kind of its query before the shape of its tile."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(mesh: wp.uint64, out: wp.array[int]):
        query = wp.mesh_query_aabb(mesh, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(1.0, 1.0, 1.0))
        out[0] = query_kind_code(wp.tile_ones(dtype=float, shape=4), query)
        out[1] = query_kind_code(wp.tile_ones(dtype=float, shape=8), query)

    points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    out = wp.zeros(2, dtype=int, device=device)
    wp.launch_tiled(compute, dim=[1], inputs=[mesh.id], outputs=[out], block_dim=BLOCK_DIM, device=device)

    # The overload for AABB queries takes both calls, although the first tile has another shape.
    assert_np_equal(out.numpy(), np.array([2, 2]))


def test_func_replay_concrete_tile_shape(test, device):
    """Differentiate through a function whose replay is registered for one tile shape."""

    @wp.kernel(module="unique")
    def compute(x: wp.array[float], out: wp.array[float]):
        doubled = double_any_shape(wp.tile_load(x, shape=TILE_M))
        wp.tile_store(out, wp.tile_sum(doubled * doubled))

    x = wp.array(np.ones(TILE_M, dtype=np.float32), requires_grad=True, device=device)
    out = wp.zeros(1, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[x], outputs=[out], block_dim=BLOCK_DIM, device=device)
    tape.backward(loss=out)

    np.testing.assert_allclose(out.numpy(), [4.0 * TILE_M])
    np.testing.assert_allclose(x.grad.numpy(), np.full(TILE_M, 8.0))


def test_generic_func_two_block_widths(test, device):
    """Launch a kernel that untiles inside a generic function at two block widths."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(out: wp.array2d[int]):
        block, lane = wp.tid()
        out[block, lane] = untile_lane(wp.tile(lane))

    for width in (8, 16):
        out = wp.zeros((1, width), dtype=int, device=device)
        wp.launch_tiled(compute, dim=[1], outputs=[out], block_dim=width, device=device)
        assert_np_equal(out.numpy()[0], np.arange(width))


devices = get_test_devices()


class TestTileFuncArg(unittest.TestCase):
    pass


add_function_test(TestTileFuncArg, "test_shared_tile_func_arg", test_shared_tile_func_arg, devices=devices)
add_function_test(TestTileFuncArg, "test_register_tile_func_arg", test_register_tile_func_arg, devices=devices)
add_function_test(TestTileFuncArg, "test_pass_through_shared_tile", test_pass_through_shared_tile, devices=devices)
add_function_test(TestTileFuncArg, "test_mixed_storage_func_args", test_mixed_storage_func_args, devices=devices)
add_function_test(TestTileFuncArg, "test_nested_func_calls", test_nested_func_calls, devices=devices)
add_function_test(
    TestTileFuncArg, "test_shared_tile_inplace_no_return", test_shared_tile_inplace_no_return, devices=devices
)
add_function_test(
    TestTileFuncArg, "test_register_tile_inplace_no_return", test_register_tile_inplace_no_return, devices=devices
)
add_function_test(TestTileFuncArg, "test_shared_tile_func_grad", test_shared_tile_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_register_tile_func_grad", test_register_tile_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_mixed_storage_func_grad", test_mixed_storage_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_nested_func_calls_grad", test_nested_func_calls_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_inplace_modify_func_grad", test_inplace_modify_func_grad, devices=devices)
add_function_test(
    TestTileFuncArg, "test_native_func_shared_tile", test_native_func_shared_tile, devices=get_cuda_test_devices()
)
add_function_test(
    TestTileFuncArg, "test_native_func_register_tile", test_native_func_register_tile, devices=get_cuda_test_devices()
)
add_function_test(
    TestTileFuncArg,
    "test_native_func_inplace_modify_tile",
    test_native_func_inplace_modify_tile,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestTileFuncArg, "test_generic_func_two_tile_shapes", test_generic_func_two_tile_shapes, devices=devices
)
add_function_test(
    TestTileFuncArg,
    "test_generic_func_tile_shapes_with_equal_digits",
    test_generic_func_tile_shapes_with_equal_digits,
    devices=devices,
)
add_function_test(
    TestTileFuncArg, "test_generic_func_keyword_tile_shape", test_generic_func_keyword_tile_shape, devices=devices
)
add_function_test(
    TestTileFuncArg,
    "test_generic_func_list_and_tuple_tile_shape",
    test_generic_func_list_and_tuple_tile_shape,
    devices=devices,
)
add_function_test(
    TestTileFuncArg,
    "test_generic_func_tuple_of_tiles_two_shapes",
    test_generic_func_tuple_of_tiles_two_shapes,
    devices=devices,
)
add_function_test(
    TestTileFuncArg, "test_declared_tile_overloads_by_shape", test_declared_tile_overloads_by_shape, devices=devices
)
add_function_test(
    TestTileFuncArg, "test_generic_tile_overloads_by_shape", test_generic_tile_overloads_by_shape, devices=devices
)
add_function_test(
    TestTileFuncArg,
    "test_declared_tile_overloads_query_kind_first",
    test_declared_tile_overloads_query_kind_first,
    devices=devices,
)
add_function_test(
    TestTileFuncArg, "test_func_replay_concrete_tile_shape", test_func_replay_concrete_tile_shape, devices=devices
)
# A CPU launch has one lane per block by default, so its block width does not vary.
add_function_test(
    TestTileFuncArg,
    "test_generic_func_two_block_widths",
    test_generic_func_two_block_widths,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)

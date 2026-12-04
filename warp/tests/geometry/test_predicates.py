# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

import numpy as np

import warp as wp
import warp.geometry as geo
from warp.tests.geometry._predicate_reference import rational_determinant
from warp.tests.unittest_utils import add_function_test, get_test_devices


def _cases(dim, lifted, weighted):
    n = dim + 1 + lifted
    rng = np.random.default_rng(981)
    # Mix well-conditioned calls, tails separated by less than one FP64 ulp
    # after translation, exact ties, subnormals, and the full exponent range.
    sites = rng.normal(size=(67, n, dim)).astype(np.float32)
    weights = np.zeros((len(sites), n), np.float32)
    if weighted:
        weights[:] = rng.normal(size=weights.shape)
    bits = rng.integers(0, 2**32, size=sites[32:].shape, dtype=np.uint32)
    sites[32:] = bits.view(np.float32)
    sites[~np.isfinite(sites)] = np.finfo(np.float32).max
    if weighted:
        weight_bits = rng.integers(0, 2**32, size=weights[32:].shape, dtype=np.uint32)
        weights[32:] = weight_bits.view(np.float32)
        weights[~np.isfinite(weights)] = np.finfo(np.float32).max
    tiny = np.nextafter(np.float32(0), np.float32(1))
    for i in range(0, 32, 4):
        sites[i, -1] = sites[i, 0]
        weights[i, -1] = weights[i, 0]
    for i, step in enumerate((tiny, -tiny, 0), start=1):
        if lifted:
            sites[i, : dim + 1] = np.vstack((np.zeros(dim), np.eye(dim)))
            sites[i, -1] = 1
            weights[i] = 0
            if weighted:
                weights[i, -1] = step
            else:
                # The query is a defining site displaced along an axis.
                sites[i, -1] = 0
                sites[i, -1, 0] = step
        elif dim == 2:
            sites[i] = [[1, 1], [-abs(step), 0], [0, step]]
        else:
            sites[i] = [[1, 1, 1], [2, 2, 3], [3, 3, 4], [step, 0, 0]]
    if lifted:
        shell = np.array(
            [[3, 4], [-4, 3], [-3, -4], [4, -3]]
            if dim == 2
            else [[1, 2, 3], [-2, 3, 1], [3, -1, 2], [-3, -2, -1], [2, -3, -1]]
        )
        sites[16:21] = shell - shell[-1]
        weights[16:21] = 0
        sites[17, -1, 0], sites[18, -1, 0] = tiny, -tiny
        sites[19, [0, 1]] = sites[17, [1, 0]]
        sites[19, -1, 0] = tiny
        weights[20] = 3.0 if weighted else 0.0
        if weighted:
            sites[21] = sites[16]
            sites[21, -1] = sites[21, 0]
            weights[21] = 0
            weights[21, -1] = 1
    return sites, weights


def _check_family(test, device, predicate, dim, lifted, weighted, fast_math, fuse_fp):
    name = predicate
    count = dim + 1 + lifted
    Points = wp.types.matrix((count, dim), wp.float32)
    Weights = wp.types.vector(count, wp.float32)
    sign = getattr(geo, name)
    estimate = getattr(geo, name + "_with_estimate")
    approx = getattr(geo, name + "_approx")
    fast_filter = getattr(geo, name + "_fast_filter")
    slow = getattr(geo, name + "_slow_expansion")
    coop = getattr(geo, name + "_cooperative")

    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math, "fuse_fp": fuse_fp})
    def evaluate(
        sites: wp.array[Points],
        weights: wp.array[Weights],
        results: wp.array2d[int],
        values: wp.array2d[wp.float64],
    ):
        block, lane = wp.tid()
        i = block * wp.block_dim() + lane
        active = i < sites.shape[0]
        p = sites[wp.min(i, sites.shape[0] - 1)]
        w = weights[wp.min(i, sites.shape[0] - 1)]
        if wp.static(weighted):
            collective = coop(*p, *w, active)
        else:
            collective = coop(*p, active)
        if active:
            if wp.static(weighted):
                filtered = fast_filter(*p, *w)
                measured = estimate(*p, *w)
                forced = slow(*p, *w)
                exact = sign(*p, *w)
                rounded = approx(*p, *w)
            else:
                filtered = fast_filter(*p)
                measured = estimate(*p)
                forced = slow(*p)
                exact = sign(*p)
                rounded = approx(*p)
            results[i, 0] = exact
            results[i, 1] = forced
            results[i, 3] = measured.sign
            results[i, 4] = filtered.status
            results[i, 5] = filtered.sign
            values[i, 0] = measured.estimate
            values[i, 1] = wp.float64(rounded)
        results[i, 2] = collective

    sites, weights = _cases(dim, lifted, weighted)

    # Invalid inputs are outside the scalar contract. Test the filter alone.
    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math, "fuse_fp": fuse_fp})
    def invalid(s: wp.array[Points], ws: wp.array[Weights], out: wp.array[int]):
        i = wp.tid()
        p, w = s[i], ws[i]
        if wp.static(weighted):
            out[i] = fast_filter(*p, *w).status
        else:
            out[i] = fast_filter(*p).status

    args = [wp.array(sites, dtype=Points, device=device), wp.array(weights, dtype=Weights, device=device)]
    width = 1 if device.is_cpu else 32
    results = wp.full((math.ceil(len(sites) / width) * width, 6), -99, dtype=int, device=device)
    values = wp.zeros((len(sites), 2), dtype=wp.float64, device=device)
    wp.launch_tiled(
        evaluate,
        dim=math.ceil(len(sites) / width),
        block_dim=width,
        inputs=args,
        outputs=[results, values],
        device=device,
    )
    exact = np.array([float(rational_determinant(p, w, lifted)) for p, w in zip(sites, weights, strict=True)])
    signs = np.sign(exact).astype(np.int32)
    data = results.numpy()
    np.testing.assert_array_equal(data[len(sites) :, 2], np.zeros(len(data) - len(sites), dtype=np.int32))
    data = data[: len(sites)]
    np.testing.assert_array_equal(data[:, :4], np.tile(signs[:, None], (1, 4)))
    test.assertTrue(np.all(data[:, 4] != geo.PredicateStatus.INVALID))
    certified = data[:, 4] == geo.PredicateStatus.CERTIFIED
    test.assertTrue(certified.any())
    test.assertTrue((~certified).any())
    np.testing.assert_array_equal(data[certified, 5], signs[certified])
    measured = values.numpy()
    np.testing.assert_array_equal(np.sign(measured[:, 0]), signs)
    # The estimate promises determinant units but only an approximate
    # magnitude after a certified filter with cancellation.
    np.testing.assert_allclose(measured[~certified, 0], exact[~certified], rtol=1e-14, atol=0)
    np.testing.assert_allclose(measured[9:12, 1], exact[9:12], rtol=1e-4, atol=0)
    for i, v in enumerate((np.nan, np.inf, -np.inf)):
        sites[i, 0, 1] = v
    if weighted:
        weights[3, -1] = np.inf
    n = 4 if weighted else 3
    status = wp.empty(n, dtype=int, device=device)
    wp.launch(
        invalid,
        dim=n,
        inputs=[wp.array(sites[:n], dtype=Points, device=device), wp.array(weights[:n], dtype=Weights, device=device)],
        outputs=[status],
        device=device,
    )
    np.testing.assert_array_equal(status.numpy(), np.full(n, geo.PredicateStatus.INVALID))


class TestGeometryPredicates(unittest.TestCase):
    pass


def _check_slow_cooperative(test, device, predicate, dim, lifted, weighted):
    """Each block repeatedly reuses its workspace and broadcasts each exact sign to every lane."""
    count = dim + 1 + lifted
    Points = wp.types.matrix((count, dim), wp.float32)
    Weights = wp.types.vector(count, wp.float32)
    expand = getattr(geo, predicate + "_slow_expansion_cooperative")

    @wp.kernel(module="unique", enable_backward=False)
    def resolve(sites: wp.array[Points], weights: wp.array[Weights], signs: wp.array2d[int]):
        block, lane = wp.tid()
        for i in range(block, sites.shape[0], 2):
            if wp.static(weighted):
                signs[i, lane] = expand(*sites[i], *weights[i])
            else:
                signs[i, lane] = expand(*sites[i])

    points, powers = _cases(dim, lifted, weighted)
    determinants = [rational_determinant(p, w, lifted) for p, w in zip(points, powers, strict=True)]
    expected = [(d > 0) - (d < 0) for d in determinants]
    width = 64 if device.is_cuda else 8
    inputs = [wp.array(points, dtype=Points, device=device), wp.array(powers, dtype=Weights, device=device)]
    signs = wp.full((len(points), width), 2, dtype=int, device=device)
    wp.launch_tiled(resolve, dim=2, block_dim=width, inputs=inputs, outputs=[signs], device=device)
    np.testing.assert_array_equal(signs.numpy(), np.repeat(np.asarray(expected)[:, None], width, axis=1))


@wp.kernel
def _area_objective(a: wp.array[wp.vec2], loss: wp.array[float]):
    exact = geo.orient2d_with_estimate(a[0], a[1], a[2])
    loss[0] = geo.orient2d_approx(a[0], a[1], a[2]) + wp.float32(exact.estimate)


def test_predicate_gradients(test, device):
    sites = wp.array([[0, 0], [1, 0], [0, 1]], dtype=wp.vec2, device=device, requires_grad=True)
    loss = wp.zeros(1, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_area_objective, dim=1, inputs=[sites], outputs=[loss], device=device)
    tape.backward(loss)
    test.assertEqual(loss.numpy()[0], 2.0)
    np.testing.assert_array_equal(sites.grad.numpy(), [[-1, -1], [1, 0], [0, 1]])


add_function_test(
    TestGeometryPredicates, "test_predicate_gradients", test_predicate_gradients, devices=get_test_devices()
)


for _name, _dim, _lifted, _weighted in (
    ("orient2d", 2, False, False),
    ("orient3d", 3, False, False),
    ("incircle", 2, True, False),
    ("incircle_weighted", 2, True, True),
    ("insphere", 3, True, False),
    ("insphere_weighted", 3, True, True),
):
    add_function_test(
        TestGeometryPredicates,
        f"test_{_name}_slow_expansion_cooperative",
        _check_slow_cooperative,
        devices=get_test_devices(),
        enable_cpu_blocks=True,
        predicate=_name,
        dim=_dim,
        lifted=_lifted,
        weighted=_weighted,
    )
    for _fast, _fuse in ((False, True), (True, False), (True, True), (False, False)):
        add_function_test(
            TestGeometryPredicates,
            f"test_{_name}_fast{int(_fast)}_fuse{int(_fuse)}",
            _check_family,
            devices=get_test_devices(),
            predicate=_name,
            dim=_dim,
            lifted=_lifted,
            weighted=_weighted,
            fast_math=_fast,
            fuse_fp=_fuse,
        )

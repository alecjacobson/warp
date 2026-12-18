# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

import numpy as np

import warp as wp
import warp.geometry as geo
from warp._src.geometry import predicates as _predicates
from warp._src.geometry._predicate_math import PredicateStatus
from warp.tests.geometry._predicate_reference import rational_determinant
from warp.tests.unittest_utils import add_function_test, get_cpu_test_devices, get_test_devices


def _cases(dim, lifted, weighted, dtype=np.float32):
    n = dim + 1 + lifted
    rng = np.random.default_rng(981)
    # Mix well-conditioned calls, tails separated by less than one FP64 ulp
    # after translation, exact ties, subnormals, and the full exponent range.
    sites = rng.normal(size=(67, n, dim)).astype(dtype)
    weights = np.zeros((len(sites), n), dtype)
    if weighted:
        weights[:] = rng.normal(size=weights.shape)
    uint = np.uint32 if dtype == np.float32 else np.uint64
    for array in (sites, weights) if weighted else (sites,):
        bits = rng.integers(0, 1 << np.iinfo(uint).bits, size=array[32:].shape, dtype=uint)
        array[32:] = bits.view(dtype)
        array[~np.isfinite(array)] = np.finfo(dtype).max
    tiny = np.nextafter(dtype(0), dtype(1))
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
            # Coincident sites tie for any weights, and the estimate is +0.0.
            sites[22] = sites[16, 0]
            weights[22] = 1
            weights[22, -1] = 0
    if dtype == np.float64 and not lifted:
        factors = (
            (0.5, tiny),
            (1.5, tiny),
            (2.5, tiny),
            (np.nextafter(0.5, 1.0), tiny),
            (np.nextafter(1.0, 0.0), np.finfo(dtype).tiny),
            (1.0, np.finfo(dtype).max),
            (np.nextafter(1.0, 2.0), np.finfo(dtype).max),
        )
        for i, (x, y) in enumerate(factors, start=22):
            sites[i] = np.vstack((np.eye(dim), np.zeros(dim)))
            sites[i, 0, 0], sites[i, 1, 1] = x, y
    if dtype == np.float64:
        if lifted:
            # The corner lies on a sphere whose squared radius overflows FP64.
            # A tiny power weight or a one-ulp displacement resolves the tie.
            radius = 2.0**900
            sites[29:32] = np.vstack((np.zeros(dim), radius * np.eye(dim), np.full(dim, radius)))
            weights[29:32] = 0
            if weighted:
                weights[29, -1], weights[30, -1] = tiny, -tiny
            else:
                sites[29, -1, 0] = np.nextafter(radius, np.inf)
                sites[30, -1, 0] = np.nextafter(radius, 0.0)
        else:
            sites[29] = np.vstack((np.eye(dim), np.zeros(dim)))
            sites[29, 0, 1] = tiny
            sites[30] = sites[29]
            for k in range(dim):
                sites[30, k, k] = tiny if k == dim - 1 else np.finfo(dtype).max
            sites[31] = sites[30]
            sites[31, [0, 1]] = sites[30, [1, 0]]
    if dtype == np.float64 and dim == 3 and not lifted:
        # Two vertical lines form a coplanar quad. Rounding its determinant
        # can give a false positive in a convex hull's reflex-edge test.
        sites[13] = np.array(
            [[-0.55, 1.7, -0.12], [-0.15, 2, 0.12], [-0.55, 1.7, 0.12], [-0.15, 2, -0.12]], dtype=np.float32
        )
    if not lifted:
        # Place a cancelling determinant within one input ulp of the exponent
        # threshold, just inside and outside both ends of its scale window.
        if dtype == np.float64 and dim == 3:
            exponents = (-86, -85, 84, 85)
        else:
            limit = (40 if dtype == np.float32 else 256) // dim
            exponents = (-limit - 2, -limit - 1, limit - 1, limit)
        margin = (17 if dim == 2 else 16) if dtype == np.float32 else 40
        threshold = dtype(1 + 2.0 ** (dim - margin))
        boundary = []
        for exponent in exponents:
            for y in (np.nextafter(threshold, dtype(1)), threshold, np.nextafter(threshold, dtype(2))):
                simplex = np.vstack((np.eye(dim, dtype=dtype), np.zeros(dim, dtype=dtype)))
                simplex[0, 1], simplex[1, :2] = 1, [1, y]
                simplex = np.ldexp(simplex, exponent)
                boundary.extend((simplex, simplex[[1, 0, *range(2, dim + 1)]]))
        sites = np.concatenate((sites, boundary))
        weights = np.pad(weights, ((0, len(boundary)), (0, 0)))
    elif dtype == np.float32 and dim == 2 and weighted:
        # Four cocircular sites with affine weights still tie. Near 2^20 the
        # rounded lift can produce a nonzero sign above a spatial-only bound.
        circle = np.array([[1, 2], [-2, 1], [-1, -2], [2, -1]], dtype=dtype) / 16
        extra_weights = []
        for e in (20, 21, 22, 80):
            w = np.ldexp(circle[:, 0], e)
            for end in (-np.inf, w[-1], np.inf):
                case = w.copy()
                case[-1] = np.nextafter(case[-1], dtype(end))
                extra_weights.append(case)
        # A common weight cancels; opposite maximum weights overflow FP32 subtraction.
        extra_weights.extend((np.full(4, 2.0**80, dtype=dtype), np.sign(circle[:, 0]) * np.finfo(dtype).max))
        sites = np.concatenate((sites, np.repeat(circle[None], len(extra_weights), axis=0)))
        weights = np.concatenate((weights, extra_weights))
    elif dtype == np.float32 and dim == 2 and not weighted:
        # For this square the determinant magnitude is y*(y-1).
        # With 1 < y < 2, the native certificate's threshold is 2^-11.
        y = dtype(0.5 + math.sqrt(0.25 + 2.0**-11))
        boundary = []
        for exponent in (-12, -11, 9, 10):
            for height in (np.nextafter(y, dtype(1)), y, np.nextafter(y, dtype(2))):
                square = np.ldexp(np.array([[1, 0], [0, 1], [0, 0], [1, height]], dtype=dtype), exponent)
                boundary.extend((square, square[[1, 0, 2, 3]]))
        sites = np.concatenate((sites, boundary))
        weights = np.pad(weights, ((0, len(boundary)), (0, 0)))
    # A squared displacement smaller than half an ulp at one can disappear
    # from a rounded product or lift. Swapping two defining sites reverses
    # the sign, and an affine power weight preserves the lifted sign.
    step = 2.0 ** (-13 if dtype == np.float32 else -27)
    if lifted:
        case = np.vstack((np.eye(dim), -np.eye(dim)[:2])).astype(dtype)
        case[-1, 0] = step
    else:
        case = np.vstack((np.eye(dim), np.zeros(dim))).astype(dtype)
        case[:2, :2] = [[1 + step, 1], [1, 1 - step]]
    swapped = case.copy()
    swapped[[0, 1]] = case[[1, 0]]
    extra = np.stack((case, swapped))
    sites = np.concatenate((sites, extra))
    powers = extra[:, :, 0] if weighted else np.zeros(extra.shape[:2], dtype=dtype)
    return sites, np.concatenate((weights, powers))


def _check_family(test, device, predicate, dim, lifted, weighted, fast_math, fuse_fp, dtype):
    """Check every call form of one predicate family against rational determinants."""
    name = predicate
    count = dim + 1 + lifted
    Points = wp.types.matrix((count, dim), dtype)
    Weights = wp.types.vector(count, dtype)
    sign = getattr(geo, name)
    approx = getattr(geo, name + "_approx")
    # The two-pass forms are not exported from warp.geometry.
    fast_filter = getattr(_predicates, "_" + name + "_fast_filter")
    slow = getattr(_predicates, "_" + name + "_slow_expansion")
    tiled = getattr(geo, "tile_" + name)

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
        # One tile per site and per weight, with the padding lanes masked out.
        mask = wp.tile(active)
        p0 = p[0]
        p1 = p[1]
        p2 = p[2]
        w0 = w[0]
        w1 = w[1]
        w2 = w[2]
        t0 = wp.tile(p0)
        t1 = wp.tile(p1)
        t2 = wp.tile(p2)
        u0 = wp.tile(w0)
        u1 = wp.tile(w1)
        u2 = wp.tile(w2)
        # Each family is called twice: for the signs alone, and with the estimate.
        if wp.static(count == 3):
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, mask, True)
        if wp.static(count >= 4):
            p3 = p[3]
            w3 = w[3]
            t3 = wp.tile(p3)
            u3 = wp.tile(w3)
        if wp.static(count == 4 and not weighted):
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, mask, True)
        if wp.static(count == 4 and weighted):
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, u0, u1, u2, u3, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, u0, u1, u2, u3, mask, True)
        if wp.static(count == 5):
            p4 = p[4]
            w4 = w[4]
            t4 = wp.tile(p4)
            u4 = wp.tile(w4)
        if wp.static(count == 5 and not weighted):
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, t4, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, t4, mask, True)
        if wp.static(count == 5 and weighted):
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, t4, u0, u1, u2, u3, u4, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(
                t0, t1, t2, t3, t4, u0, u1, u2, u3, u4, mask, True
            )
        collective = wp.untile(signs_tile)
        if active:
            if wp.static(weighted):
                filtered = fast_filter(*p, *w)
                estimated_sign, measured, estimate_valid = sign(*p, *w, estimate=True)
                forced = slow(*p, *w)
                exact, unrequested, valid = sign(*p, *w)
                rounded = approx(*p, *w)
            else:
                filtered = fast_filter(*p)
                estimated_sign, measured, estimate_valid = sign(*p, True)
                forced = slow(*p)
                exact, unrequested, valid = sign(*p)
                rounded = approx(*p)
            results[i, 0] = exact
            results[i, 1] = forced
            results[i, 3] = estimated_sign
            results[i, 4] = filtered.status
            results[i, 5] = filtered.sign
            results[i, 6] = wp.where(valid and estimate_valid, 1, 0)
            values[i, 0] = wp.float64(measured)
            values[i, 1] = wp.float64(rounded)
            values[i, 2] = wp.float64(unrequested)
        # The tile results are stored for every lane, including the padding.
        results[i, 2] = collective
        results[i, 7] = wp.untile(estimated_tile)
        results[i, 8] = wp.where(wp.untile(valid_tile), 1, 0)
        results[i, 9] = wp.where(wp.untile(estimate_valid_tile), 1, 0)
        values[i, 3] = wp.float64(wp.untile(estimates_tile))
        values[i, 4] = wp.float64(wp.untile(unrequested_tile))

    sites, weights = _cases(dim, lifted, weighted, np.float32 if dtype == wp.float32 else np.float64)

    # The filter and the base call report nonfinite inputs. The other forms do not.
    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math, "fuse_fp": fuse_fp})
    def invalid(s: wp.array[Points], ws: wp.array[Weights], out: wp.array2d[int], estimates: wp.array[wp.float64]):
        i = wp.tid()
        p, w = s[i], ws[i]
        if wp.static(weighted):
            out[i, 0] = fast_filter(*p, *w).status
            exact, _, valid = sign(*p, *w)
            estimated_sign, measured, estimate_valid = sign(*p, *w, estimate=True)
        else:
            out[i, 0] = fast_filter(*p).status
            exact, _, valid = sign(*p)
            estimated_sign, measured, estimate_valid = sign(*p, True)
        out[i, 1] = wp.where(valid or estimate_valid, 1, 0)
        out[i, 2] = wp.abs(exact) + wp.abs(estimated_sign)
        estimates[i] = wp.float64(measured)

    args = [wp.array(sites, dtype=Points, device=device), wp.array(weights, dtype=Weights, device=device)]
    width = 1 if device.is_cpu else 32
    padded = math.ceil(len(sites) / width) * width
    results = wp.full((padded, 10), -99, dtype=int, device=device)
    values = wp.zeros((padded, 5), dtype=wp.float64, device=device)
    wp.launch_tiled(
        evaluate,
        dim=math.ceil(len(sites) / width),
        block_dim=width,
        inputs=args,
        outputs=[results, values],
        device=device,
    )
    determinants = [rational_determinant(p, w, lifted) for p, w in zip(sites, weights, strict=True)]
    signs = np.array([(d > 0) - (d < 0) for d in determinants])

    def rounded(value):
        try:
            return float(value)
        except OverflowError:
            return np.inf if value > 0 else -np.inf

    exact = np.array([rounded(d) for d in determinants])
    data = results.numpy()
    measured = values.numpy()
    # A padding lane gets a zero sign, a NaN estimate and a true validity from both tile calls.
    np.testing.assert_array_equal(data[len(sites) :, [2, 7]], 0)
    np.testing.assert_array_equal(data[len(sites) :, 8:10], 1)
    test.assertTrue(np.isnan(measured[len(sites) :, 3:5]).all())
    data = data[: len(sites)]
    measured = measured[: len(sites)]
    np.testing.assert_array_equal(data[:, :4], np.tile(signs[:, None], (1, 4)))
    np.testing.assert_array_equal(data[:, 7], signs)
    np.testing.assert_array_equal(data[:, 6], 1)
    np.testing.assert_array_equal(data[:, 8:10], 1)
    test.assertTrue(np.all(data[:, 4] != PredicateStatus.INVALID))
    certified = data[:, 4] == PredicateStatus.CERTIFIED
    if dtype == wp.float64 and not lifted:
        test.assertTrue(certified[29])
        test.assertFalse(certified[30])
    test.assertTrue(certified.any())
    test.assertTrue((~certified).any())
    np.testing.assert_array_equal(data[certified, 5], signs[certified])
    # Without the flag the second return value is NaN, from the scalar and from the tile call.
    test.assertTrue(np.isnan(measured[:, [2, 4]]).all())
    # The estimate promises determinant units but only an approximate
    # magnitude after a certified floating-point stage with cancellation.
    for estimates in (measured[:, 0], measured[:, 3]):
        np.testing.assert_array_equal(np.signbit(estimates), np.signbit(exact))
        if dtype == wp.float64:
            np.testing.assert_array_equal(np.sign(estimates[certified]), signs[certified])
            np.testing.assert_array_equal(estimates[~certified], exact[~certified])
        else:
            # A binary32 estimate is the determinant narrowed from binary64. Below
            # the normal range it may vanish, because a fast-math caller flushes subnormals.
            smallest = float(np.finfo(np.float32).tiny)
            vanished = (estimates == 0) & (signs != 0)
            test.assertTrue(np.all(np.abs(exact[vanished]) < smallest))
            np.testing.assert_array_equal(np.sign(estimates[~vanished]), signs[~vanished])
            with np.errstate(over="ignore"):
                narrowed = exact.astype(np.float32).astype(np.float64)
            np.testing.assert_allclose(estimates[~certified], narrowed[~certified], rtol=1e-6, atol=smallest)
        np.testing.assert_allclose(estimates[9:12], exact[9:12], rtol=1e-12 if dtype == wp.float64 else 1e-4, atol=0)
    np.testing.assert_allclose(measured[9:12, 1], exact[9:12], rtol=1e-12 if dtype == wp.float64 else 1e-4, atol=0)
    if not fast_math and not fuse_fp:
        # The tile call goes through the stages of the scalar call. With no freedom
        # to reorder or contract the arithmetic, each lane gets the scalar estimate.
        np.testing.assert_array_equal(measured[:, 3], measured[:, 0])
    for i, v in enumerate((np.nan, np.inf, -np.inf)):
        sites[i, 0, 1] = v
    if weighted:
        weights[3, -1] = np.inf
    n = 4 if weighted else 3
    status = wp.full((n, 3), -99, dtype=int, device=device)
    invalid_estimates = wp.zeros(n, dtype=wp.float64, device=device)
    wp.launch(
        invalid,
        dim=n,
        inputs=[wp.array(sites[:n], dtype=Points, device=device), wp.array(weights[:n], dtype=Weights, device=device)],
        outputs=[status, invalid_estimates],
        device=device,
    )
    # A nonfinite input gives an invalid result with a zero sign and a NaN estimate.
    np.testing.assert_array_equal(status.numpy(), np.tile([PredicateStatus.INVALID, 0, 0], (n, 1)))
    test.assertTrue(np.isnan(invalid_estimates.numpy()).all())
    # The tile calls report it per lane in the same way.
    results.fill_(-99)
    values.zero_()
    wp.launch_tiled(
        evaluate,
        dim=math.ceil(n / width),
        block_dim=width,
        inputs=[wp.array(sites[:n], dtype=Points, device=device), wp.array(weights[:n], dtype=Weights, device=device)],
        outputs=[results, values],
        device=device,
    )
    np.testing.assert_array_equal(results.numpy()[:n, [2, 7, 8, 9]], 0)
    test.assertTrue(np.isnan(values.numpy()[:n, 3:5]).all())


class TestGeometryPredicates(unittest.TestCase):
    pass


def _check_tile_slow_expansion(test, device, predicate, dim, lifted, weighted, dtype):
    """Check that each block reuses its workspace and broadcasts each exact sign to every lane."""
    count = dim + 1 + lifted
    Points = wp.types.matrix((count, dim), dtype)
    Weights = wp.types.vector(count, dtype)
    expand = getattr(_predicates, "_tile_" + predicate + "_slow_expansion")

    @wp.kernel(module="unique", enable_backward=False)
    def resolve(sites: wp.array[Points], weights: wp.array[Weights], signs: wp.array2d[int]):
        block, lane = wp.tid()
        for i in range(block, sites.shape[0], 2):
            p = sites[i]
            w = weights[i]
            # Every lane passes the same query. Site tiles keep the vector type here.
            p0 = p[0]
            p1 = p[1]
            p2 = p[2]
            t0 = wp.tile(p0, preserve_type=True)
            t1 = wp.tile(p1, preserve_type=True)
            t2 = wp.tile(p2, preserve_type=True)
            w0 = w[0]
            w1 = w[1]
            w2 = w[2]
            if wp.static(count == 3):
                found = expand(t0, t1, t2)
            if wp.static(count >= 4):
                p3 = p[3]
                t3 = wp.tile(p3, preserve_type=True)
                w3 = w[3]
            if wp.static(count == 4 and not weighted):
                found = expand(t0, t1, t2, t3)
            if wp.static(count == 4 and weighted):
                found = expand(t0, t1, t2, t3, wp.tile(w0), wp.tile(w1), wp.tile(w2), wp.tile(w3))
            if wp.static(count == 5):
                p4 = p[4]
                t4 = wp.tile(p4, preserve_type=True)
                w4 = w[4]
            if wp.static(count == 5 and not weighted):
                found = expand(t0, t1, t2, t3, t4)
            if wp.static(count == 5 and weighted):
                found = expand(t0, t1, t2, t3, t4, wp.tile(w0), wp.tile(w1), wp.tile(w2), wp.tile(w3), wp.tile(w4))
            signs[i, lane] = wp.untile(found)

    points, powers = _cases(dim, lifted, weighted, np.float32 if dtype == wp.float32 else np.float64)
    determinants = [rational_determinant(p, w, lifted) for p, w in zip(points, powers, strict=True)]
    expected = [(d > 0) - (d < 0) for d in determinants]
    width = 64 if device.is_cuda else 8
    inputs = [wp.array(points, dtype=Points, device=device), wp.array(powers, dtype=Weights, device=device)]
    signs = wp.full((len(points), width), 2, dtype=int, device=device)
    wp.launch_tiled(resolve, dim=2, block_dim=width, inputs=inputs, outputs=[signs], device=device)
    np.testing.assert_array_equal(signs.numpy(), np.repeat(np.asarray(expected)[:, None], width, axis=1))


def _check_tile_blocks(test, device, predicate, dim, lifted, weighted, dtype):
    """Check that the tile calls serve many retries in each 32-lane block."""
    count = dim + 1 + lifted
    Points = wp.types.matrix((count, dim), dtype)
    Weights = wp.types.vector(count, dtype)
    scalar = getattr(geo, predicate)
    tiled = getattr(geo, "tile_" + predicate)

    # Without contraction the tile estimate is the scalar estimate, bit for bit.
    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": False, "fuse_fp": False})
    def evaluate(
        sites: wp.array[Points], weights: wp.array[Weights], results: wp.array2d[int], values: wp.array2d[dtype]
    ):
        block, lane = wp.tid()
        i = block * wp.block_dim() + lane
        p = sites[i]
        w = weights[i]
        mask = wp.tile(True)
        p0 = p[0]
        p1 = p[1]
        p2 = p[2]
        w0 = w[0]
        w1 = w[1]
        w2 = w[2]
        t0 = wp.tile(p0)
        t1 = wp.tile(p1)
        t2 = wp.tile(p2)
        u0 = wp.tile(w0)
        u1 = wp.tile(w1)
        u2 = wp.tile(w2)
        if wp.static(count == 3):
            sign, estimate, valid = scalar(p0, p1, p2, True)
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, mask, True)
        if wp.static(count >= 4):
            p3 = p[3]
            w3 = w[3]
            t3 = wp.tile(p3)
            u3 = wp.tile(w3)
        if wp.static(count == 4 and not weighted):
            sign, estimate, valid = scalar(p0, p1, p2, p3, True)
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, mask, True)
        if wp.static(count == 4 and weighted):
            sign, estimate, valid = scalar(p0, p1, p2, p3, w0, w1, w2, w3, True)
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, u0, u1, u2, u3, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, u0, u1, u2, u3, mask, True)
        if wp.static(count == 5):
            p4 = p[4]
            w4 = w[4]
            t4 = wp.tile(p4)
            u4 = wp.tile(w4)
        if wp.static(count == 5 and not weighted):
            sign, estimate, valid = scalar(p0, p1, p2, p3, p4, True)
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, t4, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(t0, t1, t2, t3, t4, mask, True)
        if wp.static(count == 5 and weighted):
            sign, estimate, valid = scalar(p0, p1, p2, p3, p4, w0, w1, w2, w3, w4, True)
            signs_tile, unrequested_tile, valid_tile = tiled(t0, t1, t2, t3, t4, u0, u1, u2, u3, u4, mask)
            estimated_tile, estimates_tile, estimate_valid_tile = tiled(
                t0, t1, t2, t3, t4, u0, u1, u2, u3, u4, mask, True
            )
        results[i, 0] = sign
        results[i, 1] = wp.untile(signs_tile)
        results[i, 2] = wp.untile(estimated_tile)
        results[i, 3] = wp.where(valid and wp.untile(valid_tile) and wp.untile(estimate_valid_tile), 1, 0)
        values[i, 0] = estimate
        values[i, 1] = wp.untile(estimates_tile)
        values[i, 2] = wp.untile(unrequested_tile)

    np_dtype = np.float32 if dtype == wp.float32 else np.float64
    sites, weights = _cases(dim, lifted, weighted, np_dtype)
    # Fill four blocks with near ties over a range of scales: the query site is one
    # ulp away from the first site, so nearly every lane of a block needs the expansion.
    rng = np.random.default_rng(32)
    width = 32
    extra = 4 * width - len(sites)
    scales = rng.integers(-3, 4, size=(extra, 1, 1)) * (10 if dtype == wp.float32 else 80)
    near = np.ldexp(rng.normal(size=(extra, count, dim)), scales).astype(np_dtype)
    near[:, -1] = near[:, 0]
    near[:, -1, 0] = np.nextafter(near[:, -1, 0], np_dtype(np.inf))
    sites = np.concatenate((sites, near))
    weights = np.concatenate((weights, np.zeros((extra, count), np_dtype)))
    determinants = [rational_determinant(p, w, lifted) for p, w in zip(sites, weights, strict=True)]
    expected = np.array([(d > 0) - (d < 0) for d in determinants])
    results = wp.full((len(sites), 4), -99, dtype=int, device=device)
    values = wp.zeros((len(sites), 3), dtype=dtype, device=device)
    wp.launch_tiled(
        evaluate,
        dim=len(sites) // width,
        block_dim=width,
        inputs=[wp.array(sites, dtype=Points, device=device), wp.array(weights, dtype=Weights, device=device)],
        outputs=[results, values],
        device=device,
    )
    data = results.numpy()
    np.testing.assert_array_equal(data[:, :3], np.tile(expected[:, None], (1, 3)))
    np.testing.assert_array_equal(data[:, 3], 1)
    measured = values.numpy()
    np.testing.assert_array_equal(measured[:, 1], measured[:, 0])
    test.assertTrue(np.isnan(measured[:, 2]).all())


def test_predicate_gradients(test, device, dtype):
    """Check that ``orient2d_approx`` propagates gradients and the exact estimate adds none."""
    Vec = wp.vec2d if dtype == wp.float64 else wp.vec2

    @wp.kernel(module="unique")
    def area(a: wp.array[Vec], loss: wp.array[dtype]):
        sign, exact, _ = geo.orient2d(a[0], a[1], a[2], estimate=True)
        loss[0] = geo.orient2d_approx(a[0], a[1], a[2]) + exact * dtype(sign)

    sites = wp.array([[0, 0], [1, 0], [0, 1]], dtype=Vec, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=dtype, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(area, dim=1, inputs=[sites], outputs=[loss], device=device)
    tape.backward(loss)
    test.assertEqual(loss.numpy()[0], 2.0)
    np.testing.assert_array_equal(sites.grad.numpy(), [[-1, -1], [1, 0], [0, 1]])


for _dtype in (wp.float32, wp.float64):
    add_function_test(
        TestGeometryPredicates,
        f"test_predicate_gradients_{_dtype.__name__}",
        test_predicate_gradients,
        devices=get_test_devices(),
        dtype=_dtype,
    )


for _name, _dim, _lifted, _weighted in (
    ("orient2d", 2, False, False),
    ("orient3d", 3, False, False),
    ("incircle", 2, True, False),
    ("incircle_weighted", 2, True, True),
    ("insphere", 3, True, False),
    ("insphere_weighted", 3, True, True),
):
    for _dtype in (wp.float32, wp.float64):
        _suffix = "_fp64" if _dtype == wp.float64 else ""
        add_function_test(
            TestGeometryPredicates,
            f"test_tile_{_name}{_suffix}_slow_expansion",
            _check_tile_slow_expansion,
            devices=get_test_devices(),
            enable_cpu_blocks=True,
            dtype=_dtype,
            predicate=_name,
            dim=_dim,
            lifted=_lifted,
            weighted=_weighted,
        )
        # On CUDA the family tests below already run 32-lane blocks.
        add_function_test(
            TestGeometryPredicates,
            f"test_tile_{_name}{_suffix}_blocks",
            _check_tile_blocks,
            devices=get_cpu_test_devices(),
            enable_cpu_blocks=True,
            dtype=_dtype,
            predicate=_name,
            dim=_dim,
            lifted=_lifted,
            weighted=_weighted,
        )
        for _fast, _fuse in ((False, True), (True, False), (True, True), (False, False)):
            add_function_test(
                TestGeometryPredicates,
                f"test_{_name}{_suffix}_fast{int(_fast)}_fuse{int(_fuse)}",
                _check_family,
                devices=get_test_devices(),
                predicate=_name,
                dim=_dim,
                lifted=_lifted,
                weighted=_weighted,
                dtype=_dtype,
                fast_math=_fast,
                fuse_fp=_fuse,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a block-cooperative float32 orient3d with a rational oracle on CUDA.

Run from a built Warp checkout with ``uv run --with numpy -m tools.experiments.predicate_workspace``.
The kernel requires 32 lanes per block and finite inputs.
"""

import itertools
from fractions import Fraction

import numpy as np

import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False, "fast_math": False})
encoded = []
for permutation in itertools.permutations(range(4)):
    parity = sum(a > b for a, b in itertools.combinations(permutation, 2)) % 2
    i, j, k, _ = permutation
    encoded.append(i | (j << 2) | (k << 4) | (parity << 6))
TERMS = wp.constant(wp.types.vector(24, wp.int32)(encoded))
ORIENT_BOUND = wp.constant(wp.float64(2.0**-49))


@wp.func
def product_low(a: wp.float64, b: wp.float64, high: wp.float64):
    splitter = wp.float64(134217729.0)
    ca, cb = splitter * a, splitter * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    return al * bl - (((high - ah * bh) - al * bh) - ah * bl)


@wp.func
def fast_sign(pa: wp.vec3, pb: wp.vec3, pc: wp.vec3, pd: wp.vec3):
    """Return a certified nonzero sign or zero to request the expansion."""
    d = wp.vec3d(pd)
    a, b, c = wp.vec3d(pa) - d, wp.vec3d(pb) - d, wp.vec3d(pc) - d
    x1, x2 = b[0] * c[1], c[0] * b[1]
    y1, y2 = c[0] * a[1], a[0] * c[1]
    z1, z2 = a[0] * b[1], b[0] * a[1]
    value = a[2] * (x1 - x2) + b[2] * (y1 - y2) + c[2] * (z1 - z2)
    perm = (
        (wp.abs(x1) + wp.abs(x2)) * wp.abs(a[2])
        + (wp.abs(y1) + wp.abs(y2)) * wp.abs(b[2])
        + (wp.abs(z1) + wp.abs(z2)) * wp.abs(c[2])
    )
    bound = ORIENT_BOUND * perm
    return int(value > bound) - int(value < -bound)


@wp.func
def cooperative_sign(pa: wp.vec3, pb: wp.vec3, pc: wp.vec3, pd: wp.vec3, active: bool, lane: int, force: int):
    sign = int(0)
    if active:
        sign = fast_sign(pa, pb, pc, pd)
    needs_exact = active and (sign == 0 or force != 0)
    flags = wp.tile(int(needs_exact))
    ranks = wp.tile_scan_inclusive(flags)
    count = wp.tile_extract(ranks, 31)
    rank = wp.tile_extract(ranks, lane) - 1
    queue = wp.tile_zeros(shape=32, dtype=int, storage="shared")
    parts = wp.tile_zeros(shape=48, dtype=wp.float64, storage="shared")
    expansion = wp.tile_zeros(shape=48, dtype=wp.float64, storage="shared")
    wp.tile_scatter_masked(queue, rank, lane, needs_exact)
    xs = wp.tile(wp.vec4(pa[0], pb[0], pc[0], pd[0]), preserve_type=True)
    ys = wp.tile(wp.vec4(pa[1], pb[1], pc[1], pd[1]), preserve_type=True)
    zs = wp.tile(wp.vec4(pa[2], pb[2], pc[2], pd[2]), preserve_type=True)
    for j in range(count):
        owner = wp.tile_extract(queue, j)
        # Each of the first 24 lanes owns a signed monomial of det[x y z 1].
        # Two binary32 factors multiply exactly in binary64. TwoProduct
        # splits the last multiplication into high and low components.
        code = TERMS[wp.min(lane, 23)]
        a = wp.float64(wp.tile_extract(xs, owner, code & 3)) * wp.float64(wp.tile_extract(ys, owner, (code >> 2) & 3))
        b = wp.float64(wp.tile_extract(zs, owner, (code >> 4) & 3))
        hi = a * b
        lo = product_low(a, b, hi)
        multiplier = wp.float64(1 - 2 * (code >> 6))
        wp.tile_scatter_masked(parts, 2 * lane, lo * multiplier, lane < 24)
        wp.tile_scatter_masked(parts, 2 * lane + 1, hi * multiplier, lane < 24)
        length = int(0)
        for k in range(48):
            carry = wp.tile_extract(parts, k)
            if carry != wp.float64(0.0):
                # Grow the expansion in order. Lane i owns output component i (and i+32).
                lower = wp.float64(0.0)
                upper = wp.float64(0.0)
                for h in range(length):
                    v = wp.tile_extract(expansion, h)
                    s = carry + v
                    bv = s - carry
                    err = (carry - (s - bv)) + (v - bv)
                    if lane == h:
                        lower = err
                    if lane + 32 == h:
                        upper = err
                    carry = s
                if lane == length:
                    lower = carry
                if lane + 32 == length:
                    upper = carry
                wp.tile_scatter_masked(expansion, lane, lower, lane <= length)
                wp.tile_scatter_masked(expansion, lane + 32, upper, lane + 32 <= length)
                length += 1
        exact = int(0)
        for h in range(length):
            v = wp.tile_extract(expansion, h)
            if v != wp.float64(0.0):
                exact = int(v > wp.float64(0.0)) - int(v < wp.float64(0.0))
        if lane == owner:
            sign = exact
    return sign, int(needs_exact)


@wp.kernel
def caller(points: wp.array[wp.vec3], n: int, force: int, signs: wp.array[int], queued: wp.array[int]):
    block, lane = wp.tid()
    row = 32 * block + lane
    # All lanes participate, including padding. Only active lanes request work.
    base = 4 * wp.min(row, n - 1)
    sign, flag = cooperative_sign(
        points[base], points[base + 1], points[base + 2], points[base + 3], row < n, lane, force
    )
    if row < n:
        signs[row] = sign
        queued[row] = flag


def oracle(tet):
    a, b, c, d = [[Fraction(float(x)) for x in p] for p in tet]
    a, b, c = [[v - w for v, w in zip(p, d, strict=True)] for p in (a, b, c)]
    det = sum(a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3]) for i in range(3))
    return (det > 0) - (det < 0)


def main():
    wp.init()
    device = wp.get_device("cuda:0")
    rng = np.random.default_rng(613)
    easy = rng.standard_normal(size=(96, 4, 3)).astype(np.float32)
    hard = np.tile(np.array([[1, 1, 1], [2, 2, 3], [3, 3, 4], [0, 0, 0]], np.float32), (96, 1, 1))
    hard[1::3, 3, 0] = np.float32(2.0**-136)
    hard[2::3, 3, 0] = -np.float32(2.0**-136)
    mixed = easy.copy()
    mixed[::7] = hard[::7]
    extreme = rng.integers(0, 2**32, size=(99, 4, 3), dtype=np.uint32).view(np.float32)
    extreme[~np.isfinite(extreme)] = np.finfo(np.float32).max
    for name, data, force in [
        ("easy", easy, 0),
        ("hard", hard, 0),
        ("mixed-tail", mixed[:-3], 0),
        ("bits-tail", extreme, 0),
        ("forced-bits", extreme, 1),
    ]:
        n = len(data)
        pts = wp.array(data.reshape(-1, 3), dtype=wp.vec3, device=device)
        signs = wp.full(n, 99, dtype=int, device=device)
        queued = wp.full(n, -1, dtype=int, device=device)
        wp.launch_tiled(caller, dim=(n + 31) // 32, inputs=[pts, n, force, signs, queued], block_dim=32, device=device)
        expected = np.array([oracle(tet) for tet in data])
        np.testing.assert_array_equal(signs.numpy(), expected)
        print(name, n, "queued", queued.numpy().sum(), "true ties", np.count_nonzero(expected == 0))


if __name__ == "__main__":
    main()

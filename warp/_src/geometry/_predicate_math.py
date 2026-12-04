# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device arithmetic for exact signs of determinants of finite binary32 inputs."""

import enum
import itertools
from typing import Any, NamedTuple

import warp as wp


class PredicateStatus(enum.IntEnum):
    """Outcome of a geometric predicate filter."""

    CERTIFIED = 0
    UNCERTAIN = 1
    INVALID = 2


@wp.struct
class PredicateFilterResult:
    """Result of a geometric predicate filter.

    ``status`` is an integer value from :class:`warp.geometry.PredicateStatus`.
    When certified, ``sign`` is the exact sign, including zero for a tie.
    """

    status: wp.int32
    sign: wp.int32


@wp.struct
class PredicateEstimate:
    """Result of a geometric predicate with a determinant estimate.

    ``sign`` is the exact sign of the stored inputs. ``estimate`` is a signed
    binary64 approximation of the determinant in the original units.
    """

    sign: wp.int32
    estimate: wp.float64


@wp.func
def _widen(x: wp.float32):
    # A fast-math caller may flush a subnormal during float-to-double conversion.
    bits = wp.cast(x, wp.int32)
    if (bits & 0x7F800000) == 0:
        magnitude = wp.float64(bits & 0x7FFFFF) * wp.static(wp.float64(2.0**-149))
        return wp.where(bits < 0, -magnitude, magnitude)
    return wp.float64(x)


@wp.func
def _minor(ax: Any, ay: Any, bx: Any, by: Any):
    return ax * by - ay * bx


@wp.func
def _power_of_two(exponent: int):
    return wp.cast(wp.int64(exponent + 1023) << wp.int64(52), wp.float64)


@wp.func
def _grid_unit(x: wp.float32):
    # The least significant set bit is the largest power of two dividing x.
    bits = wp.cast(x, wp.int32) & 0x7FFFFFFF
    if bits == 0:
        return wp.static(wp.float64(2.0**128))
    exponent = bits >> 23
    significand = bits & 0x7FFFFF
    if exponent != 0:
        significand += 0x800000
    return wp.float64(significand & -significand) * _power_of_two(wp.max(exponent, 1) - 150)


# A monomial has at most five 24-bit significands. Digits stay unsigned
# until they are added to the signed, common-scale expansion.
_Product = wp.types.vector(5, wp.int64)
_MASK = wp.constant(wp.int64(0xFFFFFF))
_SHIFT = wp.constant(wp.int64(24))


class _Operations(NamedTuple):
    approx: wp.Function
    fast_filter: wp.Function
    slow: wp.Function
    sign: wp.Function
    estimate: wp.Function
    cooperative: wp.Function
    slow_cooperative: wp.Function


@wp.func
def _block_lane():
    return wp.untile(wp.tile_scan_inclusive(wp.tile(int(1)))) - 1


def _make_operations(name, dim, lifted, weighted=False):
    rows = dim + int(lifted) + 1
    cols = dim + int(weighted)
    degree = dim + 2 * int(lifted)
    # Coordinates in units of 2^-149 occupy <277 bits. There are at most
    # 5! * 4 signed monomials. The extra digit absorbs the sign extension.
    digits = (277 * degree + 10 + 23) // 24 + 1
    Expansion = wp.types.vector(digits, wp.int64)
    WidePoints = wp.types.matrix((rows, cols), wp.float64)
    Points = wp.types.matrix((rows, cols), wp.float32)
    Flat = wp.types.vector(rows * cols, wp.float32)

    # Column -> row of each factor in det[x, y, (z), (lift), 1].
    # Splitting the lift into squares and a negative weight gives exact
    # monomials of the original coordinates, with no rounded translation.
    codes = []
    for perm in itertools.permutations(range(rows)):
        parity = sum(a > b for a, b in itertools.combinations(perm, 2)) % 2
        codes.append(sum(row << (3 * col) for col, row in enumerate(perm)) | (parity << 16))
    permutations = wp.constant(wp.types.vector(len(codes), wp.int32)(codes))
    lift_terms = cols if lifted else 1
    num_terms = len(codes) * lift_terms

    def make_evaluate(scalar, Matrix, anchored=False):
        Lifts = wp.types.vector(rows - 1, scalar)
        Axes = wp.types.vector(dim, scalar)

        @wp.func(name=f"_{name}_evaluate_{scalar.__name__}_{int(anchored)}")
        def evaluate(points: Matrix):
            delta = Matrix()
            scale = scalar(0.0)
            weight_scale = scalar(0.0)
            for i in range(wp.static(rows - 1)):
                for k in range(wp.static(cols)):
                    v = points[i, k] - points[wp.static(rows - 1), k]
                    delta[i, k] = v
                    if k < wp.static(dim):
                        scale = wp.max(scale, wp.abs(v))
                    else:
                        weight_scale = wp.max(weight_scale, wp.abs(v))

            if wp.static(anchored):
                # Subtract a linear combination of coordinate columns from
                # the lift. Choosing an actual input on each axis makes the
                # translated products small near corners of a common box.
                anchors = Axes()
                for k in range(wp.static(dim)):
                    largest = scalar(-1.0)
                    for i in range(wp.static(rows - 1)):
                        if wp.abs(delta[i, k]) > largest:
                            anchors[k] = points[i, k]
                            largest = wp.abs(delta[i, k])
                max_lift = scalar(0.0)

            ab = _minor(delta[0, 0], delta[0, 1], delta[1, 0], delta[1, 1])
            value = ab
            if wp.static(lifted or dim == 3):
                bc = _minor(delta[1, 0], delta[1, 1], delta[2, 0], delta[2, 1])
                ca = _minor(delta[2, 0], delta[2, 1], delta[0, 0], delta[0, 1])
                if wp.static(lifted):
                    heights = Lifts()
                    for i in range(wp.static(rows - 1)):
                        length = scalar(0.0)
                        absolute = scalar(0.0)
                        for k in range(wp.static(dim)):
                            if wp.static(anchored):
                                product = delta[i, k] * (points[i, k] - anchors[k])
                            else:
                                product = delta[i, k] * delta[i, k]
                            length += product
                            if wp.static(anchored):
                                absolute += wp.abs(product)
                        if wp.static(weighted):
                            length -= delta[i, wp.static(dim)]
                            if wp.static(anchored):
                                absolute += wp.abs(delta[i, wp.static(dim)])
                        if wp.static(anchored):
                            max_lift = wp.max(max_lift, absolute)
                        heights[i] = length
                if wp.static(dim == 2):
                    value = heights[0] * bc + heights[1] * ca + heights[2] * ab
                elif wp.static(not lifted):
                    value = delta[0, 2] * bc + delta[1, 2] * ca + delta[2, 2] * ab
                else:
                    ad = _minor(delta[0, 0], delta[0, 1], delta[3, 0], delta[3, 1])
                    bd = _minor(delta[1, 0], delta[1, 1], delta[3, 0], delta[3, 1])
                    cd = _minor(delta[2, 0], delta[2, 1], delta[3, 0], delta[3, 1])
                    minor_012 = delta[0, 2] * bc + delta[1, 2] * ca + delta[2, 2] * ab
                    minor_013 = delta[0, 2] * bd - delta[1, 2] * ad + delta[3, 2] * ab
                    minor_023 = delta[0, 2] * cd - delta[2, 2] * ad - delta[3, 2] * ca
                    minor_123 = delta[1, 2] * cd - delta[2, 2] * bd + delta[3, 2] * bc
                    value = (
                        heights[3] * minor_012
                        - heights[2] * minor_013
                        + heights[1] * minor_023
                        - heights[0] * minor_123
                    )
            bound_scale = scale * scale
            if wp.static(dim == 3):
                bound_scale *= scale
            if wp.static(anchored):
                bound_scale *= max_lift
            elif wp.static(lifted):
                bound_scale *= scalar(dim) * scale * scale + weight_scale
            return value, bound_scale

        return evaluate

    evaluate_approx = make_evaluate(wp.float32, Points)
    evaluate_wide = make_evaluate(wp.float64, WidePoints)
    evaluate_anchored = make_evaluate(wp.float64, WidePoints, anchored=True) if lifted else evaluate_wide

    @wp.func(name=f"_{name}_approx")
    def approx(points: Points):
        value, _ = evaluate_approx(points)
        return value

    @wp.func(name=f"_{name}_grid")
    def determinant_unit(points: Points):
        unit = wp.static(wp.float64(2.0**128))
        for i in range(wp.static(rows)):
            for k in range(wp.static(dim)):
                unit = wp.min(unit, _grid_unit(points[i, k]))
        quantum = unit * unit
        if wp.static(dim == 3):
            quantum *= unit
        if wp.static(lifted):
            height = unit * unit
            if wp.static(weighted):
                for i in range(wp.static(rows - 1)):
                    # Only differences enter the lifted rows. A common weight
                    # cancels even if it lies on a much finer grid.
                    if wp.cast(points[i, wp.static(dim)], wp.int32) != wp.cast(
                        points[wp.static(rows - 1), wp.static(dim)], wp.int32
                    ):
                        height = wp.min(height, _grid_unit(points[i, wp.static(dim)]))
                        height = wp.min(height, _grid_unit(points[wp.static(rows - 1), wp.static(dim)]))
            quantum *= height
        return quantum

    @wp.func(name=f"_{name}_filter_estimate")
    def filter_estimate(points: Points):
        wide = WidePoints()
        largest_bits = int(0)
        for i in range(wp.static(rows)):
            for k in range(wp.static(cols)):
                largest_bits = wp.max(largest_bits, wp.cast(points[i, k], wp.int32) & 0x7FFFFFFF)
                wide[i, k] = _widen(points[i, k])
        result = PredicateFilterResult()
        if largest_bits >= 0x7F800000:
            result.status = int(PredicateStatus.INVALID)
            return result, wp.float64(wp.nan)
        value, scale = evaluate_wide(wide)
        if wp.static(lifted):
            if wp.abs(value) <= wp.static(wp.float64(2.0**-40)) * scale:
                value, scale = evaluate_anchored(wide)
        # At most 4! determinant monomials, with fewer than 32 roundings
        # along each product path. This bound includes rounding of scale.
        if wp.abs(value) > wp.static(wp.float64(2.0**-40)) * scale:
            result.sign = int(value > wp.float64(0.0)) - int(value < wp.float64(0.0))
        elif scale != wp.float64(0.0):
            # Every possible determinant lies on the input's dyadic grid.
            # If the entire error interval fits between adjacent nonzero
            # grid points, zero is the only possible determinant.
            if wp.abs(value) + wp.static(wp.float64(2.0**-40)) * scale < wp.float64(0.5) * determinant_unit(points):
                value = wp.float64(0.0)
            else:
                result.status = int(PredicateStatus.UNCERTAIN)
        return result, value

    @wp.func(name=f"_{name}_filter")
    def fast_filter(points: Points):
        result, _ = filter_estimate(points)
        return result

    @wp.func(name=f"_{name}_term")
    def term(points: Points, index: int):
        code = permutations[index // wp.static(lift_terms)]
        axis = index % wp.static(lift_terms)
        product = _Product()
        product[0] = wp.int64(1)
        negative = (code >> 16) != 0
        shift = int(0)
        count = int(1)
        for k in range(wp.static(degree)):
            row = (code >> (3 * wp.min(k, wp.static(dim)))) & 7
            col = k
            if k >= wp.static(dim):
                col = axis
            if wp.static(weighted):
                if axis == wp.static(dim) and k == wp.static(degree - 1):
                    # A weight replaces two coordinate factors. Express it
                    # in units of 2^-298, then subtract it from the lift.
                    shift += 149
                    negative = not negative
                    break
            bits = wp.cast(points[row, col], wp.int32)
            exponent = (bits >> 23) & 255
            mantissa = bits & 0x7FFFFF
            if exponent != 0:
                mantissa += 0x800000
                shift += exponent - 1
            negative = negative != (bits < 0)
            carry = wp.int64(0)
            for j in range(count):
                v = product[j] * wp.int64(mantissa) + carry
                product[j] = v & _MASK
                carry = v >> _SHIFT
            if carry != wp.int64(0):
                product[count] = carry
                count += 1
        offset = shift // 24
        for k in range(wp.static(degree)):
            v = product[k] << wp.int64(shift % 24)
            product[k] = wp.where(negative, -v, v)
        return offset, product

    @wp.func(name=f"_{name}_expansion_sign")
    def expansion_sign(acc: Any):
        # Works on private vector digits and on the block's shared tile.
        # All lanes read the same shared digits before the owner branches.
        carry = wp.int64(0)
        nonzero = wp.int64(0)
        for k in range(wp.static(digits)):
            word = acc[k] + carry
            carry = word >> _SHIFT
            nonzero |= word & _MASK
        return wp.where(carry < wp.int64(0), -1, int(nonzero != wp.int64(0)))

    @wp.func(name=f"_{name}_expansion_estimate")
    def expansion_estimate(acc: Expansion):
        words = acc
        for k in range(wp.static(digits - 1)):
            words[k + 1] += words[k] >> _SHIFT
            words[k] = words[k] & _MASK
        negative = words[wp.static(digits - 1)] < wp.int64(0)
        if negative:
            carry = wp.int64(1)
            for k in range(wp.static(digits)):
                v = (_MASK - (words[k] & _MASK)) + carry
                words[k] = v & _MASK
                carry = v >> _SHIFT
        result = PredicateEstimate()
        # Scale before adding. All digit powers and nonzero results fit in
        # normal FP64, even at the extremes of the finite binary32 domain.
        value = wp.float64(0.0)
        for k in range(wp.static(digits)):
            value += wp.float64(words[k]) * _power_of_two(24 * k - wp.static(149 * degree))
        result.sign = wp.where(value == wp.float64(0.0), 0, wp.where(negative, -1, 1))
        result.estimate = wp.where(negative, -value, value)
        return result

    def make_expansion(finalize, suffix):
        @wp.func(name=f"_{name}_expand_{suffix}", inline=False)
        def expand(points: Points):
            acc = Expansion()
            for index in range(wp.static(num_terms)):
                offset, product = term(points, index)
                for j in range(wp.static(degree)):
                    acc[offset + j] += product[j]
            return finalize(acc)

        return expand

    expand_sign = make_expansion(expansion_sign, "sign")
    expand_estimate = make_expansion(expansion_estimate, "estimate")

    @wp.func(name=f"_{name}_sign")
    def sign(points: Points):
        filtered = fast_filter(points)
        if filtered.status == int(PredicateStatus.UNCERTAIN):
            return expand_sign(points)
        return filtered.sign

    @wp.func(name=f"_{name}_estimate")
    def estimate(points: Points):
        filtered, value = filter_estimate(points)
        if filtered.status == int(PredicateStatus.UNCERTAIN):
            return expand_estimate(points)
        return PredicateEstimate(filtered.sign, value)

    @wp.func(name=f"_{name}_expand_cooperative")
    def expand_cooperative(points: Points, lane: int):
        # One block expands one common set of operands.
        acc = wp.tile_zeros(shape=wp.static(digits), dtype=wp.int64, storage="shared")
        for batch in range((wp.static(num_terms) + wp.block_dim() - 1) // wp.block_dim()):
            index = batch * wp.block_dim() + lane
            offset, product = term(points, wp.min(index, wp.static(num_terms - 1)))
            for j in range(wp.static(degree)):
                wp.tile_scatter_add(acc, offset + j, product[j], index < wp.static(num_terms))
        return expansion_sign(acc)

    @wp.func(name=f"_{name}_slow_cooperative")
    def slow_cooperative(points: Points):
        return expand_cooperative(points, _block_lane())

    @wp.func(name=f"_{name}_cooperative")
    def cooperative(points: Points, active: bool):
        lane = _block_lane()
        answer = int(0)
        pending = int(-1)
        if active:
            filtered = fast_filter(points)
            answer = filtered.sign
            if filtered.status == int(PredicateStatus.UNCERTAIN):
                pending = lane
        # Register-resident input may come from arbitrary caller arithmetic.
        # Flatten to a vector so tile_extract can broadcast the selected case.
        flat = wp.cast(points, Flat)
        operands = wp.tile(flat, preserve_type=True)
        while True:
            owner = wp.tile_max(wp.tile(pending))[0]
            if owner < 0:
                break
            chosen = wp.cast(wp.tile_extract(operands, owner), Points)
            completed = expand_cooperative(chosen, lane)
            if lane == owner:
                answer = completed
                pending = -1
        return answer

    return _Operations(approx, fast_filter, expand_sign, sign, estimate, cooperative, slow_cooperative)

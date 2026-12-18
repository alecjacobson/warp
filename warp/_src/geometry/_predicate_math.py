# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device arithmetic for exact signs of determinants of finite binary32 and binary64 inputs."""

import enum
import itertools
import math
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

    ``status`` is an integer value from ``PredicateStatus``.
    When certified, ``sign`` is the exact sign, including zero for a tie.
    """

    status: wp.int32
    sign: wp.int32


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


@wp.func
def _grid_unit(x: wp.float64):
    # Called only within the filter's normal exponent window.
    bits = wp.cast(x, wp.int64) & wp.static(wp.int64(0x7FFFFFFFFFFFFFFF))
    if bits == wp.int64(0):
        return wp.float64(wp.inf)
    significand = (bits & wp.static(wp.int64(0xFFFFFFFFFFFFF))) + wp.static(wp.int64(1 << 52))
    return wp.float64(significand & -significand) * _power_of_two(int(bits >> wp.int64(52)) - 1075)


_MASK = wp.constant(wp.int64(0xFFFFFF))
_SHIFT = wp.constant(wp.int64(24))


class _Operations(NamedTuple):
    approx: wp.Function
    fast_filter: wp.Function
    slow: wp.Function
    sign: wp.Function
    estimate: wp.Function
    cooperative: wp.Function
    cooperative_estimate: wp.Function
    slow_cooperative: wp.Function


@wp.func
def _window_digit(back: int, w0: wp.int64, w1: wp.int64, w2: wp.int64, w3: wp.int64):
    # The digit ``back`` places below the leading one, from the four leading digits of an integer.
    return wp.where(
        back == 0, w0, wp.where(back == 1, w1, wp.where(back == 2, w2, wp.where(back == 3, w3, wp.int64(0))))
    )


@wp.func
def _block_lane():
    return wp.untile(wp.tile_scan_inclusive(wp.tile(int(1)))) - 1


@wp.func
def _orientation_certificate(value: wp.float64, scale: wp.float64):
    # For orientations scale = M^dim. In this window every underflow
    # error, normalized by the corresponding power of M, is below 2^-760.
    bits = wp.cast(scale, wp.int64)
    if bits >= wp.static(wp.int64((1023 - 256) << 52)) and bits <= wp.static(wp.int64((1023 + 256) << 52)):
        # The integer test keeps a NaN determinant from passing the comparison
        # when the caller compiles with fast-math.
        if wp.abs(value) > wp.static(wp.float64(2.0**-40)) * scale and _magnitude_high_word(value) < 0x7FF00000:
            return wp.where(value > wp.float64(0.0), 1, -1)
    return 0


@wp.func
def _magnitude_high_word(value: wp.float64):
    return wp.int32(wp.cast(value, wp.uint64) >> wp.uint64(32)) & 0x7FFFFFFF


def _make_exponent_stage(name, dim, dtype, operations, *, lifted=False, weighted=False):
    """First-stage test in the input precision, including additive power weights.

    Returns three functions that share the test. The first returns the exact
    sign and whether the operands are finite. The second also returns a
    determinant estimate in the input precision, between those two values.
    The third runs the test alone, for callers that continue with their own
    later stages: it returns the certified sign with the determinant, or zero.
    """
    order = dim + int(lifted)
    degree = dim + 2 * int(lifted)
    lift_bits = (dim + int(weighted) - 1).bit_length() if lifted else 0
    Points = wp.types.matrix((order + 1, dim + int(weighted)), dtype)
    narrow = dtype == wp.float32
    shift, bias = (23, 127) if narrow else (20, 1023)
    limit = (40 if narrow else 256) // degree
    # Each of order! terms has at most 32 roundings on a product path.
    margin = 24 - (32 * math.factorial(order)).bit_length() if narrow else 40

    @wp.func(name=f"_{name}_magnitude_{dtype.__name__}")
    def magnitude(v: dtype):
        if wp.static(narrow):
            return wp.cast(v, wp.int32) & 0x7FFFFFFF
        else:
            return _magnitude_high_word(v)

    def make(mode):
        @wp.func(name=f"_{name}_exponent_{mode}_{dtype.__name__}")
        def stage(points: Points):
            largest = int(0)
            largest_weight = int(0)
            for i in range(wp.static(order)):
                for j in range(wp.static(dim)):
                    largest = wp.max(largest, magnitude(points[i, j] - points[wp.static(order), j]))
                if wp.static(weighted):
                    largest_weight = wp.max(
                        largest_weight, magnitude(points[i, wp.static(dim)] - points[wp.static(order), wp.static(dim)])
                    )
            # M < 2^a. Bounding |degree*a| leaves headroom for intermediate
            # products and for absolute errors from underflow.
            a = (largest >> wp.static(shift)) - wp.static(bias - 1)
            in_range = a >= wp.static(-limit) and a <= wp.static(limit)
            threshold = wp.static(degree) * a + wp.static(lift_bits - margin)
            if wp.static(weighted):
                # A lifted row contains squared differences and a weight difference.
                # Enlarge its scale if weights dominate; a common weight cancels.
                j_weight = (largest_weight >> wp.static(shift)) - wp.static(bias - 1)
                threshold += wp.max(0, j_weight - 2 * a)
                in_range = in_range and j_weight <= wp.static(2 * limit)
            if in_range:
                value = operations.approx(points)
                exponent = (magnitude(value) >> wp.static(shift)) - wp.static(bias)
                if exponent >= threshold:
                    # A nonfinite operand makes a difference nonfinite, which puts
                    # the scale out of range, so a certified call has finite operands.
                    if wp.static(mode == "estimate"):
                        return wp.where(value > dtype(0.0), 1, -1), value, True
                    elif wp.static(mode == "sign"):
                        return wp.where(value > dtype(0.0), 1, -1), True
                    else:
                        return wp.where(value > dtype(0.0), 1, -1), value
            if wp.static(mode == "estimate"):
                return operations.estimate(points)
            elif wp.static(mode == "sign"):
                return operations.sign(points)
            else:
                return 0, dtype(0.0)

        return stage

    return make("sign"), make("estimate"), make("certify")


def _make_tile_stage(name, dim, dtype, operations, certify=None, *, lifted=False, weighted=False):
    """Per-lane calls of a tiled block, with the stages of the scalar call.

    A lane that ``certify`` settles takes no part in the block's filter and
    expansion. Returns two functions of the packed operands and the lane's
    ``active`` flag. Both return ``(sign, estimate, valid)``. The first leaves
    the estimate NaN, the second fills it as the scalar call does.
    """
    Points = wp.types.matrix((dim + int(lifted) + 1, dim + int(weighted)), dtype)

    @wp.func(name=f"_{name}_tile_sign_{dtype.__name__}")
    def tile_sign(points: Points, active: bool):
        certified = int(0)
        if wp.static(certify is not None):
            if active:
                certified, _first = certify(points)
        answer, valid = operations.cooperative(points, active and certified == 0)
        return wp.where(certified != 0, certified, answer), dtype(wp.nan), valid

    @wp.func(name=f"_{name}_tile_estimate_{dtype.__name__}")
    def tile_estimate(points: Points, active: bool):
        certified = int(0)
        first = dtype(0.0)
        if wp.static(certify is not None):
            if active:
                certified, first = certify(points)
        answer, value, valid = operations.cooperative_estimate(points, active and certified == 0)
        if certified != 0:
            return certified, first, True
        return answer, value, valid

    return tile_sign, tile_estimate


@wp.func
def _orient3d_exponent_certificate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, det: wp.float64):
    x, y, z = a - d, b - d, c - d
    largest = int(0)
    for k in range(3):
        largest = wp.max(
            largest, wp.max(_magnitude_high_word(x[k]), wp.max(_magnitude_high_word(y[k]), _magnitude_high_word(z[k])))
        )
    # For M = max |delta|, 2^e <= M < 2^(e+1). Inside this window M^3
    # is normal and in [2^-256, 2^256]. The determinant exponent test
    # implies |det| >= 2^(3e+3-40) > 2^-40 M^3, even at a binade edge.
    e = (largest >> 20) - 1023
    if -85 <= e and e <= 84 and (_magnitude_high_word(det) >> 20) - 1023 >= 3 * e - 37:
        return wp.where(det > wp.float64(0.0), 1, -1)
    return 0


def _make_operations(name, dim, lifted, weighted=False, dtype=wp.float32):
    rows = dim + int(lifted) + 1
    cols = dim + int(weighted)
    degree = dim + 2 * int(lifted)
    double = dtype == wp.float64
    unit_exponent = 1074 if double else 149
    coordinate_bits = 2098 if double else 277
    product_digits = (53 * degree + 23) // 24 if double else degree
    # Normalization needs up to nine extra bits for the sum of 480 monomials.
    digits = (coordinate_bits * degree + 10 + 23) // 24 + 1
    Product = wp.types.vector(product_digits, wp.int64)
    Expansion = wp.types.vector(digits, wp.int64)
    WidePoints = wp.types.matrix((rows, cols), wp.float64)
    Points = wp.types.matrix((rows, cols), dtype)
    Flat = wp.types.vector(rows * cols, dtype)
    Bits = wp.int64 if double else wp.int32
    # Inside this window the smallest dyadic grid through degree k and
    # its error threshold stay normal, and intermediate products cannot overflow.
    min_exp = 52 - (1022 - 48) // degree
    max_exp = (1022 - 16) // degree - 1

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

    evaluate_wide = make_evaluate(wp.float64, WidePoints)
    evaluate_approx = evaluate_wide if double else make_evaluate(wp.float32, Points)
    evaluate_anchored = make_evaluate(wp.float64, WidePoints, anchored=True) if lifted else evaluate_wide

    @wp.func(name=f"_{name}_approx")
    def approx(points: Points):
        value, _ = evaluate_approx(points)
        return value

    @wp.func(name=f"_{name}_grid")
    def determinant_unit(points: Points):
        unit = wp.static(wp.float64(2.0 ** (max_exp + 1) if double else 2.0**128))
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
                    if wp.cast(points[i, wp.static(dim)], Bits) != wp.cast(
                        points[wp.static(rows - 1), wp.static(dim)], Bits
                    ):
                        height = wp.min(height, _grid_unit(points[i, wp.static(dim)]))
                        height = wp.min(height, _grid_unit(points[wp.static(rows - 1), wp.static(dim)]))
            quantum *= height
        return quantum

    @wp.func(name=f"_{name}_filter_estimate")
    def filter_estimate(points: Points):
        wide = WidePoints()
        largest_bits = Bits(0)
        small = bool(False)
        for i in range(wp.static(rows)):
            for k in range(wp.static(cols)):
                if wp.static(double):
                    mag = wp.cast(points[i, k], wp.int64) & wp.static(wp.int64(0x7FFFFFFFFFFFFFFF))
                    small = small or (mag != wp.int64(0) and mag < wp.static(wp.int64((min_exp + 1023) << 52)))
                    largest_bits = wp.max(largest_bits, mag)
                    wide[i, k] = points[i, k]
                else:
                    largest_bits = wp.max(largest_bits, wp.cast(points[i, k], wp.int32) & 0x7FFFFFFF)
                    wide[i, k] = _widen(points[i, k])
        result = PredicateFilterResult()
        if largest_bits >= wp.static(Bits(0x7FF0000000000000 if double else 0x7F800000)):
            result.status = int(PredicateStatus.INVALID)
            return result, wp.float64(wp.nan)
        if wp.static(double):
            if small or largest_bits >= wp.static(wp.int64((max_exp + 1024) << 52)):
                if wp.static(not lifted):
                    value, scale = evaluate_wide(wide)
                    result.sign = _orientation_certificate(value, scale)
                    if result.sign != 0:
                        return result, value
                result.status = int(PredicateStatus.UNCERTAIN)
                return result, wp.float64(0.0)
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
        else:
            # A zero scale certifies a tie, but the rounded product can be -0.0.
            value = wp.float64(0.0)
        return result, value

    @wp.func(name=f"_{name}_filter")
    def fast_filter(points: Points):
        result, _ = filter_estimate(points)
        return result

    @wp.func(name=f"_{name}_term")
    def term(points: Points, index: int):
        code = permutations[index // wp.static(lift_terms)]
        axis = index % wp.static(lift_terms)
        product = Product()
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
                    # in squared coordinate units, then subtract it from the lift.
                    shift += wp.static(unit_exponent)
                    negative = not negative
                    break
            bits = wp.cast(points[row, col], Bits)
            if wp.static(double):
                exponent = int((bits >> wp.int64(52)) & wp.int64(2047))
                mantissa = bits & wp.static(wp.int64(0xFFFFFFFFFFFFF))
                if exponent != 0:
                    mantissa += wp.static(wp.int64(1 << 52))
            else:
                exponent = (bits >> 23) & 255
                mantissa = bits & 0x7FFFFF
                if exponent != 0:
                    mantissa += 0x800000
            shift += wp.max(exponent - 1, 0)
            negative = negative != (bits < Bits(0))
            carry = wp.int64(0)
            if wp.static(double):
                # Convolve the three radix-2^24 limbs of a 53-bit significand.
                # Three products plus carry fit comfortably in a signed int64.
                next_product = Product()
                next_count = (53 * (k + 1) + 23) // 24
                for j in range(next_count):
                    v = carry
                    if j < count:
                        v += product[j] * (mantissa & _MASK)
                    if j >= 1 and j - 1 < count:
                        v += product[j - 1] * ((mantissa >> _SHIFT) & _MASK)
                    if j >= 2 and j - 2 < count:
                        v += product[j - 2] * (mantissa >> wp.int64(48))
                    next_product[j] = v & _MASK
                    carry = v >> _SHIFT
                product = next_product
                count = next_count
            else:
                for j in range(count):
                    v = product[j] * wp.int64(mantissa) + carry
                    product[j] = v & _MASK
                    carry = v >> _SHIFT
                if carry != wp.int64(0):
                    product[count] = carry
                    count += 1
        offset = shift // 24
        for k in range(wp.static(product_digits)):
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
        if wp.static(double):
            # Convert the exact integer magnitude to binary64, including ties
            # at the subnormal and overflow boundaries. The sign is returned separately.
            top = int(-1)
            for k in range(wp.static(digits)):
                if words[k] != wp.int64(0):
                    top = k
            if top < 0:
                return 0, wp.float64(0.0)
            word_exponent = int(wp.cast(wp.float64(words[top]), wp.int64) >> wp.int64(52)) - 1023
            high = 24 * top + word_exponent
            exponent = high - wp.static(unit_exponent * degree)
            cut = wp.max(high - 52, wp.static(unit_exponent * degree - 1074))
            mantissa = wp.int64(0)
            for j in range(53):
                pos = cut + j
                if pos // 24 < wp.static(digits):
                    bit = (words[pos // 24] >> wp.int64(pos % 24)) & wp.int64(1)
                    mantissa |= bit << wp.int64(j)
            guard_digit = (cut - 1) // 24
            guard_mask = wp.int64(1) << wp.int64((cut - 1) % 24)
            if (words[guard_digit] & guard_mask) != wp.int64(0):
                sticky = words[guard_digit] & (guard_mask - wp.int64(1))
                for k in range(guard_digit):
                    sticky |= words[k]
                if sticky != wp.int64(0) or (mantissa & wp.int64(1)) != wp.int64(0):
                    mantissa += wp.int64(1)
            encoded = mantissa
            if exponent > 1023:
                encoded = wp.static(wp.int64(0x7FF0000000000000))
            elif exponent >= -1022:
                encoded += wp.int64(exponent + 1022) << wp.int64(52)
            bits = wp.uint64(encoded)
            if negative:
                bits |= wp.static(wp.uint64(1 << 63))
            return wp.where(negative, -1, 1), wp.cast(bits, wp.float64)
        else:
            # Scale before adding. All digit powers and nonzero results fit in
            # normal FP64, even at the extremes of the finite binary32 domain.
            value = wp.float64(0.0)
            for k in range(wp.static(digits)):
                value += wp.float64(words[k]) * _power_of_two(24 * k - wp.static(149 * degree))
            sign = wp.where(value == wp.float64(0.0), 0, wp.where(negative, -1, 1))
            return sign, wp.float32(wp.where(negative, -value, value))

    def make_expansion(finalize, suffix):
        @wp.func(name=f"_{name}_expand_{suffix}", inline=False)
        def expand(points: Points):
            acc = Expansion()
            for index in range(wp.static(num_terms)):
                offset, product = term(points, index)
                for j in range(wp.static(product_digits)):
                    acc[offset + j] += product[j]
            return finalize(acc)

        return expand

    expand_sign = make_expansion(expansion_sign, "sign")
    expand_estimate = make_expansion(expansion_estimate, "estimate")

    @wp.func(name=f"_{name}_checked_sign", inline=False if double and not lifted else None)
    def checked_sign(points: Points):
        # Returns 2 for nonfinite operands. A second return value would go
        # through memory where this function is not inlined.
        filtered = fast_filter(points)
        if filtered.status == int(PredicateStatus.UNCERTAIN):
            return expand_sign(points)
        return wp.where(filtered.status == int(PredicateStatus.INVALID), 2, filtered.sign)

    @wp.func(name=f"_{name}_sign")
    def sign(points: Points):
        if wp.static(double and not lifted):
            # Usually the translated determinant certifies its own sign before
            # inspecting operand bits. It cannot do so for nonfinite operands.
            value, scale = evaluate_wide(points)
            certified = _orientation_certificate(value, scale)
            if certified != 0:
                return certified, True
        code = checked_sign(points)
        return wp.where(code == 2, 0, code), code != 2

    @wp.func(name=f"_{name}_estimate")
    def estimate(points: Points):
        filtered, value = filter_estimate(points)
        if filtered.status == int(PredicateStatus.UNCERTAIN):
            sign, magnitude = expand_estimate(points)
            return sign, magnitude, True
        return filtered.sign, dtype(value), filtered.status == int(PredicateStatus.CERTIFIED)

    @wp.func(name=f"_{name}_shared_estimate")
    def shared_estimate(acc: Any):
        # expansion_estimate() for the block's shared digits. The one lane that calls it
        # normalizes the digits while reading them and keeps only the leading ones.
        carry = wp.int64(0)
        for k in range(wp.static(digits - 1)):
            carry = (acc[k] + carry) >> _SHIFT
        negative = acc[wp.static(digits - 1)] + carry < wp.int64(0)
        carry = wp.int64(0)
        complement = wp.int64(1)
        # The leading nonzero digit, the three below it and whether a lower one is nonzero.
        top = int(-1)
        w0 = wp.int64(0)
        w1 = wp.int64(0)
        w2 = wp.int64(0)
        w3 = wp.int64(0)
        below = wp.int64(0)
        h1 = wp.int64(0)
        h2 = wp.int64(0)
        h3 = wp.int64(0)
        older = wp.int64(0)
        value = wp.float64(0.0)
        for k in range(wp.static(digits)):
            word = acc[k] + carry
            carry = word >> _SHIFT
            digit = word & _MASK
            if negative:
                v = (_MASK - digit) + complement
                digit = v & _MASK
                complement = v >> _SHIFT
            elif k == wp.static(digits - 1):
                digit = word
            if wp.static(double):
                if digit != wp.int64(0):
                    top = k
                    w0 = digit
                    w1 = h1
                    w2 = h2
                    w3 = h3
                    below = older
                older |= h3
                h3 = h2
                h2 = h1
                h1 = digit
            else:
                value += wp.float64(digit) * _power_of_two(24 * k - wp.static(149 * degree))
        if wp.static(double):
            if top < 0:
                return 0, wp.float64(0.0)
            word_exponent = int(wp.cast(wp.float64(w0), wp.int64) >> wp.int64(52)) - 1023
            high = 24 * top + word_exponent
            exponent = high - wp.static(unit_exponent * degree)
            cut = wp.max(high - 52, wp.static(unit_exponent * degree - 1074))
            mantissa = wp.int64(0)
            for j in range(53):
                pos = cut + j
                bit = (_window_digit(top - pos // 24, w0, w1, w2, w3) >> wp.int64(pos % 24)) & wp.int64(1)
                mantissa |= bit << wp.int64(j)
            back = top - (cut - 1) // 24
            guard_word = _window_digit(back, w0, w1, w2, w3)
            guard_mask = wp.int64(1) << wp.int64((cut - 1) % 24)
            if (guard_word & guard_mask) != wp.int64(0):
                sticky = (guard_word & (guard_mask - wp.int64(1))) | below
                if back < 3:
                    sticky |= w3
                if back < 2:
                    sticky |= w2
                if back < 1:
                    sticky |= w1
                if sticky != wp.int64(0) or (mantissa & wp.int64(1)) != wp.int64(0):
                    mantissa += wp.int64(1)
            encoded = mantissa
            if exponent > 1023:
                encoded = wp.static(wp.int64(0x7FF0000000000000))
            elif exponent >= -1022:
                encoded += wp.int64(exponent + 1022) << wp.int64(52)
            bits = wp.uint64(encoded)
            if negative:
                bits |= wp.static(wp.uint64(1 << 63))
            return wp.where(negative, -1, 1), wp.cast(bits, wp.float64)
        else:
            sign = wp.where(value == wp.float64(0.0), 0, wp.where(negative, -1, 1))
            return sign, wp.float32(wp.where(negative, -value, value))

    @wp.func(name=f"_{name}_expand_cooperative")
    def expand_cooperative(points: Points, lane: int):
        # One block expands one common set of operands.
        acc = wp.tile_zeros(shape=wp.static(digits), dtype=wp.int64, storage="shared")
        for batch in range((wp.static(num_terms) + wp.block_dim() - 1) // wp.block_dim()):
            index = batch * wp.block_dim() + lane
            offset, product = term(points, wp.min(index, wp.static(num_terms - 1)))
            for j in range(wp.static(product_digits)):
                wp.tile_scatter_add(acc, offset + j, product[j], index < wp.static(num_terms))
        completed = expansion_sign(acc)
        # An empty update that only synchronizes the block: every lane has read the shared
        # digits before any lane returns and the block's shared memory is reused.
        wp.tile_scatter_add(acc, 0, wp.int64(0), False)
        return completed

    @wp.func(name=f"_{name}_expand_cooperative_estimate")
    def expand_cooperative_estimate(points: Points, lane: int, wanted: bool):
        # expand_cooperative(), with the sign and the estimate for the one lane that wants them.
        acc = wp.tile_zeros(shape=wp.static(digits), dtype=wp.int64, storage="shared")
        for batch in range((wp.static(num_terms) + wp.block_dim() - 1) // wp.block_dim()):
            index = batch * wp.block_dim() + lane
            offset, product = term(points, wp.min(index, wp.static(num_terms - 1)))
            for j in range(wp.static(product_digits)):
                wp.tile_scatter_add(acc, offset + j, product[j], index < wp.static(num_terms))
        answer = int(0)
        value = dtype(0.0)
        if wanted:
            answer, value = shared_estimate(acc)
        # As in expand_cooperative(), wait for the lane that reads the shared digits.
        wp.tile_scatter_add(acc, 0, wp.int64(0), False)
        return answer, value

    @wp.func(name=f"_{name}_slow_cooperative")
    def slow_cooperative(points: Points):
        return expand_cooperative(points, _block_lane())

    @wp.func(name=f"_{name}_cooperative")
    def cooperative(points: Points, active: bool):
        lane = _block_lane()
        answer = int(0)
        valid = True
        pending = int(-1)
        if active:
            filtered = fast_filter(points)
            answer = filtered.sign
            valid = filtered.status != int(PredicateStatus.INVALID)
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
        return answer, valid

    @wp.func(name=f"_{name}_cooperative_estimate")
    def cooperative_estimate(points: Points, active: bool):
        # The stages of estimate(), with the block sharing each expansion.
        lane = _block_lane()
        answer = int(0)
        value = dtype(wp.nan)
        valid = True
        pending = int(-1)
        if active:
            filtered, wide = filter_estimate(points)
            answer = filtered.sign
            value = dtype(wide)
            valid = filtered.status != int(PredicateStatus.INVALID)
            if filtered.status == int(PredicateStatus.UNCERTAIN):
                pending = lane
        flat = wp.cast(points, Flat)
        operands = wp.tile(flat, preserve_type=True)
        while True:
            owner = wp.tile_max(wp.tile(pending))[0]
            if owner < 0:
                break
            chosen = wp.cast(wp.tile_extract(operands, owner), Points)
            exact, magnitude = expand_cooperative_estimate(chosen, lane, lane == owner)
            if lane == owner:
                answer = exact
                value = magnitude
                pending = -1
        return answer, value, valid

    return _Operations(
        approx, fast_filter, expand_sign, sign, estimate, cooperative, cooperative_estimate, slow_cooperative
    )

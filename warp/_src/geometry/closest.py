# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closest pairs on closed simplices, evaluated by finite feature tests."""

from typing import Any

import warp as wp
from warp._src.context import register_api_function


@wp.func(inline=True)
def _segment_pair_directed(p0: Any, p1: Any, q0: Any, v: Any, e: Any, w: Any, normalize: bool):
    # The second segment is q0 + t * v, with squared length e. The line
    # parameter s is computed from w, the direction v at the scale described
    # below. With normalize set, w is v and is scaled here, only on the path
    # that uses it. A caller that pairs several first segments with one v
    # scales it once instead and clears normalize.
    zero = type(p0[0])(0.0)
    one = type(p0[0])(1.0)
    u = p1 - p0
    r = p0 - q0
    a = wp.dot(u, u)
    f = wp.dot(v, r)
    s = zero
    t = zero
    if a == zero:
        if e > zero:
            t = wp.clamp(f / e, zero, one)
    elif e == zero:
        s = wp.clamp(-wp.dot(u, r) / a, zero, one)
    else:
        b = wp.dot(u, v)
        c = wp.dot(u, r)
        # A cross product avoids subtracting nearly equal squared dot products
        # for near-parallel segments. In particular, do not collapse short or
        # nearly parallel but nondegenerate inputs with an absolute epsilon.
        # s is invariant to scaling v. In float32, normalize its length to
        # reduce fourth-order products to second order. Dividing by e instead
        # can overflow when u is much longer than v. Float64 retains the
        # unscaled computation and its wider exponent range.
        scaled = w
        if normalize:
            scaled = w * (one / wp.sqrt(e))
        n = wp.cross(u, scaled)
        denom = wp.dot(n, n)
        if denom > zero:
            s = wp.clamp(wp.dot(wp.cross(scaled, r), n) / denom, zero, one)
        t = (b * s + f) / e
        if t < zero:
            t = zero
            s = wp.clamp(-c / a, zero, one)
        elif t > one:
            t = one
            s = wp.clamp((b - c) / a, zero, one)
    delta = r + s * u - t * v
    return s, t, wp.dot(delta, delta)


@wp.func(inline=True)
def _segment_pair(p0: Any, p1: Any, q0: Any, q1: Any, scale_free: bool):
    v = q1 - q0
    return _segment_pair_directed(p0, p1, q0, v, wp.dot(v, v), v, scale_free)


@wp.func(inline=True)
def closest_point_seg_seg(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3):
    """Return closest-point parameters and squared distance between two closed segments.

    Args:
        p0: First segment start.
        p1: First segment end.
        q0: Second segment start.
        q1: Second segment end.

    Returns:
        Tuple ``(s, t, distance_squared)``. The witnesses are
        ``p0 + s * (p1 - p0)`` and ``q0 + t * (q1 - q0)``, with both
        parameters in [0, 1]. A zero-length segment has parameter zero.
        Nonunique solutions select a deterministic pair for fixed input order.

    The selected branch is differentiable away from feature changes and ties.
    Derivatives at nonunique minima are branch derivatives, not unique geometric
    derivatives. No positive distance or length cutoff is applied. Inputs and
    intermediate products must be representable in the chosen precision. The
    float32 overload rescales its direction products to reduce sensitivity to
    input scale. Finite forward results do not guarantee finite intermediate
    products in reverse mode, particularly at extreme scales.
    """
    return _segment_pair(p0, p1, q0, q1, True)


@wp.func(inline=True)
def closest_point_seg_seg(p0: wp.vec3d, p1: wp.vec3d, q0: wp.vec3d, q1: wp.vec3d):
    return _segment_pair(p0, p1, q0, q1, False)


@wp.func(inline=True)
def _segment_triangle(p: Any, q: Any, a: Any, b: Any, c: Any, scale_free: bool):
    zero = type(a[0])(0.0)
    one = type(a[0])(1.0)
    ab = b - a
    ac = c - a
    direction = q - p
    # Normalize the float32 normal by a squared edge scale so that its squared
    # norm does not grow with the fourth power of the triangle's size.
    scale = one
    if scale_free:
        scale = wp.max(wp.dot(ab, ab), wp.dot(ac, ac))
    nn = zero
    n = type(a)(zero)
    if scale > zero:
        n = wp.cross(ab, ac)
        if scale_free:
            n = n * (one / scale)
        nn = wp.dot(n, n)
    if nn > zero:
        # The closest point on the segment to the supporting plane is globally
        # optimal if its projection lies in the triangle. Otherwise a closest
        # pair exists on a triangle edge (also when parallel to the plane).
        height = wp.dot(n, p - a)
        slope = wp.dot(n, direction)
        t = zero
        if slope != zero:
            t = wp.clamp(-height / slope, zero, one)
        offset = (p - a) + t * direction
        v = zero
        w = zero
        if scale_free:
            # Divide directly: nn * scale can be subnormal for very thin
            # triangles, and its reciprocal would then overflow.
            denominator = nn * scale
            v = wp.dot(wp.cross(offset, ac), n) / denominator
            w = wp.dot(wp.cross(ab, offset), n) / denominator
        else:
            v = wp.dot(wp.cross(offset, ac), n) / nn
            w = wp.dot(wp.cross(ab, offset), n) / nn
        # Test the returned weight itself: v + w <= 1 can hold after rounding
        # while one - v - w is still slightly negative.
        u = one - v - w
        if u >= zero and v >= zero and w >= zero:
            bary = type(a)(u, v, w)
            delta = v * ab + w * ac - offset
            return t, bary, wp.dot(delta, delta)

    # The three edge queries share the segment. Form its squared length and,
    # in float32, its unit direction once instead of once per edge.
    length_sq = wp.dot(direction, direction)
    scaled = direction
    if scale_free and length_sq > zero:
        scaled = direction * (one / wp.sqrt(length_sq))
    s, t, best = _segment_pair_directed(a, b, p, direction, length_sq, scaled, False)
    bary = type(a)(one - s, s, zero)
    # An edge's closest point at a triangle vertex is never strictly closer
    # than the closest point of the other edge through that vertex. Decide
    # those pairs by this rule, not by comparing their rounded squared
    # distances: the two agree to within rounding near a vertex, and letting
    # the vertex win would hide the open-edge minimum next to it. Selects keep
    # the added tests free of branches.
    edge_s, edge_t, d2 = _segment_pair_directed(b, c, p, direction, length_sq, scaled, False)
    take = edge_s > zero and (s == one or d2 < best)
    bary = wp.where(take, type(a)(zero, one - edge_s, edge_s), bary)
    t = wp.where(take, edge_t, t)
    best = wp.where(take, d2, best)
    # Before edge ca, the middle weight is zero only at vertex a or c.
    edge_s, edge_t, d2 = _segment_pair_directed(c, a, p, direction, length_sq, scaled, False)
    take = edge_s > zero and edge_s < one and (bary[1] == zero or d2 < best)
    bary = wp.where(take, type(a)(edge_s, zero, one - edge_s), bary)
    t = wp.where(take, edge_t, t)
    best = wp.where(take, d2, best)
    return t, bary, best


@wp.func(inline=True)
def closest_point_seg_tri(p0: wp.vec3, p1: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3):
    """Return closest-point coordinates and squared distance for a segment and triangle.

    Args:
        p0: Segment start.
        p1: Segment end.
        v0: First triangle vertex.
        v1: Second triangle vertex.
        v2: Third triangle vertex.

    Returns:
        Tuple ``(t, bary, distance_squared)``. The witnesses are
        ``p0 + t * (p1 - p0)`` and ``bary[0] * v0 + bary[1] * v1 + bary[2] * v2``.
        ``t`` lies in [0, 1]; barycentric coordinates are nonnegative and sum to
        one. Degenerate triangles are treated as the union of their edges.

    This finite feature query includes piercing, coplanar, and boundary cases.
    Nonunique minima use deterministic input-order tie breaking. Derivatives
    follow the selected branch away from feature changes; they are not unique
    at ties. No geometric tolerance is applied. Inputs and intermediate products
    must be representable in the chosen precision. The float32 overload rescales
    its normal to reduce sensitivity to input scale. Finite forward results do
    not guarantee finite intermediate products in reverse mode, particularly at
    extreme scales.
    """
    return _segment_triangle(p0, p1, v0, v1, v2, True)


@wp.func(inline=True)
def closest_point_seg_tri(p0: wp.vec3d, p1: wp.vec3d, v0: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d):
    return _segment_triangle(p0, p1, v0, v1, v2, False)


register_api_function(closest_point_seg_seg, module="warp.geometry", python_callable=True, differentiable=True)
register_api_function(closest_point_seg_tri, module="warp.geometry", python_callable=True, differentiable=True)

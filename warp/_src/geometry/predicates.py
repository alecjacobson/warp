# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometric predicates on finite binary32 or binary64 sites and additive power weights."""

from functools import update_wrapper

import warp as wp
from warp._src.context import register_api_function
from warp._src.geometry._predicate_math import (
    PredicateEstimate,
    PredicateFilterResult,
    _make_exponent_sign,
    _make_operations,
    _orient3d_exponent_certificate,
)


def _public_predicate(predicate):
    # Warp collects both typed overloads under the first function. Use its
    # shared documentation and apply the gradient contract to both signatures.
    update_wrapper(predicate, predicate.func)
    differentiable = predicate.key.endswith("_approx")
    for overload in predicate.user_overloads.values():
        overload.is_differentiable = differentiable
        if not overload.doc:
            overload.doc = predicate.doc.partition(".. testcode::")[0].strip()
    register_api_function(predicate, module="warp.geometry", python_callable=False, differentiable=differentiable)
    return predicate


_orient2d = _make_operations("orient2d", 2, lifted=False, weighted=False)
_orient2d_f64 = _make_operations("orient2d_f64", 2, lifted=False, weighted=False, dtype=wp.float64)
_orient2d_sign = _make_exponent_sign("orient2d", 2, wp.float32, _orient2d)
_orient2d_sign_f64 = _make_exponent_sign("orient2d", 2, wp.float64, _orient2d_f64)


@wp.func
def _pack_orient2d(a: wp.vec2, b: wp.vec2, c: wp.vec2):
    return wp.matrix_from_rows(a, b, c)


@wp.func
def _pack_orient2d(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d):
    return wp.matrix_from_rows(a, b, c)


@wp.func
def orient2d(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    """Return +1 for counterclockwise order, -1 for clockwise order, and zero for collinearity.

    All sites must be finite and have the same precision (binary32 or binary64).
    The sign is nondifferentiable.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        result = wp.map(geo.orient2d, a, b, c).numpy()
        assert result[0] == 1
    """
    return _orient2d_sign(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.int32:
    return _orient2d_sign_f64(_pack_orient2d(a, b, c))


@wp.func
def orient2d_approx(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        result = wp.map(geo.orient2d_approx, a, b, c).numpy()
        assert result[0] > 0
    """
    return _orient2d.approx(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d_approx(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.float64:
    return _orient2d_f64.approx(_pack_orient2d(a, b, c))


@wp.func
def orient2d_fast_filter(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        result = wp.map(geo.orient2d_fast_filter, a, b, c).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == 1
    """
    return _orient2d.fast_filter(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d_fast_filter(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> PredicateFilterResult:
    return _orient2d_f64.fast_filter(_pack_orient2d(a, b, c))


@wp.func
def orient2d_slow_expansion(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        result = wp.map(geo.orient2d_slow_expansion, a, b, c).numpy()
        assert result[0] == 1
    """
    return _orient2d.slow(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d_slow_expansion(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.int32:
    return _orient2d_f64.slow(_pack_orient2d(a, b, c))


@wp.func
def orient2d_slow_expansion_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    """Expand one determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same finite binary32 or binary64 sites.
    The nondifferentiable sign follows ``orient2d``, including zero for a tie.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel(module="unique")
        def resolve(sites: wp.array2d[wp.vec2], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.orient2d_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2]
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0], [1, 0], [0, 1]]], dtype=wp.vec2)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == 1
    """
    return _orient2d.slow_cooperative(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d_slow_expansion_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.int32:
    return _orient2d_f64.slow_cooperative(_pack_orient2d(a, b, c))


@wp.func
def orient2d_with_estimate(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites must be finite and have the same precision (binary32 or binary64).
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        result = wp.map(geo.orient2d_with_estimate, a, b, c).numpy()
        assert result["sign"][0] == 1
        assert result["estimate"][0] == 1.0
    """
    return _orient2d.estimate(_pack_orient2d(a, b, c))


@_public_predicate
@wp.func
def orient2d_with_estimate(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> PredicateEstimate:
    return _orient2d_f64.estimate(_pack_orient2d(a, b, c))


@wp.func
def orient2d_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, active: bool) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            sign = geo.orient2d_cooperative(a, b, c, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    return _orient2d.cooperative(_pack_orient2d(a, b, c), active)


@_public_predicate
@wp.func
def orient2d_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, active: bool) -> wp.int32:
    return _orient2d_f64.cooperative(_pack_orient2d(a, b, c), active)


_orient3d = _make_operations("orient3d", 3, lifted=False, weighted=False)
_orient3d_f64 = _make_operations("orient3d_f64", 3, lifted=False, weighted=False, dtype=wp.float64)
_orient3d_sign = _make_exponent_sign("orient3d", 3, wp.float32, _orient3d)


@wp.func
def _pack_orient3d(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    return wp.matrix_from_rows(a, b, c, d)


@wp.func
def _pack_orient3d(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    return wp.matrix_from_rows(a, b, c, d)


@wp.func
def orient3d(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    """Return the exact sign of the determinant of the rows a-d, b-d and c-d.

    All sites must be finite and have the same precision (binary32 or binary64).
    The sign is nondifferentiable.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        result = wp.map(geo.orient3d, a, b, c, d).numpy()
        assert result[0] == -1
    """
    return _orient3d_sign(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    """Return the exact orientation sign of four finite binary64 sites.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3d)
        b = wp.vec3d(1.0, 0.0, 1.0)
        c = wp.vec3d(0.0, 1.0, 1.0)
        d = wp.vec3d(0.0, 0.0, 1.0 + 2.0**-52)
        assert wp.map(geo.orient3d, a, b, c, d).numpy()[0] == -1
    """
    points = _pack_orient3d(a, b, c, d)
    certified = _orient3d_exponent_certificate(a, b, c, d, _orient3d_f64.approx(points))
    if certified != 0:
        return certified
    return _orient3d_f64.sign(points)


@wp.func
def orient3d_approx(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        result = wp.map(geo.orient3d_approx, a, b, c, d).numpy()
        assert result[0] < 0
    """
    return _orient3d.approx(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d_approx(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.float64:
    return _orient3d_f64.approx(_pack_orient3d(a, b, c, d))


@wp.func
def orient3d_fast_filter(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        result = wp.map(geo.orient3d_fast_filter, a, b, c, d).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == -1
    """
    return _orient3d.fast_filter(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d_fast_filter(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> PredicateFilterResult:
    return _orient3d_f64.fast_filter(_pack_orient3d(a, b, c, d))


@wp.func
def orient3d_slow_expansion(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        result = wp.map(geo.orient3d_slow_expansion, a, b, c, d).numpy()
        assert result[0] == -1
    """
    return _orient3d.slow(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d_slow_expansion(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    return _orient3d_f64.slow(_pack_orient3d(a, b, c, d))


@wp.func
def orient3d_slow_expansion_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    """Expand one determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same finite binary32 or binary64 sites.
    The nondifferentiable sign follows ``orient3d``, including zero for a tie.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel(module="unique")
        def resolve(sites: wp.array2d[wp.vec3], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.orient3d_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2], sites[i, 3]
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=wp.vec3)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == -1
    """
    return _orient3d.slow_cooperative(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d_slow_expansion_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    return _orient3d_f64.slow_cooperative(_pack_orient3d(a, b, c, d))


@wp.func
def orient3d_with_estimate(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites must be finite and have the same precision (binary32 or binary64).
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        result = wp.map(geo.orient3d_with_estimate, a, b, c, d).numpy()
        assert result["sign"][0] == -1
        assert result["estimate"][0] == -1.0
    """
    return _orient3d.estimate(_pack_orient3d(a, b, c, d))


@_public_predicate
@wp.func
def orient3d_with_estimate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> PredicateEstimate:
    return _orient3d_f64.estimate(_pack_orient3d(a, b, c, d))


@wp.func
def orient3d_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, active: bool) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec3(0.0)
            b = wp.vec3(1.0, 0.0, 0.0)
            c = wp.vec3(0.0, 1.0, 0.0)
            d = wp.vec3(0.0, 0.0, 1.0)
            sign = geo.orient3d_cooperative(a, b, c, d, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == -1
    """
    return _orient3d.cooperative(_pack_orient3d(a, b, c, d), active)


@_public_predicate
@wp.func
def orient3d_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, active: bool) -> wp.int32:
    return _orient3d_f64.cooperative(_pack_orient3d(a, b, c, d), active)


_incircle = _make_operations("incircle", 2, lifted=True, weighted=False)
_incircle_f64 = _make_operations("incircle_f64", 2, lifted=True, weighted=False, dtype=wp.float64)
_incircle_sign = _make_exponent_sign("incircle", 2, wp.float32, _incircle, lifted=True)


@wp.func
def _pack_incircle(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2):
    return wp.matrix_from_rows(a, b, c, q)


@wp.func
def _pack_incircle(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d):
    return wp.matrix_from_rows(a, b, c, q)


@wp.func
def incircle(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.int32:
    """Return the oriented circumcircle sign, positive inside for counterclockwise abc.

    All sites must be finite and have the same precision (binary32 or binary64).
    The sign is nondifferentiable.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle, a, b, c, q).numpy()
        assert result[0] == 1
    """
    return _incircle_sign(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.int32:
    return _incircle_f64.sign(_pack_incircle(a, b, c, q))


@wp.func
def incircle_approx(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_approx, a, b, c, q).numpy()
        assert result[0] > 0
    """
    return _incircle.approx(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle_approx(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.float64:
    return _incircle_f64.approx(_pack_incircle(a, b, c, q))


@wp.func
def incircle_fast_filter(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_fast_filter, a, b, c, q).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == 1
    """
    return _incircle.fast_filter(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle_fast_filter(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> PredicateFilterResult:
    return _incircle_f64.fast_filter(_pack_incircle(a, b, c, q))


@wp.func
def incircle_slow_expansion(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_slow_expansion, a, b, c, q).numpy()
        assert result[0] == 1
    """
    return _incircle.slow(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle_slow_expansion(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.int32:
    return _incircle_f64.slow(_pack_incircle(a, b, c, q))


@wp.func
def incircle_slow_expansion_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.int32:
    """Expand one determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same finite binary32 or binary64 sites.
    The nondifferentiable sign follows ``incircle``, including zero for a tie.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel(module="unique")
        def resolve(sites: wp.array2d[wp.vec2], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.incircle_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2], sites[i, 3]
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0], [1, 0], [0, 1], [1, 1]]], dtype=wp.vec2)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == 0
    """
    return _incircle.slow_cooperative(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle_slow_expansion_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.int32:
    return _incircle_f64.slow_cooperative(_pack_incircle(a, b, c, q))


@wp.func
def incircle_with_estimate(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites must be finite and have the same precision (binary32 or binary64).
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_with_estimate, a, b, c, q).numpy()
        assert result["sign"][0] == 1
        assert result["estimate"][0] == 0.375
    """
    return _incircle.estimate(_pack_incircle(a, b, c, q))


@_public_predicate
@wp.func
def incircle_with_estimate(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> PredicateEstimate:
    return _incircle_f64.estimate(_pack_incircle(a, b, c, q))


@wp.func
def incircle_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, active: bool) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            q = wp.vec2(0.25)
            sign = geo.incircle_cooperative(a, b, c, q, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    return _incircle.cooperative(_pack_incircle(a, b, c, q), active)


@_public_predicate
@wp.func
def incircle_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, active: bool) -> wp.int32:
    return _incircle_f64.cooperative(_pack_incircle(a, b, c, q), active)


_incircle_weighted = _make_operations("incircle_weighted", 2, lifted=True, weighted=True)
_incircle_weighted_f64 = _make_operations("incircle_weighted_f64", 2, lifted=True, weighted=True, dtype=wp.float64)
_incircle_weighted_sign = _make_exponent_sign(
    "incircle_weighted", 2, wp.float32, _incircle_weighted, lifted=True, weighted=True
)


@wp.func
def _pack_incircle_weighted(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
):
    return wp.matrix_from_rows(
        wp.vec3(a[0], a[1], wa), wp.vec3(b[0], b[1], wb), wp.vec3(c[0], c[1], wc), wp.vec3(q[0], q[1], wq)
    )


@wp.func
def _pack_incircle_weighted(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
):
    return wp.matrix_from_rows(
        wp.vec3d(a[0], a[1], wa), wp.vec3d(b[0], b[1], wb), wp.vec3d(c[0], c[1], wc), wp.vec3d(q[0], q[1], wq)
    )


@wp.func
def incircle_weighted(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.int32:
    """Return the oriented power-circle sign, positive inside for counterclockwise abc.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The sign is nondifferentiable.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(2.0, 0.0)
        result = wp.map(geo.incircle_weighted, a, b, c, q, 0.0, 0.0, 0.0, 3.0).numpy()
        assert result[0] == 1
    """
    return _incircle_weighted_sign(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.int32:
    return _incircle_weighted_f64.sign(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_approx(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_weighted_approx, a, b, c, q, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result[0] > 0
    """
    return _incircle_weighted.approx(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted_approx(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.float64:
    return _incircle_weighted_f64.approx(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_fast_filter(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites or weights produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_weighted_fast_filter, a, b, c, q, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == 1
    """
    return _incircle_weighted.fast_filter(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted_fast_filter(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> PredicateFilterResult:
    return _incircle_weighted_f64.fast_filter(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_slow_expansion(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        result = wp.map(geo.incircle_weighted_slow_expansion, a, b, c, q, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result[0] == 1
    """
    return _incircle_weighted.slow(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted_slow_expansion(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.int32:
    return _incircle_weighted_f64.slow(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_slow_expansion_cooperative(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.int32:
    """Expand one determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same finite binary32 or binary64 sites and squared-distance weights.
    The nondifferentiable sign follows ``incircle_weighted``, including zero for a tie.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel(module="unique")
        def resolve(sites: wp.array2d[wp.vec2], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.incircle_weighted_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2], sites[i, 3], 0.0, 0.0, 0.0, 1.0
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0], [1, 0], [0, 1], [1, 1]]], dtype=wp.vec2)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == 1
    """
    return _incircle_weighted.slow_cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted_slow_expansion_cooperative(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.int32:
    return _incircle_weighted_f64.slow_cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_with_estimate(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(2.0, 0.0)
        result = wp.map(geo.incircle_weighted_with_estimate, a, b, c, q, 0.0, 0.0, 0.0, 3.0).numpy()
        assert result["sign"][0] == 1
        assert result["estimate"][0] == 1.0
    """
    return _incircle_weighted.estimate(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_public_predicate
@wp.func
def incircle_weighted_with_estimate(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> PredicateEstimate:
    return _incircle_weighted_f64.estimate(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def incircle_weighted_cooperative(
    a: wp.vec2,
    b: wp.vec2,
    c: wp.vec2,
    q: wp.vec2,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wq: wp.float32,
    active: bool,
) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            q = wp.vec2(0.25)
            sign = geo.incircle_weighted_cooperative(a, b, c, q, 0.0, 0.0, 0.0, 0.0, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    return _incircle_weighted.cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


@_public_predicate
@wp.func
def incircle_weighted_cooperative(
    a: wp.vec2d,
    b: wp.vec2d,
    c: wp.vec2d,
    q: wp.vec2d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wq: wp.float64,
    active: bool,
) -> wp.int32:
    return _incircle_weighted_f64.cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


_insphere = _make_operations("insphere", 3, lifted=True, weighted=False)
_insphere_f64 = _make_operations("insphere_f64", 3, lifted=True, weighted=False, dtype=wp.float64)


@wp.func
def _pack_insphere(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3):
    return wp.matrix_from_rows(a, b, c, d, q)


@wp.func
def _pack_insphere(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d):
    return wp.matrix_from_rows(a, b, c, d, q)


@wp.func
def insphere(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.int32:
    """Return the oriented circumsphere sign, positive inside for positive orient3d(a, b, c, d).

    All sites must be finite and have the same precision (binary32 or binary64).
    The sign is nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere, a, b, c, d, q).numpy()
        assert result[0] == -1
    """
    return _insphere.sign(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.int32:
    return _insphere_f64.sign(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_approx(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_approx, a, b, c, d, q).numpy()
        assert result[0] < 0
    """
    return _insphere.approx(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere_approx(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.float64:
    return _insphere_f64.approx(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_fast_filter(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_fast_filter, a, b, c, d, q).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == -1
    """
    return _insphere.fast_filter(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere_fast_filter(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> PredicateFilterResult:
    return _insphere_f64.fast_filter(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_slow_expansion(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_slow_expansion, a, b, c, d, q).numpy()
        assert result[0] == -1
    """
    return _insphere.slow(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere_slow_expansion(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.int32:
    return _insphere_f64.slow(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_slow_expansion_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.int32:
    """Expand one insphere determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same five finite binary32 or binary64 sites.
    The call goes directly to expansion and uses the same sign convention as
    ``insphere``, including zero for a tie. The sign is nondifferentiable.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def resolve(sites: wp.array2d[wp.vec3], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.insphere_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2], sites[i, 3], sites[i, 4]
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]], dtype=wp.vec3)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == 0
    """
    return _insphere.slow_cooperative(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere_slow_expansion_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.int32:
    return _insphere_f64.slow_cooperative(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_with_estimate(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites must be finite and have the same precision (binary32 or binary64).
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_with_estimate, a, b, c, d, q).numpy()
        assert result["sign"][0] == -1
        assert result["estimate"][0] == -0.5625
    """
    return _insphere.estimate(_pack_insphere(a, b, c, d, q))


@_public_predicate
@wp.func
def insphere_with_estimate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> PredicateEstimate:
    return _insphere_f64.estimate(_pack_insphere(a, b, c, d, q))


@wp.func
def insphere_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3, active: bool) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec3(0.0)
            b = wp.vec3(1.0, 0.0, 0.0)
            c = wp.vec3(0.0, 1.0, 0.0)
            d = wp.vec3(0.0, 0.0, 1.0)
            q = wp.vec3(0.25)
            sign = geo.insphere_cooperative(a, b, c, d, q, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == -1
    """
    return _insphere.cooperative(_pack_insphere(a, b, c, d, q), active)


@_public_predicate
@wp.func
def insphere_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d, active: bool) -> wp.int32:
    return _insphere_f64.cooperative(_pack_insphere(a, b, c, d, q), active)


_insphere_weighted = _make_operations("insphere_weighted", 3, lifted=True, weighted=True)
_insphere_weighted_f64 = _make_operations("insphere_weighted_f64", 3, lifted=True, weighted=True, dtype=wp.float64)


@wp.func
def _pack_insphere_weighted(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
):
    return wp.matrix_from_rows(
        wp.vec4(a[0], a[1], a[2], wa),
        wp.vec4(b[0], b[1], b[2], wb),
        wp.vec4(c[0], c[1], c[2], wc),
        wp.vec4(d[0], d[1], d[2], wd),
        wp.vec4(q[0], q[1], q[2], wq),
    )


@wp.func
def _pack_insphere_weighted(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
):
    return wp.matrix_from_rows(
        wp.vec4d(a[0], a[1], a[2], wa),
        wp.vec4d(b[0], b[1], b[2], wb),
        wp.vec4d(c[0], c[1], c[2], wc),
        wp.vec4d(d[0], d[1], d[2], wd),
        wp.vec4d(q[0], q[1], q[2], wq),
    )


@wp.func
def insphere_weighted(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> wp.int32:
    """Return the oriented power-sphere sign, positive inside for positive orient3d(a, b, c, d).

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The sign is nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(2.0, 0.0, 0.0)
        result = wp.map(geo.insphere_weighted, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 3.0).numpy()
        assert result[0] == -1
    """
    return _insphere_weighted.sign(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> wp.int32:
    return _insphere_weighted_f64.sign(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_approx(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_weighted_approx, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result[0] < 0
    """
    return _insphere_weighted.approx(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted_approx(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> wp.float64:
    return _insphere_weighted_f64.approx(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_fast_filter(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites or weights produce ``PredicateStatus.INVALID``.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_weighted_fast_filter, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result["status"][0] == geo.PredicateStatus.CERTIFIED
        assert result["sign"][0] == -1
    """
    return _insphere_weighted.fast_filter(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted_fast_filter(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> PredicateFilterResult:
    return _insphere_weighted_f64.fast_filter(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_slow_expansion(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        result = wp.map(geo.insphere_weighted_slow_expansion, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 0.0).numpy()
        assert result[0] == -1
    """
    return _insphere_weighted.slow(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted_slow_expansion(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> wp.int32:
    return _insphere_weighted_f64.slow(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_slow_expansion_cooperative(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> wp.int32:
    """Expand one determinant per tiled block and return its exact sign in every lane.

    Every lane must reach the call with the same finite binary32 or binary64 sites and squared-distance weights.
    The nondifferentiable sign follows ``insphere_weighted``, including zero for a tie.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel(module="unique")
        def resolve(sites: wp.array2d[wp.vec3], pending: wp.array[int], signs: wp.array[int]):
            block, lane = wp.tid()
            i = pending[block]
            sign = geo.insphere_weighted_slow_expansion_cooperative(
                sites[i, 0], sites[i, 1], sites[i, 2], sites[i, 3], sites[i, 4], 0.0, 0.0, 0.0, 0.0, 1.0
            )
            if lane == 0:
                signs[i] = sign

        sites = wp.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]], dtype=wp.vec3)
        pending = wp.array([0], dtype=int)
        signs = wp.full(1, 2, dtype=int)
        wp.launch_tiled(resolve, dim=1, inputs=[sites, pending, signs], block_dim=32)
        assert signs.numpy()[0] == -1
    """
    return _insphere_weighted.slow_cooperative(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted_slow_expansion_cooperative(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> wp.int32:
    return _insphere_weighted_f64.slow_cooperative(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_with_estimate(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
) -> PredicateEstimate:
    """Return the exact sign and a signed FP64 estimate in original determinant units.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The estimate can round to signed zero or infinity for binary64 inputs.
    Both fields are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(2.0, 0.0, 0.0)
        result = wp.map(geo.insphere_weighted_with_estimate, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 3.0).numpy()
        assert result["sign"][0] == -1
        assert result["estimate"][0] == -1.0
    """
    return _insphere_weighted.estimate(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_public_predicate
@wp.func
def insphere_weighted_with_estimate(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
) -> PredicateEstimate:
    return _insphere_weighted_f64.estimate(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@wp.func
def insphere_weighted_cooperative(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    d: wp.vec3,
    q: wp.vec3,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wd: wp.float32,
    wq: wp.float32,
    active: bool,
) -> wp.int32:
    """Collectively return the exact sign for each active lane in a tiled launch.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64). All block lanes must participate, including inactive padding.
    Inactive lanes return zero.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec3(0.0)
            b = wp.vec3(1.0, 0.0, 0.0)
            c = wp.vec3(0.0, 1.0, 0.0)
            d = wp.vec3(0.0, 0.0, 1.0)
            q = wp.vec3(0.25)
            sign = geo.insphere_weighted_cooperative(a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 0.0, lane == 0)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == -1
    """
    return _insphere_weighted.cooperative(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)


@_public_predicate
@wp.func
def insphere_weighted_cooperative(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    q: wp.vec3d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wd: wp.float64,
    wq: wp.float64,
    active: bool,
) -> wp.int32:
    return _insphere_weighted_f64.cooperative(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)

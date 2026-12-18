# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometric predicates on finite binary32 or binary64 sites and additive power weights."""

from functools import update_wrapper
from typing import Any

import warp as wp
from warp._src.context import register_api_function
from warp._src.geometry._predicate_math import (
    PredicateFilterResult,
    _make_exponent_stage,
    _make_operations,
    _make_tile_stage,
    _orient3d_exponent_certificate,
)


def _public_predicate(predicate):
    # Warp collects both typed overloads under the first function. Use its
    # shared documentation and apply the gradient contract to both signatures.
    # A tile function has one generic signature, whose instances inherit the contract.
    update_wrapper(predicate, predicate.func)
    differentiable = predicate.key.endswith("_approx")
    for overload in (*predicate.user_overloads.values(), *predicate.user_templates.values()):
        overload.is_differentiable = differentiable
        if not overload.doc:
            overload.doc = predicate.doc.partition(".. testcode::")[0].strip()
    register_api_function(predicate, module="warp.geometry", python_callable=False, differentiable=differentiable)
    return predicate


def _nondifferentiable(predicate):
    # A private function returns a sign or a filter result, from its typed overloads or,
    # for a tile function, from the instances of its one generic signature.
    for overload in (*predicate.user_overloads.values(), *predicate.user_templates.values()):
        overload.is_differentiable = False
    return predicate


# The private ``_<family>_fast_filter``, ``_<family>_slow_expansion`` and
# ``_tile_<family>_slow_expansion`` functions are the parts of a two-pass
# schedule: one launch filters every query and a second resolves the uncertain
# ones. They are tested but not exported from ``warp.geometry``.

_orient2d = _make_operations("orient2d", 2, lifted=False, weighted=False)
_orient2d_f64 = _make_operations("orient2d_f64", 2, lifted=False, weighted=False, dtype=wp.float64)
_orient2d_sign, _orient2d_estimate, _orient2d_certify = _make_exponent_stage("orient2d", 2, wp.float32, _orient2d)
_orient2d_sign_f64, _orient2d_estimate_f64, _orient2d_certify_f64 = _make_exponent_stage(
    "orient2d", 2, wp.float64, _orient2d_f64
)

_orient2d_tile, _orient2d_tile_estimate = _make_tile_stage("orient2d", 2, wp.float32, _orient2d, _orient2d_certify)
_orient2d_tile_f64, _orient2d_tile_estimate_f64 = _make_tile_stage(
    "orient2d", 2, wp.float64, _orient2d_f64, _orient2d_certify_f64
)


@wp.func
def _pack_orient2d(a: wp.vec2, b: wp.vec2, c: wp.vec2):
    return wp.matrix_from_rows(a, b, c)


@wp.func
def _pack_orient2d(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d):
    return wp.matrix_from_rows(a, b, c)


@wp.func
def orient2d(a: wp.vec2, b: wp.vec2, c: wp.vec2, estimate: bool = False) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return +1 for counterclockwise order, -1 for clockwise order, and zero for collinearity.

    All sites must have the same precision (binary32 or binary64).
    The return values are nondifferentiable.

    Args:
        a: First site of the triangle.
        b: Second site of the triangle.
        c: Third site of the triangle.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN. On CUDA, an estimate from binary64 operands requires
            ``block_dim <= 256`` and reserves extra stack memory. See
            :ref:`geometric_predicates_gpu_resources`.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates twice the signed area
        of ``abc`` in the precision of the sites. It can round to zero or
        overflow to infinity, so use ``sign`` for decisions. ``valid`` is
        ``False`` if any site is not finite. Then ``sign`` is 0 and ``estimate``
        is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.orient2d, a, b, c, False)
        _, doubled_area, _ = wp.map(geo.orient2d, a, b, c, True)
        assert sign.numpy()[0] == 1
        assert doubled_area.numpy()[0] == 1.0
    """
    points = _pack_orient2d(a, b, c)
    if estimate:
        return _orient2d_estimate(points)
    sign, valid = _orient2d_sign(points)
    return sign, wp.float32(wp.nan), valid


@_public_predicate
@wp.func
def orient2d(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, estimate: bool = False) -> tuple[wp.int32, wp.float64, wp.bool]:
    points = _pack_orient2d(a, b, c)
    if estimate:
        return _orient2d_estimate_f64(points)
    sign, valid = _orient2d_sign_f64(points)
    return sign, wp.float64(wp.nan), valid


@wp.func
def orient2d_approx(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _orient2d_fast_filter(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.
    """
    return _orient2d.fast_filter(_pack_orient2d(a, b, c))


@_nondifferentiable
@wp.func
def _orient2d_fast_filter(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> PredicateFilterResult:
    return _orient2d_f64.fast_filter(_pack_orient2d(a, b, c))


@wp.func
def _orient2d_slow_expansion(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).
    """
    return _orient2d.slow(_pack_orient2d(a, b, c))


@_nondifferentiable
@wp.func
def _orient2d_slow_expansion(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.int32:
    return _orient2d_f64.slow(_pack_orient2d(a, b, c))


@wp.func
def _orient2d_slow_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    return _orient2d.slow_cooperative(_pack_orient2d(a, b, c))


@_nondifferentiable
@wp.func
def _orient2d_slow_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> wp.int32:
    return _orient2d_f64.slow_cooperative(_pack_orient2d(a, b, c))


@_nondifferentiable
@wp.func
def _tile_orient2d_slow_expansion(a: Any, b: Any, c: Any):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites. The sign follows :func:`orient2d`, including
    zero for a tie, and is nondifferentiable.

    Args:
        a: Tile holding the first site of the triangle in every lane. Make
            the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site of the triangle in every lane.
        c: Tile holding the third site of the triangle in every lane.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(_orient2d_slow_cooperative(wp.untile(a), wp.untile(b), wp.untile(c)))


@wp.func
def _orient2d_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, active: bool):
    return _orient2d_tile(_pack_orient2d(a, b, c), active)


@_nondifferentiable
@wp.func
def _orient2d_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, active: bool):
    return _orient2d_tile_f64(_pack_orient2d(a, b, c), active)


@wp.func
def _orient2d_cooperative_estimate(a: wp.vec2, b: wp.vec2, c: wp.vec2, active: bool):
    return _orient2d_tile_estimate(_pack_orient2d(a, b, c), active)


@_nondifferentiable
@wp.func
def _orient2d_cooperative_estimate(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, active: bool):
    return _orient2d_tile_estimate_f64(_pack_orient2d(a, b, c), active)


@_public_predicate
@wp.func
def tile_orient2d(a: Any, b: Any, c: Any, active: Any, estimate: bool = False):
    """Return tiles of the sign, estimate and validity that :func:`orient2d` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site of the triangle. Make the
            tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding each lane's second site of the triangle.
        c: Tile holding each lane's third site of the triangle.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`orient2d` returns for the lane's sites:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            signs, estimates, valid = geo.tile_orient2d(wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(lane == 0))
            sign = wp.untile(signs)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    if estimate:
        sign, value, valid = _orient2d_cooperative_estimate(wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(active))
    else:
        sign, value, valid = _orient2d_cooperative(wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(active))
    return wp.tile(sign), wp.tile(value), wp.tile(valid)


_orient3d = _make_operations("orient3d", 3, lifted=False, weighted=False)
_orient3d_f64 = _make_operations("orient3d_f64", 3, lifted=False, weighted=False, dtype=wp.float64)
_orient3d_sign, _orient3d_estimate, _orient3d_certify = _make_exponent_stage("orient3d", 3, wp.float32, _orient3d)


@wp.func
def _orient3d_certify_f64(points: wp.types.matrix((4, 3), wp.float64)):
    # The first stage of the binary64 scalar call: the certified sign with the determinant, or zero.
    determinant = _orient3d_f64.approx(points)
    return _orient3d_exponent_certificate(points[0], points[1], points[2], points[3], determinant), determinant


_orient3d_tile, _orient3d_tile_estimate = _make_tile_stage("orient3d", 3, wp.float32, _orient3d, _orient3d_certify)
_orient3d_tile_f64, _orient3d_tile_estimate_f64 = _make_tile_stage(
    "orient3d", 3, wp.float64, _orient3d_f64, _orient3d_certify_f64
)


@wp.func
def _pack_orient3d(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    return wp.matrix_from_rows(a, b, c, d)


@wp.func
def _pack_orient3d(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    return wp.matrix_from_rows(a, b, c, d)


@wp.func
def orient3d(
    a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, estimate: bool = False
) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return the exact sign of the determinant of the rows a-d, b-d and c-d.

    All sites must have the same precision (binary32 or binary64).
    The return values are nondifferentiable.

    Args:
        a: First site of the base triangle.
        b: Second site of the base triangle.
        c: Third site of the base triangle.
        d: Site tested against the plane of ``abc``.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN. On CUDA, an estimate from binary64 operands requires
            ``block_dim <= 256`` and reserves extra stack memory. See
            :ref:`geometric_predicates_gpu_resources`.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates the determinant in the
        precision of the sites. It can round to zero or overflow to infinity, so
        use ``sign`` for decisions. ``valid`` is ``False`` if any site is not
        finite. Then ``sign`` is 0 and ``estimate`` is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.orient3d, a, b, c, d, False)
        _, determinant, _ = wp.map(geo.orient3d, a, b, c, d, True)
        assert sign.numpy()[0] == -1
        assert determinant.numpy()[0] == -1.0
    """
    points = _pack_orient3d(a, b, c, d)
    if estimate:
        return _orient3d_estimate(points)
    sign, valid = _orient3d_sign(points)
    return sign, wp.float32(wp.nan), valid


@_public_predicate
@wp.func
def orient3d(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, estimate: bool = False
) -> tuple[wp.int32, wp.float64, wp.bool]:
    """Return the exact orientation sign of four finite binary64 sites.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3d)
        b = wp.vec3d(1.0, 0.0, 1.0)
        c = wp.vec3d(0.0, 1.0, 1.0)
        d = wp.vec3d(0.0, 0.0, 1.0 + 2.0**-52)
        sign, _, _ = wp.map(geo.orient3d, a, b, c, d, False)
        assert sign.numpy()[0] == -1
    """
    points = _pack_orient3d(a, b, c, d)
    determinant = _orient3d_f64.approx(points)
    certified = _orient3d_exponent_certificate(a, b, c, d, determinant)
    if estimate:
        if certified != 0:
            return certified, determinant, True
        return _orient3d_f64.estimate(points)
    if certified != 0:
        return certified, wp.float64(wp.nan), True
    sign, valid = _orient3d_f64.sign(points)
    return sign, wp.float64(wp.nan), valid


@wp.func
def orient3d_approx(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _orient3d_fast_filter(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.
    """
    return _orient3d.fast_filter(_pack_orient3d(a, b, c, d))


@_nondifferentiable
@wp.func
def _orient3d_fast_filter(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> PredicateFilterResult:
    return _orient3d_f64.fast_filter(_pack_orient3d(a, b, c, d))


@wp.func
def _orient3d_slow_expansion(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).
    """
    return _orient3d.slow(_pack_orient3d(a, b, c, d))


@_nondifferentiable
@wp.func
def _orient3d_slow_expansion(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    return _orient3d_f64.slow(_pack_orient3d(a, b, c, d))


@wp.func
def _orient3d_slow_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    return _orient3d.slow_cooperative(_pack_orient3d(a, b, c, d))


@_nondifferentiable
@wp.func
def _orient3d_slow_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    return _orient3d_f64.slow_cooperative(_pack_orient3d(a, b, c, d))


@_nondifferentiable
@wp.func
def _tile_orient3d_slow_expansion(a: Any, b: Any, c: Any, d: Any):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites. The sign follows :func:`orient3d`, including
    zero for a tie, and is nondifferentiable.

    Args:
        a: Tile holding the first site of the base triangle in every lane.
            Make the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site of the base triangle in every lane.
        c: Tile holding the third site of the base triangle in every lane.
        d: Tile holding the site tested against the plane of ``abc`` in
            every lane.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(_orient3d_slow_cooperative(wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d)))


@wp.func
def _orient3d_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, active: bool):
    return _orient3d_tile(_pack_orient3d(a, b, c, d), active)


@_nondifferentiable
@wp.func
def _orient3d_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, active: bool):
    return _orient3d_tile_f64(_pack_orient3d(a, b, c, d), active)


@wp.func
def _orient3d_cooperative_estimate(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, active: bool):
    return _orient3d_tile_estimate(_pack_orient3d(a, b, c, d), active)


@_nondifferentiable
@wp.func
def _orient3d_cooperative_estimate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, active: bool):
    return _orient3d_tile_estimate_f64(_pack_orient3d(a, b, c, d), active)


@_public_predicate
@wp.func
def tile_orient3d(a: Any, b: Any, c: Any, d: Any, active: Any, estimate: bool = False):
    """Return tiles of the sign, estimate and validity that :func:`orient3d` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site of the base triangle. Make
            the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding each lane's second site of the base triangle.
        c: Tile holding each lane's third site of the base triangle.
        d: Tile holding each lane's site tested against the plane of
            ``abc``.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`orient3d` returns for the lane's sites:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int], determinants: wp.array[float]):
            block, lane = wp.tid()
            a = wp.vec3(0.0)
            b = wp.vec3(1.0, 0.0, 0.0)
            c = wp.vec3(0.0, 1.0, 0.0)
            d = wp.vec3(0.0, 0.0, 1.0)
            signs, estimates, valid = geo.tile_orient3d(
                wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(d), wp.tile(lane == 0), estimate=True
            )
            sign = wp.untile(signs)
            determinant = wp.untile(estimates)
            if lane == 0:
                out[block] = sign
                determinants[block] = determinant

        out = wp.empty(1, dtype=int)
        determinants = wp.empty(1, dtype=float)
        wp.launch_tiled(classify, dim=1, inputs=[out, determinants], block_dim=32)
        assert out.numpy()[0] == -1
        assert determinants.numpy()[0] == -1.0
    """
    if estimate:
        sign, value, valid = _orient3d_cooperative_estimate(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d), wp.untile(active)
        )
    else:
        sign, value, valid = _orient3d_cooperative(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d), wp.untile(active)
        )
    return wp.tile(sign), wp.tile(value), wp.tile(valid)


_incircle = _make_operations("incircle", 2, lifted=True, weighted=False)
_incircle_f64 = _make_operations("incircle_f64", 2, lifted=True, weighted=False, dtype=wp.float64)
_incircle_sign, _incircle_estimate, _incircle_certify = _make_exponent_stage(
    "incircle", 2, wp.float32, _incircle, lifted=True
)

_incircle_tile, _incircle_tile_estimate = _make_tile_stage(
    "incircle", 2, wp.float32, _incircle, _incircle_certify, lifted=True
)
_incircle_tile_f64, _incircle_tile_estimate_f64 = _make_tile_stage(
    "incircle", 2, wp.float64, _incircle_f64, lifted=True
)


@wp.func
def _pack_incircle(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2):
    return wp.matrix_from_rows(a, b, c, q)


@wp.func
def _pack_incircle(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d):
    return wp.matrix_from_rows(a, b, c, q)


@wp.func
def incircle(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, estimate: bool = False
) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return the oriented circumcircle sign, positive inside for counterclockwise abc.

    All sites must have the same precision (binary32 or binary64).
    The return values are nondifferentiable.

    Args:
        a: First site on the circle.
        b: Second site on the circle.
        c: Third site on the circle.
        q: Query site tested against the circle through ``abc``.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN. On CUDA, an estimate from binary64 operands requires
            ``block_dim <= 256`` and reserves extra stack memory. See
            :ref:`geometric_predicates_gpu_resources`.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates the determinant in the
        precision of the sites. It can round to zero or overflow to infinity, so
        use ``sign`` for decisions. ``valid`` is ``False`` if any site is not
        finite. Then ``sign`` is 0 and ``estimate`` is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(0.25)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.incircle, a, b, c, q, False)
        _, determinant, _ = wp.map(geo.incircle, a, b, c, q, True)
        assert sign.numpy()[0] == 1
        assert determinant.numpy()[0] == 0.375
    """
    points = _pack_incircle(a, b, c, q)
    if estimate:
        return _incircle_estimate(points)
    sign, valid = _incircle_sign(points)
    return sign, wp.float32(wp.nan), valid


@_public_predicate
@wp.func
def incircle(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, estimate: bool = False
) -> tuple[wp.int32, wp.float64, wp.bool]:
    points = _pack_incircle(a, b, c, q)
    if estimate:
        return _incircle_f64.estimate(points)
    sign, valid = _incircle_f64.sign(points)
    return sign, wp.float64(wp.nan), valid


@wp.func
def incircle_approx(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _incircle_fast_filter(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.
    """
    return _incircle.fast_filter(_pack_incircle(a, b, c, q))


@_nondifferentiable
@wp.func
def _incircle_fast_filter(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> PredicateFilterResult:
    return _incircle_f64.fast_filter(_pack_incircle(a, b, c, q))


@wp.func
def _incircle_slow_expansion(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).
    """
    return _incircle.slow(_pack_incircle(a, b, c, q))


@_nondifferentiable
@wp.func
def _incircle_slow_expansion(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.int32:
    return _incircle_f64.slow(_pack_incircle(a, b, c, q))


@wp.func
def _incircle_slow_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2) -> wp.int32:
    return _incircle.slow_cooperative(_pack_incircle(a, b, c, q))


@_nondifferentiable
@wp.func
def _incircle_slow_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d) -> wp.int32:
    return _incircle_f64.slow_cooperative(_pack_incircle(a, b, c, q))


@_nondifferentiable
@wp.func
def _tile_incircle_slow_expansion(a: Any, b: Any, c: Any, q: Any):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites. The sign follows :func:`incircle`, including
    zero for a tie, and is nondifferentiable.

    Args:
        a: Tile holding the first site on the circle in every lane. Make the
            tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site on the circle in every lane.
        c: Tile holding the third site on the circle in every lane.
        q: Tile holding the query site in every lane.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(_incircle_slow_cooperative(wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(q)))


@wp.func
def _incircle_cooperative(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, active: bool):
    return _incircle_tile(_pack_incircle(a, b, c, q), active)


@_nondifferentiable
@wp.func
def _incircle_cooperative(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, active: bool):
    return _incircle_tile_f64(_pack_incircle(a, b, c, q), active)


@wp.func
def _incircle_cooperative_estimate(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, active: bool):
    return _incircle_tile_estimate(_pack_incircle(a, b, c, q), active)


@_nondifferentiable
@wp.func
def _incircle_cooperative_estimate(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, active: bool):
    return _incircle_tile_estimate_f64(_pack_incircle(a, b, c, q), active)


@_public_predicate
@wp.func
def tile_incircle(a: Any, b: Any, c: Any, q: Any, active: Any, estimate: bool = False):
    """Return tiles of the sign, estimate and validity that :func:`incircle` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site on the circle. Make the tiles
            with :func:`warp.tile`, with or without ``preserve_type=True``.
        b: Tile holding each lane's second site on the circle.
        c: Tile holding each lane's third site on the circle.
        q: Tile holding each lane's query site.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`incircle` returns for the lane's sites:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            q = wp.vec2(0.25)
            signs, estimates, valid = geo.tile_incircle(
                wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(q), wp.tile(lane == 0)
            )
            sign = wp.untile(signs)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    if estimate:
        sign, value, valid = _incircle_cooperative_estimate(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(q), wp.untile(active)
        )
    else:
        sign, value, valid = _incircle_cooperative(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(q), wp.untile(active)
        )
    return wp.tile(sign), wp.tile(value), wp.tile(valid)


_incircle_weighted = _make_operations("incircle_weighted", 2, lifted=True, weighted=True)
_incircle_weighted_f64 = _make_operations("incircle_weighted_f64", 2, lifted=True, weighted=True, dtype=wp.float64)
_incircle_weighted_sign, _incircle_weighted_estimate, _incircle_weighted_certify = _make_exponent_stage(
    "incircle_weighted", 2, wp.float32, _incircle_weighted, lifted=True, weighted=True
)

_incircle_weighted_tile, _incircle_weighted_tile_estimate = _make_tile_stage(
    "incircle_weighted", 2, wp.float32, _incircle_weighted, _incircle_weighted_certify, lifted=True, weighted=True
)
_incircle_weighted_tile_f64, _incircle_weighted_tile_estimate_f64 = _make_tile_stage(
    "incircle_weighted", 2, wp.float64, _incircle_weighted_f64, lifted=True, weighted=True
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
    a: wp.vec2,
    b: wp.vec2,
    c: wp.vec2,
    q: wp.vec2,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wq: wp.float32,
    estimate: bool = False,
) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return the oriented power-circle sign, positive inside for counterclockwise abc.

    All sites and squared-distance weights must have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The return values are nondifferentiable.

    Args:
        a: First site defining the power circle.
        b: Second site defining the power circle.
        c: Third site defining the power circle.
        q: Query site tested against the power circle of ``abc``.
        wa: Weight of ``a`` in squared-distance units.
        wb: Weight of ``b`` in squared-distance units.
        wc: Weight of ``c`` in squared-distance units.
        wq: Weight of ``q`` in squared-distance units.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN. On CUDA, an estimate from binary64 operands requires
            ``block_dim <= 256`` and reserves extra stack memory. See
            :ref:`geometric_predicates_gpu_resources`.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates the determinant in the
        precision of the sites. It can round to zero or overflow to infinity, so
        use ``sign`` for decisions. ``valid`` is ``False`` if any site or weight
        is not finite. Then ``sign`` is 0 and ``estimate`` is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0]], dtype=wp.vec2)
        b = wp.vec2(1.0, 0.0)
        c = wp.vec2(0.0, 1.0)
        q = wp.vec2(2.0, 0.0)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.incircle_weighted, a, b, c, q, 0.0, 0.0, 0.0, 3.0, False)
        _, determinant, _ = wp.map(geo.incircle_weighted, a, b, c, q, 0.0, 0.0, 0.0, 3.0, True)
        assert sign.numpy()[0] == 1
        assert determinant.numpy()[0] == 1.0
    """
    points = _pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq)
    if estimate:
        return _incircle_weighted_estimate(points)
    sign, valid = _incircle_weighted_sign(points)
    return sign, wp.float32(wp.nan), valid


@_public_predicate
@wp.func
def incircle_weighted(
    a: wp.vec2d,
    b: wp.vec2d,
    c: wp.vec2d,
    q: wp.vec2d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wq: wp.float64,
    estimate: bool = False,
) -> tuple[wp.int32, wp.float64, wp.bool]:
    points = _pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq)
    if estimate:
        return _incircle_weighted_f64.estimate(points)
    sign, valid = _incircle_weighted_f64.sign(points)
    return sign, wp.float64(wp.nan), valid


@wp.func
def incircle_weighted_approx(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _incircle_weighted_fast_filter(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites or weights produce ``PredicateStatus.INVALID``.
    """
    return _incircle_weighted.fast_filter(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_nondifferentiable
@wp.func
def _incircle_weighted_fast_filter(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> PredicateFilterResult:
    return _incircle_weighted_f64.fast_filter(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def _incircle_weighted_slow_expansion(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites and squared-distance weights must be finite and have the same precision (binary32 or binary64).
    """
    return _incircle_weighted.slow(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_nondifferentiable
@wp.func
def _incircle_weighted_slow_expansion(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.int32:
    return _incircle_weighted_f64.slow(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@wp.func
def _incircle_weighted_slow_cooperative(
    a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: wp.float32, wb: wp.float32, wc: wp.float32, wq: wp.float32
) -> wp.int32:
    return _incircle_weighted.slow_cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_nondifferentiable
@wp.func
def _incircle_weighted_slow_cooperative(
    a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, q: wp.vec2d, wa: wp.float64, wb: wp.float64, wc: wp.float64, wq: wp.float64
) -> wp.int32:
    return _incircle_weighted_f64.slow_cooperative(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))


@_nondifferentiable
@wp.func
def _tile_incircle_weighted_slow_expansion(a: Any, b: Any, c: Any, q: Any, wa: Any, wb: Any, wc: Any, wq: Any):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites and squared-distance weights. The sign
    follows :func:`incircle_weighted`, including zero for a tie, and is
    nondifferentiable.

    Args:
        a: Tile holding the first site defining the power circle in every
            lane. Make the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site defining the power circle in every
            lane.
        c: Tile holding the third site defining the power circle in every
            lane.
        q: Tile holding the query site in every lane.
        wa: Tile holding the weight of ``a`` in every lane, in squared-
            distance units.
        wb: Tile holding the weight of ``b`` in every lane, in squared-
            distance units.
        wc: Tile holding the weight of ``c`` in every lane, in squared-
            distance units.
        wq: Tile holding the weight of ``q`` in every lane, in squared-
            distance units.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(
        _incircle_weighted_slow_cooperative(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wq),
        )
    )


@wp.func
def _incircle_weighted_cooperative(
    a: wp.vec2,
    b: wp.vec2,
    c: wp.vec2,
    q: wp.vec2,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wq: wp.float32,
    active: bool,
):
    return _incircle_weighted_tile(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


@_nondifferentiable
@wp.func
def _incircle_weighted_cooperative(
    a: wp.vec2d,
    b: wp.vec2d,
    c: wp.vec2d,
    q: wp.vec2d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wq: wp.float64,
    active: bool,
):
    return _incircle_weighted_tile_f64(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


@wp.func
def _incircle_weighted_cooperative_estimate(
    a: wp.vec2,
    b: wp.vec2,
    c: wp.vec2,
    q: wp.vec2,
    wa: wp.float32,
    wb: wp.float32,
    wc: wp.float32,
    wq: wp.float32,
    active: bool,
):
    return _incircle_weighted_tile_estimate(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


@_nondifferentiable
@wp.func
def _incircle_weighted_cooperative_estimate(
    a: wp.vec2d,
    b: wp.vec2d,
    c: wp.vec2d,
    q: wp.vec2d,
    wa: wp.float64,
    wb: wp.float64,
    wc: wp.float64,
    wq: wp.float64,
    active: bool,
):
    return _incircle_weighted_tile_estimate_f64(_pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq), active)


@_public_predicate
@wp.func
def tile_incircle_weighted(
    a: Any, b: Any, c: Any, q: Any, wa: Any, wb: Any, wc: Any, wq: Any, active: Any, estimate: bool = False
):
    """Return tiles of the sign, estimate and validity that :func:`incircle_weighted` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites and squared-distance weights must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site defining the power circle.
            Make the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding each lane's second site defining the power circle.
        c: Tile holding each lane's third site defining the power circle.
        q: Tile holding each lane's query site.
        wa: Tile holding each lane's weight of ``a`` in squared-distance
            units.
        wb: Tile holding each lane's weight of ``b`` in squared-distance
            units.
        wc: Tile holding each lane's weight of ``c`` in squared-distance
            units.
        wq: Tile holding each lane's weight of ``q`` in squared-distance
            units.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`incircle_weighted` returns for the lane's sites and squared-distance weights:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

    .. testcode::

        import warp.geometry as geo

        @wp.kernel
        def classify(out: wp.array[int]):
            block, lane = wp.tid()
            a = wp.vec2(0.0)
            b = wp.vec2(1.0, 0.0)
            c = wp.vec2(0.0, 1.0)
            q = wp.vec2(0.25)
            zero = wp.tile(0.0)
            signs, estimates, valid = geo.tile_incircle_weighted(
                wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(q), zero, zero, zero, zero, wp.tile(lane == 0)
            )
            sign = wp.untile(signs)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == 1
    """
    if estimate:
        sign, value, valid = _incircle_weighted_cooperative_estimate(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wq),
            wp.untile(active),
        )
    else:
        sign, value, valid = _incircle_weighted_cooperative(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wq),
            wp.untile(active),
        )
    return wp.tile(sign), wp.tile(value), wp.tile(valid)


_insphere = _make_operations("insphere", 3, lifted=True, weighted=False)
_insphere_f64 = _make_operations("insphere_f64", 3, lifted=True, weighted=False, dtype=wp.float64)

_insphere_tile, _insphere_tile_estimate = _make_tile_stage("insphere", 3, wp.float32, _insphere, lifted=True)
_insphere_tile_f64, _insphere_tile_estimate_f64 = _make_tile_stage(
    "insphere", 3, wp.float64, _insphere_f64, lifted=True
)


@wp.func
def _pack_insphere(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3):
    return wp.matrix_from_rows(a, b, c, d, q)


@wp.func
def _pack_insphere(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d):
    return wp.matrix_from_rows(a, b, c, d, q)


@wp.func
def insphere(
    a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3, estimate: bool = False
) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return the oriented circumsphere sign, positive inside for positive orient3d(a, b, c, d).

    All sites must have the same precision (binary32 or binary64).
    The return values are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    Args:
        a: First site on the sphere.
        b: Second site on the sphere.
        c: Third site on the sphere.
        d: Fourth site on the sphere.
        q: Query site tested against the sphere through ``abcd``.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates the determinant in the
        precision of the sites. It can round to zero or overflow to infinity, so
        use ``sign`` for decisions. ``valid`` is ``False`` if any site is not
        finite. Then ``sign`` is 0 and ``estimate`` is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(0.25)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.insphere, a, b, c, d, q, False)
        _, determinant, _ = wp.map(geo.insphere, a, b, c, d, q, True)
        assert sign.numpy()[0] == -1
        assert determinant.numpy()[0] == -0.5625
    """
    points = _pack_insphere(a, b, c, d, q)
    if estimate:
        return _insphere.estimate(points)
    sign, valid = _insphere.sign(points)
    return sign, wp.float32(wp.nan), valid


@_public_predicate
@wp.func
def insphere(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d, estimate: bool = False
) -> tuple[wp.int32, wp.float64, wp.bool]:
    points = _pack_insphere(a, b, c, d, q)
    if estimate:
        return _insphere_f64.estimate(points)
    sign, valid = _insphere_f64.sign(points)
    return sign, wp.float64(wp.nan), valid


@wp.func
def insphere_approx(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.float32:
    """Return an approximate signed determinant in input precision. Its sign can be wrong near a tie.

    All sites must be finite and have the same precision (binary32 or binary64).
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _insphere_fast_filter(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> PredicateFilterResult:
    """Return a certified sign, an uncertain status requesting expansion, or an invalid-input status.

    Both binary32 and binary64 operands are supported. Nonfinite sites produce ``PredicateStatus.INVALID``.
    """
    return _insphere.fast_filter(_pack_insphere(a, b, c, d, q))


@_nondifferentiable
@wp.func
def _insphere_fast_filter(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> PredicateFilterResult:
    return _insphere_f64.fast_filter(_pack_insphere(a, b, c, d, q))


@wp.func
def _insphere_slow_expansion(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.int32:
    """Evaluate the radix expansion directly and return its exact sign, including zero.

    All sites must be finite and have the same precision (binary32 or binary64).

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.
    """
    return _insphere.slow(_pack_insphere(a, b, c, d, q))


@_nondifferentiable
@wp.func
def _insphere_slow_expansion(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.int32:
    return _insphere_f64.slow(_pack_insphere(a, b, c, d, q))


@wp.func
def _insphere_slow_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3) -> wp.int32:
    return _insphere.slow_cooperative(_pack_insphere(a, b, c, d, q))


@_nondifferentiable
@wp.func
def _insphere_slow_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d) -> wp.int32:
    return _insphere_f64.slow_cooperative(_pack_insphere(a, b, c, d, q))


@_nondifferentiable
@wp.func
def _tile_insphere_slow_expansion(a: Any, b: Any, c: Any, d: Any, q: Any):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites. The sign follows :func:`insphere`, including
    zero for a tie, and is nondifferentiable.

    Args:
        a: Tile holding the first site on the sphere in every lane. Make the
            tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site on the sphere in every lane.
        c: Tile holding the third site on the sphere in every lane.
        d: Tile holding the fourth site on the sphere in every lane.
        q: Tile holding the query site in every lane.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(_insphere_slow_cooperative(wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d), wp.untile(q)))


@wp.func
def _insphere_cooperative(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3, active: bool):
    return _insphere_tile(_pack_insphere(a, b, c, d, q), active)


@_nondifferentiable
@wp.func
def _insphere_cooperative(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d, active: bool):
    return _insphere_tile_f64(_pack_insphere(a, b, c, d, q), active)


@wp.func
def _insphere_cooperative_estimate(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, q: wp.vec3, active: bool):
    return _insphere_tile_estimate(_pack_insphere(a, b, c, d, q), active)


@_nondifferentiable
@wp.func
def _insphere_cooperative_estimate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, q: wp.vec3d, active: bool):
    return _insphere_tile_estimate_f64(_pack_insphere(a, b, c, d, q), active)


@_public_predicate
@wp.func
def tile_insphere(a: Any, b: Any, c: Any, d: Any, q: Any, active: Any, estimate: bool = False):
    """Return tiles of the sign, estimate and validity that :func:`insphere` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site on the sphere. Make the tiles
            with :func:`warp.tile`, with or without ``preserve_type=True``.
        b: Tile holding each lane's second site on the sphere.
        c: Tile holding each lane's third site on the sphere.
        d: Tile holding each lane's fourth site on the sphere.
        q: Tile holding each lane's query site.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`insphere` returns for the lane's sites:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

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
            signs, estimates, valid = geo.tile_insphere(
                wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(d), wp.tile(q), wp.tile(lane == 0)
            )
            sign = wp.untile(signs)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == -1
    """
    if estimate:
        sign, value, valid = _insphere_cooperative_estimate(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d), wp.untile(q), wp.untile(active)
        )
    else:
        sign, value, valid = _insphere_cooperative(
            wp.untile(a), wp.untile(b), wp.untile(c), wp.untile(d), wp.untile(q), wp.untile(active)
        )
    return wp.tile(sign), wp.tile(value), wp.tile(valid)


_insphere_weighted = _make_operations("insphere_weighted", 3, lifted=True, weighted=True)
_insphere_weighted_f64 = _make_operations("insphere_weighted_f64", 3, lifted=True, weighted=True, dtype=wp.float64)

_insphere_weighted_tile, _insphere_weighted_tile_estimate = _make_tile_stage(
    "insphere_weighted", 3, wp.float32, _insphere_weighted, lifted=True, weighted=True
)
_insphere_weighted_tile_f64, _insphere_weighted_tile_estimate_f64 = _make_tile_stage(
    "insphere_weighted", 3, wp.float64, _insphere_weighted_f64, lifted=True, weighted=True
)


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
    estimate: bool = False,
) -> tuple[wp.int32, wp.float32, wp.bool]:
    """Return the oriented power-sphere sign, positive inside for positive orient3d(a, b, c, d).

    All sites and squared-distance weights must have the same precision (binary32 or binary64).
    A positive query weight lowers its power distance.
    The return values are nondifferentiable.

    On CUDA, binary64 operands require ``block_dim <= 256`` and reserve extra
    stack memory. See :ref:`geometric_predicates_gpu_resources`.

    Args:
        a: First site defining the power sphere.
        b: Second site defining the power sphere.
        c: Third site defining the power sphere.
        d: Fourth site defining the power sphere.
        q: Query site tested against the power sphere of ``abcd``.
        wa: Weight of ``a`` in squared-distance units.
        wb: Weight of ``b`` in squared-distance units.
        wc: Weight of ``c`` in squared-distance units.
        wd: Weight of ``d`` in squared-distance units.
        wq: Weight of ``q`` in squared-distance units.
        estimate: If ``True``, also compute the estimate. Otherwise the estimate
            is NaN.

    Returns:
        A tuple ``(sign, estimate, valid)``. ``sign`` is the exact sign as an
        ``int32``: -1, 0 or +1. ``estimate`` approximates the determinant in the
        precision of the sites. It can round to zero or overflow to infinity, so
        use ``sign`` for decisions. ``valid`` is ``False`` if any site or weight
        is not finite. Then ``sign`` is 0 and ``estimate`` is NaN.

    .. testcode::

        import warp.geometry as geo

        a = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        b = wp.vec3(1.0, 0.0, 0.0)
        c = wp.vec3(0.0, 1.0, 0.0)
        d = wp.vec3(0.0, 0.0, 1.0)
        q = wp.vec3(2.0, 0.0, 0.0)
        # wp.map() needs every argument, including the flag.
        sign, _, _ = wp.map(geo.insphere_weighted, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 3.0, False)
        _, determinant, _ = wp.map(geo.insphere_weighted, a, b, c, d, q, 0.0, 0.0, 0.0, 0.0, 3.0, True)
        assert sign.numpy()[0] == -1
        assert determinant.numpy()[0] == -1.0
    """
    points = _pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq)
    if estimate:
        return _insphere_weighted.estimate(points)
    sign, valid = _insphere_weighted.sign(points)
    return sign, wp.float32(wp.nan), valid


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
    estimate: bool = False,
) -> tuple[wp.int32, wp.float64, wp.bool]:
    points = _pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq)
    if estimate:
        return _insphere_weighted_f64.estimate(points)
    sign, valid = _insphere_weighted_f64.sign(points)
    return sign, wp.float64(wp.nan), valid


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
    An intermediate product can overflow or underflow, so the result can be infinite or zero for finite
    inputs whose determinant is representable. The estimate of the base call is not affected.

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
def _insphere_weighted_fast_filter(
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
    """
    return _insphere_weighted.fast_filter(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_nondifferentiable
@wp.func
def _insphere_weighted_fast_filter(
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
def _insphere_weighted_slow_expansion(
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
    """
    return _insphere_weighted.slow(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_nondifferentiable
@wp.func
def _insphere_weighted_slow_expansion(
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
def _insphere_weighted_slow_cooperative(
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
    return _insphere_weighted.slow_cooperative(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq))


@_nondifferentiable
@wp.func
def _insphere_weighted_slow_cooperative(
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


@_nondifferentiable
@wp.func
def _tile_insphere_weighted_slow_expansion(
    a: Any, b: Any, c: Any, d: Any, q: Any, wa: Any, wb: Any, wc: Any, wd: Any, wq: Any
):
    """Expand one determinant per tiled block and return a tile with its exact sign in every lane.

    Every lane of the block must reach the call with the same finite
    binary32 or binary64 sites and squared-distance weights. The sign
    follows :func:`insphere_weighted`, including zero for a tie, and is
    nondifferentiable.

    Args:
        a: Tile holding the first site defining the power sphere in every
            lane. Make the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding the second site defining the power sphere in every
            lane.
        c: Tile holding the third site defining the power sphere in every
            lane.
        d: Tile holding the fourth site defining the power sphere in every
            lane.
        q: Tile holding the query site in every lane.
        wa: Tile holding the weight of ``a`` in every lane, in squared-
            distance units.
        wb: Tile holding the weight of ``b`` in every lane, in squared-
            distance units.
        wc: Tile holding the weight of ``c`` in every lane, in squared-
            distance units.
        wd: Tile holding the weight of ``d`` in every lane, in squared-
            distance units.
        wq: Tile holding the weight of ``q`` in every lane, in squared-
            distance units.

    Returns:
        A tile of ``int32`` values that holds the sign in every lane.
    """
    return wp.tile(
        _insphere_weighted_slow_cooperative(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(d),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wd),
            wp.untile(wq),
        )
    )


@wp.func
def _insphere_weighted_cooperative(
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
):
    return _insphere_weighted_tile(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)


@_nondifferentiable
@wp.func
def _insphere_weighted_cooperative(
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
):
    return _insphere_weighted_tile_f64(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)


@wp.func
def _insphere_weighted_cooperative_estimate(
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
):
    return _insphere_weighted_tile_estimate(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)


@_nondifferentiable
@wp.func
def _insphere_weighted_cooperative_estimate(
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
):
    return _insphere_weighted_tile_estimate_f64(_pack_insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq), active)


@_public_predicate
@wp.func
def tile_insphere_weighted(
    a: Any,
    b: Any,
    c: Any,
    d: Any,
    q: Any,
    wa: Any,
    wb: Any,
    wc: Any,
    wd: Any,
    wq: Any,
    active: Any,
    estimate: bool = False,
):
    """Return tiles of the sign, estimate and validity that :func:`insphere_weighted` gives each lane.

    Every lane of a tiled block must reach the call, including inactive
    padding lanes. The lanes share the work of each query that needs the
    exact expansion. All sites and squared-distance weights must have the same precision
    (binary32 or binary64). The return values are nondifferentiable.

    The call does not compile for a CUDA device while ``wp.config.llvm_cuda``
    is enabled.

    Args:
        a: Tile holding each lane's first site defining the power sphere.
            Make the tiles with :func:`warp.tile`, with or without
            ``preserve_type=True``.
        b: Tile holding each lane's second site defining the power sphere.
        c: Tile holding each lane's third site defining the power sphere.
        d: Tile holding each lane's fourth site defining the power sphere.
        q: Tile holding each lane's query site.
        wa: Tile holding each lane's weight of ``a`` in squared-distance
            units.
        wb: Tile holding each lane's weight of ``b`` in squared-distance
            units.
        wc: Tile holding each lane's weight of ``c`` in squared-distance
            units.
        wd: Tile holding each lane's weight of ``d`` in squared-distance
            units.
        wq: Tile holding each lane's weight of ``q`` in squared-distance
            units.
        active: Tile of ``bool`` values. A lane that passes ``False`` adds no
            work and gets a zero sign, a NaN estimate and ``True``.
        estimate: If ``True``, also compute the estimates. Otherwise they are
            NaN. Pass a constant, so that a kernel that only reads the signs
            compiles without the estimate code.

    Returns:
        A tuple of three tiles ``(signs, estimates, valid)`` with one entry per
        lane. They hold what :func:`insphere_weighted` returns for the lane's sites and squared-distance weights:
        the exact sign as an ``int32``, the estimate in their precision, and
        ``False`` where one of them is not finite. :func:`warp.untile` gives
        each lane its own values.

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
            zero = wp.tile(0.0)
            signs, estimates, valid = geo.tile_insphere_weighted(
                wp.tile(a), wp.tile(b), wp.tile(c), wp.tile(d), wp.tile(q), zero, zero, zero, zero, zero, wp.tile(lane == 0)
            )
            sign = wp.untile(signs)
            if lane == 0:
                out[block] = sign

        out = wp.empty(1, dtype=int)
        wp.launch_tiled(classify, dim=1, inputs=[out], block_dim=32)
        assert out.numpy()[0] == -1
    """
    if estimate:
        sign, value, valid = _insphere_weighted_cooperative_estimate(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(d),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wd),
            wp.untile(wq),
            wp.untile(active),
        )
    else:
        sign, value, valid = _insphere_weighted_cooperative(
            wp.untile(a),
            wp.untile(b),
            wp.untile(c),
            wp.untile(d),
            wp.untile(q),
            wp.untile(wa),
            wp.untile(wb),
            wp.untile(wc),
            wp.untile(wd),
            wp.untile(wq),
            wp.untile(active),
        )
    return wp.tile(sign), wp.tile(value), wp.tile(valid)

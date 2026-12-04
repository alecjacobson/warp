# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare Warp and Warpower on the same FP32 inputs with Warpower's required compiler options.

Put the Warpower checkout on PYTHONPATH. Optionally pass its historical
warpower/_predicates.py as --expansion to include the fixed-capacity expansion.
"""

import argparse
import importlib.util
import json
import math
import sys
from functools import partial

import numpy as np

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import inputs, make_kernels, time_operations, verify_signs


def comparison_kernel(name, sites_type, weights_type, mode, implementation):
    from warpower import _analytic_predicates as analytic  # noqa: PLC0415
    from warpower import _bounded_predicates as bounded  # noqa: PLC0415
    from warpower import _filtered_predicates as filtered  # noqa: PLC0415

    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": False, "fuse_fp": False})
    def evaluate(sites: wp.array[sites_type], weights: wp.array[weights_type], out: wp.array[int]):
        i = wp.tid()
        p = sites[i]
        if wp.static(name == "orient2d"):
            # Warpower's triangle contact projects onto XY and supplies a unit-height fourth site.
            r = implementation.orient3d(
                wp.vec3(p[0, 0], p[0, 1], 0.0),
                wp.vec3(p[1, 0], p[1, 1], 0.0),
                wp.vec3(p[2, 0], p[2, 1], 0.0),
                wp.vec3(0.0, 0.0, 1.0),
            )
        elif wp.static(name == "orient3d"):
            r = implementation.orient3d(*p)
        elif wp.static(name == "insphere_weighted"):
            w = weights[i]
            r = implementation.power_sphere(*p, *w)
        elif wp.static(mode in ("bounded", "bounded_interval", "analytic")):
            # Keep exact zero geometric. Warpower's symbolic continuation is
            # specific to its Delaunay caller.
            if wp.static(mode == "analytic"):
                ball = analytic.sphere_filter(*p)
            else:
                ball = bounded.sphere_filter(*p)
            if analytic.strict(ball):
                r = filtered.predicate(ball)
            elif wp.static(mode == "bounded"):
                backup = analytic.sphere_filter(*p)
                if analytic.strict(backup):
                    r = filtered.predicate(backup)
                else:
                    r = filtered.insphere(*p)
            else:
                r = filtered.insphere(*p)
        else:
            r = implementation.insphere(*p)
        polarity = wp.static(1 if name == "orient2d" else -1)
        out[i] = wp.where(r.valid != 0, polarity * r.sign, 2)

    return evaluate


def relation_kernel(mode):
    from warpower import _query_predicates as queries  # noqa: PLC0415

    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": False, "fuse_fp": False})
    def classify(
        points: wp.array[wp.vec3], weights: wp.array[float], query_ids: wp.array[wp.vec4i], out: wp.array[int]
    ):
        if wp.static(mode == "cooperative"):
            block, lane = wp.tid()
            i = block * wp.block_dim() + lane
        else:
            i = wp.tid()
        active = i < out.shape[0]
        row = wp.min(i, out.shape[0] - 1)
        base = 5 * row
        ids = query_ids[row]
        lo, hi = wp.vec3(0.0), wp.vec3(1.0)
        if wp.static(mode == "warpower"):
            out[i] = queries.relation(points, weights, lo, hi, base, ids)
        else:
            original = active and ids[0] >= 0 and ids[1] >= 0 and ids[2] >= 0
            safe = wp.where(original, ids, wp.vec4i(base))
            a, b, c, d, q = points[base], points[safe[0]], points[safe[1]], points[safe[2]], points[safe[3]]
            wa, wb, wc, wd, wq = weights[base], weights[safe[0]], weights[safe[1]], weights[safe[2]], weights[safe[3]]
            valid = (
                original
                and wp.isfinite(a)
                and wp.isfinite(b)
                and wp.isfinite(c)
                and wp.isfinite(d)
                and wp.isfinite(q)
                and wp.isfinite(wa)
                and wp.isfinite(wb)
                and wp.isfinite(wc)
                and wp.isfinite(wd)
                and wp.isfinite(wq)
            )
            side, power = int(0), int(0)
            if wp.static(mode == "cooperative"):
                side = geo.orient3d_cooperative(a, b, c, d, valid)
                power = geo.insphere_weighted_cooperative(a, b, c, d, q, wa, wb, wc, wd, wq, valid)
            elif valid:
                side = geo.orient3d(a, b, c, d)
                power = geo.insphere_weighted(a, b, c, d, q, wa, wb, wc, wd, wq)
            if active:
                if original:
                    out[i] = wp.where(side == 0, -1, int(side * power > 0))
                else:
                    out[i] = queries.relation(points, weights, lo, hi, base, ids)

    return classify


def benchmark_relation(n, hard, shape, device, repeats, verify):
    points, weights = inputs("insphere_weighted", n, hard, shape=shape)
    indices = (5 * np.arange(n)[:, None] + np.arange(1, 5)).astype(np.int32)
    ids = wp.array(indices, dtype=wp.vec4i, device=device)
    out = wp.empty(n, dtype=int, device=device)
    arrays = [
        wp.array(points.reshape(-1, 3), dtype=wp.vec3, device=device),
        wp.array(weights.ravel(), dtype=float, device=device),
        ids,
        out,
    ]
    width = 32 if device.is_cuda else 1
    ops = {}
    for mode in ("warpower", "scalar", "cooperative"):
        kernel = relation_kernel(mode)
        if mode == "cooperative":
            ops[mode] = partial(
                wp.launch_tiled, kernel, dim=math.ceil(n / width), block_dim=width, inputs=arrays, device=device
            )
        else:
            ops[mode] = partial(wp.launch, kernel, dim=n, inputs=arrays, device=device)
    # Check lanes that take the original mixed halfspace branch, then time
    # the all-site distribution. Both runs retain the same containing kernel.
    mixed = indices.copy()
    mixed[::5, 0] = -1
    for queries in (mixed, indices):
        ids.assign(queries)
        for mode, run in ops.items():
            run()
            if mode == "warpower":
                expected = out.numpy()
            else:
                np.testing.assert_array_equal(out.numpy(), expected)
    if verify:
        from warp.tests.geometry._predicate_reference import rational_determinant  # noqa: PLC0415

        for i, (sites, powers) in enumerate(zip(points, weights, strict=True)):
            orient = rational_determinant(sites[:-1], powers[:-1], False)
            sphere = rational_determinant(sites, powers, True)
            answer = -1 if orient == 0 else int(orient * sphere > 0)
            if expected[i] != answer:
                raise AssertionError(f"Original-site clipping query {i}: expected {answer}, got {expected[i]}")
    ms, ratios = time_operations(ops, "warpower", device, repeats)
    print(
        json.dumps(
            {
                "caller": "relation",
                "shape": shape,
                "calls": n,
                "injected": hard,
                "ms": ms,
                "warpower_over_variant": ratios,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", help="Path to the historical determinant implementation")
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--hard", type=float, default=0.01)
    parser.add_argument("--shape", choices=("rotated", "residual", "box"), default="rotated")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--verify", action="store_true", help="Check every Warp result against a rational determinant.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--relation", action="store_true", help="Time the containing original-site clipping query instead."
    )
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 2 or not 0 <= args.hard <= 1:
        parser.error("Require a positive count, two or more repeats and a hard fraction in [0, 1].")

    device = wp.get_device(args.device)
    if args.relation:
        benchmark_relation(args.count, args.hard, args.shape, device, args.repeats, args.verify)
        return

    from warpower import _bounded_predicates as bounded  # noqa: PLC0415
    from warpower import _filtered_predicates as filtered  # noqa: PLC0415

    implementations = {"interval_integer": filtered, "bounded": bounded}
    if args.expansion:
        spec = importlib.util.spec_from_file_location("warpower_historical_predicates", args.expansion)
        expansion = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = expansion
        spec.loader.exec_module(expansion)
        implementations["expansion"] = expansion

    for name in ("orient2d", "orient3d", "insphere", "insphere_weighted"):
        sites_type, weights_type, scalar, *_ = make_kernels(name)
        points, weights = inputs(name, args.count, args.hard, shape=args.shape)
        operands = [
            wp.array(points, dtype=sites_type, device=device),
            wp.array(weights, dtype=weights_type, device=device),
        ]
        result = wp.empty(args.count, dtype=int, device=device)
        kernels = {"warp": scalar}
        for mode, impl in implementations.items():
            if mode == "bounded" and name not in ("orient3d", "insphere"):
                continue
            kernels[mode] = comparison_kernel(name, sites_type, weights_type, mode, impl)
        if name == "insphere":
            for mode in ("bounded_interval", "analytic"):
                kernels[mode] = comparison_kernel(name, sites_type, weights_type, mode, filtered)
        ops = {}
        failures = {}
        for label, kernel in kernels.items():
            run = partial(wp.launch, kernel, dim=args.count, inputs=operands, outputs=[result], device=device)
            run()
            observed = result.numpy()
            if label == "warp":
                expected = observed
                if args.verify:
                    verify_signs(name, points, weights, expected)
            bad = np.flatnonzero(observed != expected)
            if len(bad):
                i = bad[0]
                failures[label] = {
                    "count": len(bad),
                    "points_bits": points[i].view(np.uint32).tolist(),
                    "weights_bits": weights[i].view(np.uint32).tolist(),
                    "warp": int(expected[i]),
                    "observed": int(observed[i]),
                }
            else:
                ops[label] = run
        ms, intervals = time_operations(ops, "warp", device, args.repeats)
        print(
            json.dumps(
                {
                    "predicate": name,
                    "calls": args.count,
                    "injected": args.hard,
                    "shape": args.shape,
                    "ms": ms,
                    "warp_over_alternative": intervals,
                    "failures": failures,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

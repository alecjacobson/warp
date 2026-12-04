# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare Warp and Warpower on the same FP32 inputs with Warpower's required compiler options.

Put the Warpower checkout on PYTHONPATH. Optionally pass its historical
warpower/_predicates.py as --expansion to include the fixed-capacity expansion.
"""

import argparse
import importlib.util
import json
import sys
from functools import partial

import numpy as np

import warp as wp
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", help="Path to the historical determinant implementation")
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--hard", type=float, default=0.01)
    parser.add_argument("--shape", choices=("rotated", "residual", "box"), default="rotated")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--verify", action="store_true", help="Check every Warp result against a rational determinant.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 2 or not 0 <= args.hard <= 1:
        parser.error("Require a positive count, two or more repeats and a hard fraction in [0, 1].")

    from warpower import _bounded_predicates as bounded  # noqa: PLC0415
    from warpower import _filtered_predicates as filtered  # noqa: PLC0415

    implementations = {"interval_integer": filtered, "bounded": bounded}
    if args.expansion:
        spec = importlib.util.spec_from_file_location("warpower_historical_predicates", args.expansion)
        expansion = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = expansion
        spec.loader.exec_module(expansion)
        implementations["expansion"] = expansion

    device = wp.get_device(args.device)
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

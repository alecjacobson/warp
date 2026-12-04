# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare exact scalar, two-pass and block-cooperative Warp predicates on identical FP32 sites.

Run with ``uv run -m tools.experiments.benchmark_predicates --help``.
Rates include filtering, retry queue reset, scatter and launch overhead.
"""

import argparse
import itertools
import json
import math
import statistics
import time

import numpy as np

import warp as wp
import warp.geometry as geo

FAMILIES = {
    "orient2d": (3, 2),
    "incircle": (4, 2),
    "incircle_weighted": (4, 2),
    "orient3d": (4, 3),
    "insphere": (5, 3),
    "insphere_weighted": (5, 3),
}


def make_kernels(name):
    rows, dim = FAMILIES[name]
    Sites = wp.types.matrix((rows, dim), wp.float32)
    Weights = wp.types.vector(rows, wp.float32)
    weighted = name.endswith("_weighted")
    exact = getattr(geo, name)
    cooperative = getattr(geo, name + "_cooperative")
    fast = getattr(geo, name + "_fast_filter")
    slow = getattr(geo, name + "_slow_expansion")

    @wp.kernel(module="unique", enable_backward=False)
    def scalar(sites: wp.array[Sites], weights: wp.array[Weights], out: wp.array[int]):
        i = wp.tid()
        p = sites[i]
        if wp.static(weighted):
            w = weights[i]
            out[i] = exact(*p, *w)
        else:
            out[i] = exact(*p)

    @wp.kernel(module="unique", enable_backward=False)
    def fused(sites: wp.array[Sites], weights: wp.array[Weights], out: wp.array[int]):
        block, lane = wp.tid()
        i = block * wp.block_dim() + lane
        active = i < sites.shape[0]
        p = sites[wp.min(i, sites.shape[0] - 1)]
        if wp.static(weighted):
            w = weights[wp.min(i, sites.shape[0] - 1)]
            sign = cooperative(*p, *w, active)
        else:
            sign = cooperative(*p, active)
        if active:
            out[i] = sign

    @wp.kernel(module="unique", enable_backward=False)
    def enqueue(
        sites: wp.array[Sites],
        weights: wp.array[Weights],
        out: wp.array[int],
        queue: wp.array[int],
        count: wp.array[int],
    ):
        i = wp.tid()
        p = sites[i]
        if wp.static(weighted):
            w = weights[i]
            f = fast(*p, *w)
        else:
            f = fast(*p)
        if f.status == geo.PredicateStatus.UNCERTAIN:
            queue[wp.atomic_add(count, 0, 1)] = i
        else:
            out[i] = f.sign

    @wp.kernel(module="unique", enable_backward=False)
    def retry(
        sites: wp.array[Sites],
        weights: wp.array[Weights],
        out: wp.array[int],
        queue: wp.array[int],
        count: wp.array[int],
    ):
        j = wp.tid()
        if j < count[0]:
            i = queue[j]
            p = sites[i]
            if wp.static(weighted):
                w = weights[i]
                out[i] = slow(*p, *w)
            else:
                out[i] = slow(*p)

    return Sites, Weights, scalar, fused, enqueue, retry


def inputs(name, n, hard, clustered=False, shape="rotated"):
    rows, dim = FAMILIES[name]
    rng = np.random.default_rng(706)
    points = rng.normal(size=(n, rows, dim)).astype(np.float32)
    weights = np.zeros((n, rows), dtype=np.float32)
    if name.endswith("_weighted"):
        weights[:] = rng.normal(size=(n, rows))
    chosen = np.arange(round(n * hard))
    if not clustered:
        chosen = rng.permutation(n)[: len(chosen)]
    if shape == "residual":
        if name.startswith("orient"):
            geometry = [[1, 1], [2, 2], [0, 0]] if dim == 2 else [[1, 1, 1], [2, 2, 3], [3, 3, 4], [0, 0, 0]]
        else:
            ring = np.array(
                [(3, 4), (-4, 3), (-3, -4), (4, -3)]
                if dim == 2
                else [(1, 2, 3), (-2, 3, 1), (3, -1, 2), (-3, -2, -1), (2, -3, -1)]
            )
            geometry = ring - ring[-1]
        points[chosen] = geometry
        points[chosen, -1, 0] = np.where(np.arange(len(chosen)) % 2, -1, 1) * np.float64(2.0**-149)
        weights[chosen] = weights[chosen, :1]
    elif name.startswith("orient"):
        points[chosen, :, -1] = points[chosen, :, 0]
    elif shape == "rotated":
        # Integer sites on a common circle/sphere, scaled by exact powers
        # of two and translated in lattice coordinates to preserve the tie.
        shell = (
            [(3, 4), (-4, 3), (-3, -4), (4, -3)]
            if dim == 2
            else [(1, 2, 3), (-2, 3, 1), (3, -1, 2), (-3, -2, -1), (2, -3, -1)]
        )
        origin = rng.integers(-32, 33, size=(len(chosen), 1, dim))
        points[chosen] = np.ldexp(origin + shell, rng.integers(-20, 21, size=(len(chosen), 1, 1)))
        weights[chosen] = weights[chosen, :1]
    else:
        corners = np.array(list(itertools.product((0, 1), repeat=dim)), dtype=np.float32)
        ids = [0, 1, 2, 3] if dim == 2 else [0, 1, 2, 4, 7]
        # Axis-aligned rectangles/boxes have exactly cocircular/cospherical
        # corners. The per-axis endpoint values are original FP32 operands.
        lo, hi = points[chosen, 0].copy(), points[chosen, 1].copy()
        points[chosen] = np.where(corners[ids], hi[:, None], lo[:, None])
        weights[chosen] = weights[chosen, :1]
    return points, weights


def verify_signs(name, points, weights, observed):
    from warp.tests.geometry._predicate_reference import rational_determinant  # noqa: PLC0415

    lifted = not name.startswith("orient")
    for i, (sites, powers) in enumerate(zip(points, weights, strict=True)):
        det = rational_determinant(sites, powers, lifted)
        expected = (det > 0) - (det < 0)
        if observed[i] != expected:
            raise AssertionError(
                f"{name} row {i}: expected {expected}, got {observed[i]}, "
                f"coordinate bits {sites.view(np.uint32).tolist()}, weight bits {powers.view(np.uint32).tolist()}"
            )


def time_operations(ops, baseline, device, repeats):
    timings = {key: [] for key in ops}
    for repetition in range(repeats):
        order = list(ops) if repetition % 2 == 0 else list(reversed(ops))
        for key in order:
            start = time.perf_counter_ns()
            ops[key]()
            wp.synchronize_device(device)
            timings[key].append((time.perf_counter_ns() - start) / 1e6)
    rng = np.random.default_rng(706)
    idx = rng.integers(repeats, size=(2000, repeats))

    def paired(key):
        ratio = np.asarray(timings[baseline]) / timings[key]
        low, high = np.percentile(np.median(ratio[idx], axis=1), (2.5, 97.5))
        return {"median": float(np.median(ratio)), "ci95": [float(low), float(high)]}

    return (
        {key: statistics.median(samples) for key, samples in timings.items()},
        {key: paired(key) for key in ops if key != baseline},
    )


def benchmark(name, kernels, n, hard, clustered, device, repeats, graph, shape, block_dim, verify):
    Sites, Weights, scalar, fused, enqueue, retry = kernels
    points, weights = inputs(name, n, hard, clustered, shape)
    sites, w = wp.array(points, dtype=Sites, device=device), wp.array(weights, dtype=Weights, device=device)
    out = wp.empty(n, dtype=int, device=device)
    queue, count = wp.empty_like(out), wp.empty(1, dtype=int, device=device)
    width = block_dim if device.is_cuda else 1

    def split():
        count.zero_()
        wp.launch(enqueue, dim=n, inputs=[sites, w, out, queue, count], device=device)
        wp.launch(retry, dim=n, inputs=[sites, w, out, queue, count], device=device)

    ops = {
        "scalar": lambda: wp.launch(scalar, dim=n, inputs=[sites, w, out], device=device),
        "cooperative": lambda: wp.launch_tiled(
            fused, dim=math.ceil(n / width), block_dim=width, inputs=[sites, w, out], device=device
        ),
        "split": split,
    }
    expected = None
    for key, op in ops.items():
        op()
        if expected is None:
            expected = out.numpy()
            if verify:
                verify_signs(name, points, weights, expected)
        else:
            np.testing.assert_array_equal(out.numpy(), expected)
        if graph:
            with wp.ScopedCapture(device=device) as capture:
                op()
            ops[key] = lambda g=capture.graph: wp.capture_launch(g)
    queued = int(count.numpy()[0])
    retries = np.bincount(queue.numpy()[:queued] // width, minlength=math.ceil(n / width))
    median_ms, intervals = time_operations(ops, "scalar", device, repeats)
    return {
        "predicate": name,
        "device": str(device),
        "calls": n,
        "oracle_checked": n if verify else 0,
        "injected": hard,
        "shape": shape,
        "queued": queued,
        "block_dim": width,
        "max_retries_per_block": int(retries.max()),
        "clustered": clustered,
        "graph": graph,
        "ms": median_ms,
        "scalar_over_variant": intervals,
        "cuda_properties": {
            "scalar": wp.get_cuda_kernel_properties(scalar, device),
            "cooperative": wp.get_cuda_kernel_properties(fused, device, block_dim=width),
        }
        if device.is_cuda
        else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicate", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=65536)
    parser.add_argument("--hard", type=float, nargs="+", default=[0.0, 0.01, 1.0])
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--clustered", action="store_true")
    parser.add_argument("--block-dim", type=int, choices=(32, 64, 128, 256), default=32)
    parser.add_argument("--shape", choices=("rotated", "box", "residual"), default="rotated")
    parser.add_argument(
        "--verify", action="store_true", help="Check every input against a rational determinant before timing."
    )
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 2 or any(not 0 <= h <= 1 for h in args.hard):
        parser.error("Require positive count, at least two repeats and hard fractions in [0, 1].")
    device = wp.get_device(args.device)
    if args.graph and device.is_cpu:
        parser.error("Use a CUDA device for graph replay.")
    for name in args.predicate:
        kernels = make_kernels(name)
        for hard in args.hard:
            print(
                json.dumps(
                    benchmark(
                        name,
                        kernels,
                        args.count,
                        hard,
                        args.clustered,
                        device,
                        args.repeats,
                        args.graph,
                        args.shape,
                        args.block_dim,
                        args.verify,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()

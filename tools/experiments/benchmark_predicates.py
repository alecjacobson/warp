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
from functools import partial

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


def make_kernels(name, module_options=None, dtype=wp.float32):
    rows, dim = FAMILIES[name]
    Sites = wp.types.matrix((rows, dim), dtype)
    Weights = wp.types.vector(rows, dtype)
    weighted = name.endswith("_weighted")
    exact = getattr(geo, name)
    cooperative = getattr(geo, name + "_cooperative")
    fast = getattr(geo, name + "_fast_filter")
    slow = getattr(geo, name + "_slow_expansion")

    @wp.kernel(module="unique", enable_backward=False, module_options=module_options)
    def scalar(sites: wp.array[Sites], weights: wp.array[Weights], out: wp.array[int]):
        i = wp.tid()
        p = sites[i]
        if wp.static(weighted):
            w = weights[i]
            out[i] = exact(*p, *w)
        else:
            out[i] = exact(*p)

    @wp.kernel(module="unique", enable_backward=False, module_options=module_options)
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

    @wp.kernel(module="unique", enable_backward=False, module_options=module_options)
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

    @wp.kernel(module="unique", enable_backward=False, module_options=module_options)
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


def inputs(name, n, hard, clustered=False, shape="rotated", dtype=np.float32):
    rows, dim = FAMILIES[name]
    rng = np.random.default_rng(706)
    points = rng.normal(size=(n, rows, dim)).astype(dtype)
    weights = np.zeros((n, rows), dtype=dtype)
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
        points[chosen, -1, 0] = np.where(np.arange(len(chosen)) % 2, -1, 1) * np.finfo(dtype).smallest_subnormal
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
        corners = np.array(list(itertools.product((0, 1), repeat=dim)), dtype=dtype)
        ids = [0, 1, 2, 3] if dim == 2 else [0, 1, 2, 4, 7]
        # Axis-aligned rectangles/boxes have exactly cocircular/cospherical
        # corners. The per-axis endpoint values are original operands.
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


def time_operations(ops, baseline, device, repeats, *, shuffle=False, variant_over_baseline=False):
    timings = {key: [] for key in ops}
    order_rng = np.random.default_rng(706)
    for repetition in range(repeats):
        order = list(ops) if repetition % 2 == 0 else list(reversed(ops))
        if shuffle:
            order_rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            ops[key]()
            wp.synchronize_device(device)
            timings[key].append((time.perf_counter_ns() - start) / 1e6)
    rng = np.random.default_rng(706)
    idx = rng.integers(repeats, size=(2000, repeats))

    def paired(key):
        first, second = (key, baseline) if variant_over_baseline else (baseline, key)
        ratio = np.asarray(timings[first]) / timings[second]
        low, high = np.percentile(np.median(ratio[idx], axis=1), (2.5, 97.5))
        return {"median": float(np.median(ratio)), "ci95": [float(low), float(high)]}

    return (
        {key: statistics.median(samples) for key, samples in timings.items()},
        {key: paired(key) for key in ops if key != baseline},
    )


def benchmark_flags(name, n, hard, clustered, device, repeats, shape, block_dim, verify, dtype):
    points, weights = inputs(name, n, hard, clustered, shape, wp.dtype_to_numpy(dtype))
    width = block_dim if device.is_cuda else 1
    expected = None
    ops = {"scalar": {}, "cooperative": {}}
    launches = 16
    for fast_math, fuse_fp in itertools.product((False, True), repeat=2):
        options = {"fast_math": fast_math, "fuse_fp": fuse_fp}
        Sites, Weights, scalar, fused, _, _ = make_kernels(name, options, dtype)
        if expected is None:
            sites = wp.array(points, dtype=Sites, device=device)
            powers = wp.array(weights, dtype=Weights, device=device)
            out = wp.empty(n, dtype=int, device=device)
        args = [sites, powers, out]
        callers = {
            "scalar": partial(wp.launch, scalar, dim=n, inputs=args, device=device),
            "cooperative": partial(
                wp.launch_tiled, fused, dim=math.ceil(n / width), block_dim=width, inputs=args, device=device
            ),
        }
        label = f"fast_math={fast_math},fuse_fp={fuse_fp}"
        for schedule, call in callers.items():
            out.fill_(2)
            call()
            actual = out.numpy()
            if expected is None:
                expected = actual.copy()
                if verify:
                    verify_signs(name, points, weights, expected)
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=f"{name} {schedule} {label}")

            if device.is_cuda:
                # Group launches in one replay to amortize host timing and synchronization.
                with wp.ScopedCapture(device=device) as capture:
                    for _ in range(launches):
                        call()
                run = partial(wp.capture_launch, capture.graph)
            else:

                def run(call=call):
                    for _ in range(launches):
                        call()

            run()
            wp.synchronize_device(device)
            ops[schedule][label] = run

    for schedule, variants in ops.items():
        ms, ratios = time_operations(variants, "fast_math=False,fuse_fp=True", device, repeats, shuffle=True)
        yield {
            "predicate": name,
            "dtype": points.dtype.name,
            "schedule": schedule,
            "device": str(device),
            "calls": n,
            "injected": hard,
            "shape": shape,
            "clustered": clustered,
            "block_dim": width if schedule == "cooperative" else scalar.module.options["block_dim"],
            "repeats": repeats,
            "launches_per_sample": launches,
            "oracle_checked": n if verify else 0,
            "us_per_launch": {label: elapsed * 1000 / launches for label, elapsed in ms.items()},
            "default_over_variant": ratios,
        }


def launch_split(enqueue, retry, sites, weights, out, queue, count, device):
    count.zero_()
    args = [sites, weights, out, queue, count]
    wp.launch(enqueue, dim=out.shape[0], inputs=args, device=device)
    wp.launch(retry, dim=queue.shape[0], inputs=args, device=device)


def make_split_cooperative(name, enqueue, sites, weights, out, queue, count, device):
    Sites, Weights = sites.dtype, weights.dtype
    expand = getattr(geo, name + "_slow_expansion_cooperative")
    weighted = name.endswith("_weighted")
    # Match the number of independent workers in the native split comparison.
    workers = min(512 if name == "orient2d" else 256, len(out))

    @wp.kernel(module="unique", enable_backward=False)
    def retry(
        sites: wp.array[Sites],
        weights: wp.array[Weights],
        out: wp.array[int],
        queue: wp.array[int],
        count: wp.array[int],
    ):
        block, lane = wp.tid()
        for slot in range(block, count[0], wp.static(workers)):
            i = queue[slot]
            if wp.static(weighted):
                sign = expand(*sites[i], *weights[i])
            else:
                sign = expand(*sites[i])
            if lane == 0:
                out[i] = sign

    def run(width):
        args = [sites, weights, out, queue, count]
        count.zero_()
        wp.launch(enqueue, len(out), inputs=args, device=device)
        wp.launch_tiled(retry, dim=workers, block_dim=width, inputs=args, device=device)

    return run


def benchmark(name, kernels, n, hard, clustered, device, repeats, graph, shape, block_dim, verify):
    dtype = wp.dtype_to_numpy(kernels[0]._wp_scalar_type_)
    points, weights = inputs(name, n, hard, clustered, shape, dtype)
    row = benchmark_inputs(name, kernels, points, weights, device, repeats, graph, block_dim, verify=verify)
    return {**row, "injected": hard, "shape": shape, "clustered": clustered}


def benchmark_inputs(name, kernels, points, weights, device, repeats, graph, block_dim, *, verify=False, signs=None):
    """Run all schedules on resident operands. Zero repeats checks correctness only."""
    Sites, Weights, scalar, fused, enqueue, retry = kernels
    n = len(points)
    sites, w = wp.array(points, dtype=Sites, device=device), wp.array(weights, dtype=Weights, device=device)
    out = wp.empty(n, dtype=int, device=device)
    queue, count = wp.empty_like(out), wp.empty(1, dtype=int, device=device)
    width = block_dim if device.is_cuda else 1

    ops = {
        "scalar": lambda: wp.launch(scalar, dim=n, inputs=[sites, w, out], device=device),
        "cooperative": lambda: wp.launch_tiled(
            fused, dim=math.ceil(n / width), block_dim=width, inputs=[sites, w, out], device=device
        ),
        "split": partial(launch_split, enqueue, retry, sites, w, out, queue, count, device),
        "split_cooperative": partial(make_split_cooperative(name, enqueue, sites, w, out, queue, count, device), width),
    }
    expected = signs
    for key, op in ops.items():
        out.fill_(2)
        op()
        observed = out.numpy()
        if expected is None:
            expected = observed.copy()
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=f"{name} {key} on {device}")
        if verify and key == "scalar":
            verify_signs(name, points, weights, observed)
        if graph:
            with wp.ScopedCapture(device=device) as capture:
                op()
            ops[key] = lambda g=capture.graph: wp.capture_launch(g)
    queued = int(count.numpy()[0])
    retries = np.bincount(queue.numpy()[:queued] // width, minlength=math.ceil(n / width))
    median_ms, intervals = time_operations(ops, "scalar", device, repeats) if repeats else ({}, {})
    return {
        "predicate": name,
        "dtype": points.dtype.name,
        "device": str(device),
        "calls": n,
        "oracle_checked": n if verify or signs is not None else 0,
        "queued": queued,
        "block_dim": width,
        "max_retries_per_block": int(retries.max()),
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
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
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
    parser.add_argument(
        "--compare-flags", action="store_true", help="Time all four caller FP configurations in paired rounds."
    )
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 2 or any(not 0 <= h <= 1 for h in args.hard):
        parser.error("Require positive count, at least two repeats and hard fractions in [0, 1].")
    dtype = getattr(wp, args.dtype)
    device = wp.get_device(args.device)
    if args.graph and device.is_cpu:
        parser.error("Use a CUDA device for graph replay.")
    if args.compare_flags and args.graph:
        parser.error("CUDA flag comparisons already time grouped graph replays.")
    for name in args.predicate:
        if args.compare_flags:
            for hard in args.hard:
                for row in benchmark_flags(
                    name,
                    args.count,
                    hard,
                    args.clustered,
                    device,
                    args.repeats,
                    args.shape,
                    args.block_dim,
                    args.verify,
                    dtype,
                ):
                    print(json.dumps(row), flush=True)
            continue
        kernels = make_kernels(name, dtype=dtype)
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

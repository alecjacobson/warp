# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare whole-kernel and function-specific floating-point contraction on CUDA.

Each thread computes a product's exact rounding residual and eight independent
FP32 affine recurrences. The residual requires separate multiply/add rounding;
the recurrence accepts ordinary FP32 error and benefits from fused operations.
All three policies execute the same source and use the same runtime inputs.

Run with ``python -m warp.examples.benchmarks.benchmark_func_compile_options``.
Use an exclusive GPU reservation when measuring performance.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import warp as wp


def product_roundoff(a: float, b: float):
    """Recover the exact FP32 product residual for finite inputs near one."""
    product = a * b
    split_a = 4097.0 * a
    high_a = split_a - (split_a - a)
    low_a = a - high_a
    split_b = 4097.0 * b
    high_b = split_b - (split_b - b)
    low_b = b - high_b
    return low_a * low_b - (((product - high_a * high_b) - low_a * high_b) - high_a * low_b)


@wp.func
def affine_recurrence(scale: float, bias: float, steps: int):
    """Advance eight independent affine recurrences with FP32 arithmetic."""
    state_a = wp.vec4(0.125, 0.25, 0.375, 0.5)
    state_b = wp.vec4(0.625, 0.75, 0.875, 1.0)
    offset_a = wp.vec4(bias, 2.0 * bias, 3.0 * bias, 4.0 * bias)
    offset_b = wp.vec4(5.0 * bias, 6.0 * bias, 7.0 * bias, 8.0 * bias)
    for _ in range(steps):
        state_a = state_a * scale + offset_a
        state_b = state_b * scale + offset_b
    return state_a + state_b


def make_kernel(policy):
    """Compile the same two-helper kernel under the selected contraction policy."""
    residual = wp.func(product_roundoff, module="unique", fuse_fp=False if policy == "mixed" else None)

    @wp.kernel(
        module="unique",
        module_options={"fuse_fp": policy != "unfused", "fast_math": False, "cuda_output": "cubin"},
        enable_backward=False,
    )
    def evaluate_kernel(
        products: wp.array2d[float],
        coefficients: wp.array2d[float],
        steps: int,
        residuals: wp.array[float],
        states: wp.array[wp.vec4],
    ):
        tid = wp.tid()
        residuals[tid] = residual(products[tid, 0], products[tid, 1])
        states[tid] = affine_recurrence(coefficients[tid, 0], coefficients[tid, 1], steps)

    return evaluate_kernel


def recurrence_reference(coefficients, steps):
    """Evaluate the affine recurrence in FP64 using its closed form."""
    scale = coefficients[:, 0].astype(np.float64)
    # Match the FP32 offsets passed into the loop, then evaluate in FP64.
    offsets = (coefficients[:, 1, None] * np.arange(1, 9, dtype=np.float32)).astype(np.float64)
    power = scale**steps
    initial = np.arange(1, 9, dtype=np.float64) / 8.0
    states = initial * power[:, None] + offsets * ((1.0 - power) / (1.0 - scale))[:, None]
    return states[:, :4] + states[:, 4:]


def benchmark(args):
    """Validate both helpers and time warmed CUDA graphs in shuffled order."""
    device = wp.get_device(args.device)
    if not device.is_cuda:
        raise ValueError("This benchmark requires a CUDA device.")
    random = np.random.default_rng(42)
    products = random.uniform(0.5, 2.0, (args.size, 2)).astype(np.float32)
    # Include a simple case with an exactly known residual of -2**-26.
    products[0] = [1.0 + 2.0**-13, 1.0 - 2.0**-13]
    coefficients = np.column_stack(
        (random.uniform(0.99, 0.999, args.size), random.uniform(0.001, 0.002, args.size))
    ).astype(np.float32)
    exact_products = products[:, 0].astype(np.float64) * products[:, 1].astype(np.float64)
    expected_residuals = exact_products - (products[:, 0] * products[:, 1]).astype(np.float64)
    expected_states = recurrence_reference(coefficients, args.steps)

    policies = ("fused", "unfused", "mixed")
    graphs = {}
    results = {}
    with wp.ScopedDevice(device):
        product_inputs = wp.array(products)
        coefficient_inputs = wp.array(coefficients)
        residuals = wp.empty(args.size, dtype=float)
        states = wp.empty(args.size, dtype=wp.vec4)
        for policy in policies:
            evaluate_kernel = make_kernel(policy)
            inputs = [product_inputs, coefficient_inputs, args.steps, residuals, states]
            wp.launch(evaluate_kernel, dim=args.size, inputs=inputs)
            actual_residuals = residuals.numpy()
            actual_states = states.numpy()
            # Both recurrence results are valid approximations; the residual must be exact.
            np.testing.assert_allclose(actual_states, expected_states, rtol=2.0e-5, atol=1.0e-6)
            incorrect = int(np.count_nonzero(actual_residuals != expected_residuals))
            if policy != "fused":
                np.testing.assert_array_equal(actual_residuals, expected_residuals)
            elif incorrect == 0:
                raise AssertionError("The fused control did not expose the residual's rounding requirement.")
            results[policy] = {
                "incorrect_residuals": incorrect,
                "first_residual": float(actual_residuals[0]),
                "max_recurrence_relative_error": float(
                    np.max(np.abs(actual_states - expected_states) / np.abs(expected_states))
                ),
                "samples_ms": [],
            }
            with wp.ScopedCapture() as capture:
                for _ in range(args.launches):
                    wp.launch(evaluate_kernel, dim=args.size, inputs=inputs)
            graphs[policy] = capture.graph
        for _ in range(3):
            for policy in policies:
                wp.capture_launch(graphs[policy])
        wp.synchronize_device(device)
        start = wp.Event(enable_timing=True)
        end = wp.Event(enable_timing=True)
        for _ in range(args.rounds):
            for policy in random.permutation(policies):
                wp.record_event(start)
                wp.capture_launch(graphs[policy])
                wp.record_event(end)
                elapsed = wp.get_event_elapsed_time(start, end) / args.launches
                results[policy]["samples_ms"].append(elapsed)

    print(f"\n{args.size:,} threads, {args.steps} steps, 8 recurrences/thread")
    print(f"{args.rounds} shuffled rounds, {args.launches} launches/graph; CUDA event times per launch")
    print(f"{'Policy':<12} {'Median ms':>12} {'P10-P90 ms':>21} {'Wrong residuals':>18} {'First residual':>18}")
    for policy, result in results.items():
        samples = result["samples_ms"]
        result["median_ms"] = float(np.median(samples))
        result["p10_ms"], result["p90_ms"] = np.percentile(samples, [10, 90]).tolist()
        interval = f"{result['p10_ms']:.4f}-{result['p90_ms']:.4f}"
        print(
            f"{policy:<12} {result['median_ms']:>12.4f} {interval:>21}"
            f" {result['incorrect_residuals']:>18,} {result['first_residual']:>18.10e}"
        )
    speedup = results["unfused"]["median_ms"] / results["mixed"]["median_ms"]
    overhead = results["mixed"]["median_ms"] / results["fused"]["median_ms"] - 1.0
    print(f"Mixed speedup over unfused: {speedup:.3f}x; overhead versus fused: {100 * overhead:+.2f}%")
    return {"device": device.name, "size": args.size, "steps": args.steps, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=262144)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--launches", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Write raw timing samples and accuracy results as JSON.")
    args = parser.parse_args()
    if min(args.size, args.steps, args.rounds, args.launches) <= 0:
        parser.error("size, steps, rounds, and launches must be positive")
    wall_start = time.perf_counter()
    report = benchmark(args)
    report["wall_seconds"] = time.perf_counter() - wall_start
    report["rounds"] = args.rounds
    report["launches"] = args.launches
    print(f"Total wall time, including compilation and validation: {report['wall_seconds']:.2f} s")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")

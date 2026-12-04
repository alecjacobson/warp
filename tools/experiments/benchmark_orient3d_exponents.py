# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the two exact scalar FP64 orient3d paths outside ffHull."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import inputs, time_operations
from warp._src.geometry._predicate_math import _orient3d_exponent_certificate
from warp._src.geometry.predicates import _orient3d_f64, _pack_orient3d
from warp.fem.utils import grid_to_tets
from warp.tests.geometry._predicate_reference import rational_determinant

Sites = wp.types.matrix((4, 3), wp.float64)


@wp.func
def previous(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    return _orient3d_f64.sign(_pack_orient3d(a, b, c, d))


@wp.func
def approximate_sign(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    det = geo.orient3d_approx(a, b, c, d)
    return int(det > wp.float64(0.0)) - int(det < wp.float64(0.0))


@wp.kernel(enable_backward=False)
def audit(rows: wp.array[Sites], stages: wp.array[wp.vec2i]):
    i = wp.tid()
    p = rows[i]
    det = geo.orient3d_approx(*p)
    sign = _orient3d_exponent_certificate(*p, det)
    filtered = geo.orient3d_fast_filter(*p)
    stages[i] = wp.vec2i(sign, int(filtered.status == int(geo.PredicateStatus.UNCERTAIN)))


def make_kernels(predicate):
    @wp.kernel(module="unique", enable_backward=False)
    def scalar(rows: wp.array[Sites], out: wp.array[int]):
        i = wp.tid()
        out[i] = predicate(*rows[i])

    @wp.kernel(module="unique", enable_backward=False)
    def contains(
        vertices: wp.array[wp.vec3d], cells: wp.array[wp.vec4i], queries: wp.array[wp.vec3d], out: wp.array[int]
    ):
        i = wp.tid()
        tet = cells[i]
        a, b, c, d = vertices[tet[0]], vertices[tet[1]], vertices[tet[2]], vertices[tet[3]]
        p = queries[i]
        # These cells are wound so orient3d(a,b,c,d) is negative.
        inside = (
            predicate(p, b, c, d) <= 0
            and predicate(a, p, c, d) <= 0
            and predicate(a, b, p, d) <= 0
            and predicate(a, b, c, p) <= 0
        )
        out[i] = int(inside)

    @wp.kernel(module="unique", enable_backward=False)
    def indexed(vertices: wp.array[wp.vec3d], cells: wp.array[wp.vec4i], out: wp.array[int]):
        i = wp.tid()
        tet = cells[i]
        out[i] = predicate(vertices[tet[0]], vertices[tet[1]], vertices[tet[2]], vertices[tet[3]])

    return scalar, contains, indexed


def batches(n, warpower_data):
    normal, _ = inputs("orient3d", n, 0, dtype=np.float64)
    yield "gaussian", normal
    yield "translated", normal + 2.0**40
    yield "large", np.ldexp(normal, 100)
    yield "small", np.ldexp(normal, -100)
    rng = np.random.default_rng(173)
    yield "mixed scales", np.ldexp(normal, rng.integers(-250, 251, size=(n, 1, 1)))
    # The determinant is between the two bounds: M=1, |det| in (2^-40, 2^-37).
    thin = np.zeros_like(normal)
    thin[:, 0, 0] = thin[:, 1, 1] = 1
    thin[:, 2, 2] = rng.uniform(2.0**-39, 2.0**-38, n) * rng.choice([-1.0, 1.0], n)
    yield "between bounds", thin
    for rate in (0.01, 1.0):
        sites, _ = inputs("orient3d", n, rate, dtype=np.float64)
        yield f"{rate:.0%} coplanar", sites
    if warpower_data:
        with np.load(warpower_data / "tiny-positive-tets.npz") as data:
            hard = data["points"].astype(np.float64)
        yield f"Warpower tiny tets ({len(hard)} unique)", hard[np.arange(n) % len(hard)]


def measure(kernels, args, expected_samples, device, repeats):
    output = wp.empty(len(args[-1]), dtype=int, device=device)
    operations = {}
    launches = 8 if device.is_cuda else 1
    observed = None
    for name, kernel in kernels.items():
        launch = partial(wp.launch, kernel, dim=len(output), inputs=[*args, output], device=device)
        launch()
        actual = output.numpy()
        if observed is None:
            observed = actual
        else:
            np.testing.assert_array_equal(actual, observed)
        indices, expected = expected_samples
        np.testing.assert_array_equal(actual[indices], expected)
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                for _ in range(launches):
                    launch()
            operations[name] = partial(wp.capture_launch, capture.graph)
        else:
            operations[name] = launch
        operations[name]()
        wp.synchronize_device(device)
    ms, ratios = time_operations(operations, "previous", device, repeats, shuffle=True, variant_over_baseline=True)
    return {
        "us": {k: t * 1000.0 / launches for k, t in ms.items()},
        "revised_over_previous": ratios["revised"],
    }, observed


def sign(row):
    det = rational_determinant(row, None, lifted=False)
    return int(det > 0) - int(det < 0)


def bench_signs(name, points, kernels, arguments, indices, device, repeats):
    expected = np.array([sign(points[i]) for i in indices])
    stats, actual = measure(kernels, arguments, (indices, expected), device, repeats)
    data = wp.array(points, dtype=Sites, device=device)
    stages = wp.empty(len(points), dtype=wp.vec2i, device=device)
    wp.launch(audit, len(points), [data, stages], device=device)
    quick, expanded = stages.numpy().T
    accepted = quick != 0
    np.testing.assert_array_equal(quick[accepted], actual[accepted])
    print(
        json.dumps(
            {
                "device": str(device),
                "case": name,
                "n": len(points),
                "quick": int(accepted.sum()),
                "expanded": int(expanded.sum()),
                **stats,
            }
        ),
        flush=True,
    )


def bench(device, n, repeats, warpower_data, gaussian_only):
    kernels = {key: make_kernels(fn) for key, fn in (("previous", previous), ("revised", geo.orient3d))}
    scalar = {k: v[0] for k, v in kernels.items()}
    if gaussian_only:
        # Measure the same data traffic with both certificates removed.
        scalar["approximate"] = make_kernels(approximate_sign)[0]
    rng = np.random.default_rng(947)
    for name, points in batches(n, warpower_data):
        indices = rng.choice(len(points), min(97, len(points)), replace=False)
        data = wp.array(points, dtype=Sites, device=device)
        bench_signs(name, points, scalar, [data], indices, device, repeats)
        if gaussian_only:
            return

    if warpower_data:
        with np.load(warpower_data / "proven-exterior-original.npz") as fixture:
            vertices = fixture["points"].astype(np.float64)
            cells = fixture["full_tetrahedra"].astype(np.int32)
        args = [wp.array(vertices, dtype=wp.vec3d, device=device), wp.array(cells, dtype=wp.vec4i, device=device)]
        bench_signs(
            "Warpower recorded cells",
            vertices[cells],
            {k: v[2] for k, v in kernels.items()},
            args,
            np.arange(len(cells)),
            device,
            repeats,
        )

    # A finite-element point-location kernel with indexed loads, shared vertices
    # and four short-circuited face tests. Jitter the grid vertices in binary64.
    side = int(np.ceil((n / 5.0) ** (1.0 / 3.0)))
    vertices = np.indices((side + 1,) * 3).reshape(3, -1).T + rng.uniform(-0.05, 0.05, ((side + 1) ** 3, 3))
    cells = grid_to_tets(side, side, side).astype(np.int32)[:n]
    tets = vertices[cells]
    winding = np.linalg.det(tets[:, :3] - tets[:, 3:4])
    flip = winding > 0
    cells[flip, 0], cells[flip, 1] = cells[flip, 1], cells[flip, 0]
    tets = vertices[cells]
    weights = np.full((n, 4), 0.25)
    weights[::2] = 0.375
    outside = np.arange(0, n, 2)
    weights[outside, (outside // 2) % 4] = -0.125
    queries = (tets * weights[:, :, None]).sum(axis=1)
    inputs_wp = [
        wp.array(v, dtype=t, device=device)
        for v, t in zip((vertices, cells, queries), (wp.vec3d, wp.vec4i, wp.vec3d), strict=True)
    ]
    indices = rng.choice(n, min(97, n), replace=False)
    expected = []
    for i in indices:
        tet = tets[i]
        faces = np.repeat(tet[None, :, :], 4, axis=0)
        faces[np.arange(4), np.arange(4)] = queries[i]
        expected.append(int(all(sign(face) <= 0 for face in faces)))
    stats, actual = measure({k: v[1] for k, v in kernels.items()}, inputs_wp, (indices, expected), device, repeats)
    np.testing.assert_array_equal(actual, np.arange(n) % 2)
    print(json.dumps({"device": str(device), "case": "indexed FEM point containment", "n": n, **stats}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--warpower-data", type=Path, help="Optional Warpower tests/data directory")
    parser.add_argument("--gaussian-only", action="store_true", help="Time only the Gaussian batch for size sweeps")
    args = parser.parse_args()
    if args.count < 2 or args.repeats < 2:
        parser.error("count and repeats must both be at least 2")
    device = wp.get_device(args.device)
    if device.is_cuda and int(wp.print_diagnostics()["nvrtc"].split(".")[0]) < 13:
        parser.error("Use NVRTC 13 or later")
    bench(device, args.count, args.repeats, args.warpower_data, args.gaussian_only)


if __name__ == "__main__":
    main()

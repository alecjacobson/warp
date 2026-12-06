# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate candidate scalar exponent filters against the current exact predicates."""

import argparse
import importlib.util
import inspect
import itertools
import json
import sys
from functools import lru_cache, partial
from math import factorial

import numpy as np

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import FAMILIES, inputs, time_operations
from warp._src.geometry import predicates
from warp._src.geometry._predicate_math import _magnitude_high_word, _orient3d_exponent_certificate, _widen
from warp.tests.geometry._predicate_reference import rational_determinant
from warp.tests.geometry.test_predicates import _cases


def native_margin(dim, lifted):
    # At most (dim + lifted)! terms and 32 roundings on a product path.
    return 24 - (32 * factorial(dim + int(lifted))).bit_length()


def make_certificate(name, dtype, arithmetic):
    rows, dim = FAMILIES[name]
    weighted = name.endswith("_weighted")
    cols = dim + int(weighted)
    lifted = name.startswith("in")
    degree = dim + 2 * int(lifted)
    narrow = arithmetic == wp.float32
    widen = dtype == wp.float32 and not narrow
    limit = (40 if narrow else 256) // degree
    log_dim = (dim - 1).bit_length()
    log_dim_plus_one = dim.bit_length()
    eps_shift = native_margin(dim, lifted) if narrow else 40
    shift = 23 if narrow else 20
    bias = 127 if narrow else 1023
    Points = wp.types.matrix((rows, cols), dtype)
    Working = wp.types.matrix((rows, cols), arithmetic)
    approx = getattr(predicates, "_" + name + ("" if narrow else "_f64")).approx
    label = f"{name}_{dtype.__name__}_{arithmetic.__name__}"

    @wp.func(name=f"magnitude_{label}")
    def magnitude(v: arithmetic):
        if wp.static(narrow):
            return wp.cast(v, wp.int32) & 0x7FFFFFFF
        else:
            return _magnitude_high_word(v)

    @wp.func(name=f"exponent_{label}")
    def certificate(points: Points):
        p = Working()
        for i in range(wp.static(rows)):
            for j in range(wp.static(cols)):
                if wp.static(widen):
                    p[i, j] = _widen(points[i, j])
                else:
                    p[i, j] = points[i, j]

        largest = int(0)
        largest_weight = int(0)
        for i in range(wp.static(rows - 1)):
            for j in range(wp.static(dim)):
                largest = wp.max(largest, magnitude(p[i, j] - p[wp.static(rows - 1), j]))
            if wp.static(weighted):
                largest_weight = wp.max(
                    largest_weight, magnitude(p[i, wp.static(dim)] - p[wp.static(rows - 1), wp.static(dim)])
                )

        # A bounds translated spatial magnitudes by 2^A. H bounds both
        # squared spatial magnitudes and translated weights by 2^H.
        a = (largest >> wp.static(shift)) - wp.static(bias - 1)
        h = 2 * a
        if wp.static(weighted):
            h = wp.max(h, (largest_weight >> wp.static(shift)) - wp.static(bias - 1))
        bound = wp.static(dim) * a
        if wp.static(lifted):
            bound += h + wp.static(log_dim_plus_one if weighted else log_dim)
        if wp.static(not widen):
            if a < wp.static(-limit) or a > wp.static(limit):
                return 0
            if wp.static(weighted):
                if h > wp.static(2 * limit):
                    return 0
        value = approx(p)
        exponent = (magnitude(value) >> wp.static(shift)) - wp.static(bias)
        if exponent >= bound - wp.static(eps_shift):
            return int(value > arithmetic(0.0)) - int(value < arithmetic(0.0))
        return 0

    return certificate


def make_kernels(name, dtype, certificate, mode, options):
    rows, dim = FAMILIES[name]
    Sites = wp.types.matrix((rows, dim), dtype)
    Weights = wp.types.vector(rows, dtype)
    weighted = name.endswith("_weighted")
    pack = getattr(predicates, "_pack_" + name)
    public = getattr(geo, name)
    previous = getattr(predicates, "_" + name + ("_f64" if dtype == wp.float64 else "")).sign

    @wp.kernel(module="unique", enable_backward=False, module_options=options)
    def evaluate(sites: wp.array[Sites], weights: wp.array[Weights], answers: wp.array[int]):
        i = wp.tid()
        p, w = sites[i], weights[i]
        quick = int(0)
        if wp.static(mode == "public"):
            if wp.static(weighted):
                answers[i] = public(*p, *w)
            else:
                answers[i] = public(*p)
            return
        if wp.static(mode != "baseline"):
            if wp.static(weighted):
                quick = certificate(pack(*p, *w))
            else:
                quick = certificate(pack(*p))
        if wp.static(mode == "audit"):
            answers[i] = quick
        elif quick != 0:
            answers[i] = quick
        elif wp.static(weighted):
            answers[i] = previous(pack(*p, *w))
        else:
            answers[i] = previous(pack(*p))

    return evaluate


@lru_cache(maxsize=4)
def mesh_queries(dim, n, weighted):
    from scipy.spatial import ConvexHull, Delaunay  # noqa: PLC0415

    rng = np.random.default_rng(876)
    vertices = rng.uniform(size=(max(32, n // (2 if dim == 2 else 6)), dim))
    weights = rng.normal(size=len(vertices)) * len(vertices) ** (-2.0 / dim)
    if weighted:
        # Lower hull facets of the power lift give the regular triangulation.
        mesh = ConvexHull(np.column_stack((vertices, (vertices * vertices).sum(axis=1) - weights)))
        lower = mesh.equations[:, -2] < 0
        adjacent = lower[:, None] & lower[mesh.neighbors]
    else:
        mesh = Delaunay(vertices)
        adjacent = mesh.neighbors >= 0
    simplex, face = np.nonzero(adjacent)
    chosen = rng.choice(len(simplex), n, replace=n > len(simplex))
    simplex, face = simplex[chosen], face[chosen]
    neighbor = mesh.neighbors[simplex, face]
    opposite = (mesh.neighbors[neighbor] == simplex[:, None]).argmax(axis=1)
    ids = np.column_stack((mesh.simplices[simplex], mesh.simplices[neighbor, opposite]))
    return vertices[ids], weights[ids]


def distributions(name, n, dtype, mesh=False):
    p, w = inputs(name, n, 0, dtype=dtype)
    yield "ordinary", p, w
    yield "1% residual", *inputs(name, n, 0.01, shape="residual", dtype=dtype)
    # Bound dense fallback work for expensive lifted predicates.
    yield "ties", *inputs(name, min(1024, n), 1, dtype=dtype)
    scale = 48 if dtype == np.float32 else 100
    yield "rescaled", np.ldexp(p, scale), np.ldexp(w, 2 * scale)
    if name == "orient2d" and dtype == np.float64:
        yield "outside window", np.ldexp(p, 160), w
    if name.endswith("_weighted"):
        yield "large weights", p, np.ldexp(w, 80)
        yield "common weight", p, np.full_like(w, 2.0**80)

    if mesh:
        rows, dim = FAMILIES[name]
        sites, powers = mesh_queries(dim, n, name.endswith("_weighted"))
        yield (
            "mesh neighbors",
            sites[:, :rows].astype(dtype),
            powers[:, :rows].astype(dtype) if name.endswith("_weighted") else np.zeros((n, rows), dtype),
        )


def boundary_cases(name, dtype):
    rows, dim = FAMILIES[name]
    lifted = name.startswith("in")
    weighted = name.endswith("_weighted")
    degree = dim + 2 * int(lifted)
    cases = []
    # Cross the scale-window and determinant-magnitude boundaries of each candidate.
    for budget, margin in ((40, native_margin(dim, lifted)), (256, 40)):
        limit = budget // degree
        for e in (-limit - 1, -limit, 0, limit - 1, limit):
            for offset in (-1, 0, 1):
                step = 2.0 ** (
                    degree + ((dim if weighted else dim - 1).bit_length() if lifted else 0) - margin + offset
                )
                for direction in (-1, 1):
                    p = np.zeros((rows, dim))
                    p[:dim] = np.eye(dim)
                    w = np.zeros(rows)
                    if lifted:
                        p[-1] = 1
                        if weighted:
                            w[-1] = direction * step
                        else:
                            p[-1, -1] += direction * step
                    else:
                        p[dim - 1, dim - 1] = direction * step
                    with np.errstate(over="ignore", under="ignore"):
                        p, w = np.ldexp(p, e).astype(dtype), np.ldexp(w, 2 * e).astype(dtype)
                    if np.isfinite(p).all() and np.isfinite(w).all():
                        cases.append((p, w))
    if weighted:
        rng = np.random.default_rng(722)
        p = rng.integers(-8, 9, (75, rows, dim)).astype(dtype)
        # A large affine weight column cancels from the exact determinant.
        # Rounding its products can dominate the remaining unweighted lift.
        w = np.ldexp(p[:, :, 0], 80)
        w[::3, -1] = np.nextafter(w[::3, -1], dtype(np.inf))
        cases.extend(zip(p, w, strict=True))
    return tuple(map(np.stack, zip(*cases, strict=True)))


def expected_signs(name, p, w):
    return np.array(
        [
            (d > 0) - (d < 0)
            for d in (rational_determinant(a, b, name.startswith("in")) for a, b in zip(p, w, strict=True))
        ]
    )


def power_edge_sweep(device, repeats, verify):
    """Check local regularity before and after changing site weights on a fixed mesh."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    rng = np.random.default_rng(862)
    p = rng.uniform(size=(4096, 2)).astype(np.float32)
    w = (rng.normal(size=len(p)) / len(p)).astype(np.float32)
    # Build connectivity from the original FP32 bits in FP64 on the host.
    wide = p.astype(np.float64)
    hull = ConvexHull(np.column_stack((wide, (wide * wide).sum(axis=1) - w)))
    tri = hull.simplices[hull.equations[:, -2] < 0].copy()
    x, y = wide[tri[:, 1]] - wide[tri[:, 0]], wide[tri[:, 2]] - wide[tri[:, 0]]
    cw = x[:, 0] * y[:, 1] < x[:, 1] * y[:, 0]
    tri[cw] = tri[cw][:, [1, 0, 2]]
    # Visit each interior edge once. Record the neighboring triangle's opposite site.
    adjacent = np.full_like(tri, -1)
    owners = {}
    for i, face in enumerate(tri):
        for side in range(3):
            edge = tuple(sorted((face[(side + 1) % 3], face[(side + 2) % 3])))
            if edge in owners:
                row, col = owners.pop(edge)
                adjacent[row, col] = face[side]
            else:
                owners[edge] = (i, side)

    @wp.func
    def previous(a: wp.vec2, b: wp.vec2, c: wp.vec2, q: wp.vec2, wa: float, wb: float, wc: float, wq: float):
        return predicates._incircle_weighted.sign(predicates._pack_incircle_weighted(a, b, c, q, wa, wb, wc, wq))

    def make_sweep(predicate):
        @wp.kernel(module="unique", enable_backward=False)
        def sweep(
            sites: wp.array[wp.vec2],
            weights: wp.array[float],
            triangles: wp.array[wp.vec3i],
            opposite: wp.array[wp.vec3i],
            illegal: wp.array[int],
        ):
            t = wp.tid()
            face = triangles[t]
            a, b, c = face[0], face[1], face[2]
            mask = int(0)
            for k in range(3):
                q = opposite[t][k]
                if q >= 0:
                    if (
                        predicate(
                            sites[a], sites[b], sites[c], sites[q], weights[a], weights[b], weights[c], weights[q]
                        )
                        > 0
                    ):
                        mask |= 1 << k
            illegal[t] = mask

        return sweep

    kernels = {"previous": make_sweep(previous), "public": make_sweep(geo.incircle_weighted)}
    vertices = wp.array(p, dtype=wp.vec2, device=device)
    triangles = wp.array(tri, dtype=wp.vec3i, device=device)
    opposite = wp.array(adjacent, dtype=wp.vec3i, device=device)
    out = wp.empty(len(tri), dtype=int, device=device)
    perturbed = w.copy()
    perturbed[::8] += np.float32(4.0 / len(p))
    for state, weight in (("regular", w), ("updated", perturbed)):
        oracle = np.zeros(len(tri), dtype=np.int32)
        if verify:
            for i, k in zip(*np.nonzero(adjacent >= 0), strict=True):
                ids = [*tri[i], adjacent[i, k]]
                if rational_determinant(p[ids], weight[ids], True) > 0:
                    oracle[i] |= 1 << k
        args = [vertices, wp.array(weight, device=device), triangles, opposite, out]
        ops = {}
        for label, kernel in kernels.items():
            launch = partial(wp.launch, kernel, len(tri), args, device=device)
            launch()
            actual = out.numpy()
            if verify or state == "regular":
                np.testing.assert_array_equal(actual, oracle)
            if label == "previous":
                reference = actual
            else:
                np.testing.assert_array_equal(actual, reference)
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as cap:
                    launch()
                ops[label] = partial(wp.capture_launch, cap.graph)
            else:
                ops[label] = launch
            ops[label]()
            wp.synchronize_device(device)
        illegal = sum(int(mask).bit_count() for mask in reference)
        if state == "updated" and illegal == 0:
            raise AssertionError("Expected the weight update to invalidate edges")
        ms, ratios = time_operations(ops, "previous", device, repeats, shuffle=True, variant_over_baseline=True)
        print(
            json.dumps(
                {
                    "state": state,
                    "triangles": len(tri),
                    "edges": int((adjacent >= 0).sum()),
                    "illegal": illegal,
                    "oracle": verify,
                    "ms": ms,
                    "ratio": ratios,
                }
            )
        )


def edge_flip(device, repeats):
    from warp._src.geometry import delaunay  # noqa: PLC0415
    from warp.tests.geometry.test_delaunay import _grid_mesh  # noqa: PLC0415

    def caller(label, arithmetic):
        certificate = make_certificate("incircle", wp.float32, arithmetic)

        @wp.func(name=f"incircle_flip_{label}")
        def predicate(a: wp.vec2, b: wp.vec2, c: wp.vec2, d: wp.vec2):
            points = predicates._pack_incircle(a, b, c, d)
            if wp.static(label != "baseline"):
                quick = certificate(points)
                if quick != 0:
                    return quick
            return predicates._incircle.sign(points)

        sign = geo.incircle if label == "native" else predicate

        @wp.func(name=f"in_circle_flip_{label}")
        def in_circle(a: wp.vec2, b: wp.vec2, c: wp.vec2, d: wp.vec2):
            return sign(a, b, c, d) > 0

        # Give each copy of the unmodified caller its own Warp module so its
        # kernels compile with the selected predicate and can be timed in pairs.
        alias = f"delaunay_exponent_benchmark_{label}"
        spec = importlib.util.spec_from_file_location(alias, delaunay.__file__)
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        # Load through the public flip routine; the end of the file registers
        # canonical API names, which belong only to the original module.
        lines, start = inspect.getsourcelines(delaunay.delaunay_edge_flip)
        source = inspect.getsourcelines(delaunay)[0][: start - 1 + len(lines)]
        exec(compile("".join(source), delaunay.__file__, "exec"), module.__dict__)
        # The flipper's own test is approximate. Substitute the exact decision.
        module.in_circle = in_circle
        return module.delaunay_edge_flip

    callers = {k: caller(k, dt) for k, dt in (("baseline", wp.float32), ("native", wp.float32), ("wide", wp.float64))}
    for jitter in (0.0, 0.25):
        p, t = _grid_mesh(64, 64, jitter=jitter, seed=99)
        positions = wp.array(p, dtype=wp.vec2, device=device)
        initial = wp.array(t, device=device)
        ops = {}
        for label, flip in callers.items():
            indices = wp.empty_like(initial)

            def run(flip=flip, indices=indices, positions=positions, initial=initial):
                wp.copy(indices, initial)
                return flip(positions, indices)

            count = run()
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as cap:
                    count = run()
                ops[label] = partial(wp.capture_launch, cap.graph)
                ops[label]()
            else:
                ops[label] = run
            flips = int(count.numpy()[0])
            if label == "baseline":
                topology = indices.numpy()
                expected_flips = flips
            else:
                np.testing.assert_array_equal(indices.numpy(), topology)
                if flips != expected_flips:
                    raise AssertionError(f"{label}: expected {expected_flips} flips, got {flips}")
        ms, ratios = time_operations(ops, "baseline", device, repeats, shuffle=True, variant_over_baseline=True)
        print(json.dumps({"jitter": jitter, "triangles": len(t), "flips": expected_flips, "ms": ms, "ratio": ratios}))


def bench(name, dtype, device, args):
    rows, dim = FAMILIES[name]
    Sites = wp.types.matrix((rows, dim), dtype)
    Weights = wp.types.vector(rows, dtype)
    np_dtype = wp.dtype_to_numpy(dtype)
    candidates = {"wide": make_certificate(name, dtype, wp.float64)}
    if name == "orient3d" and dtype == wp.float64:

        @wp.func
        def existing_certificate(p: Sites):
            return _orient3d_exponent_certificate(*p, predicates._orient3d_f64.approx(p))

        candidates["wide"] = existing_certificate
    elif dtype == wp.float32:
        candidates["native"] = make_certificate(name, dtype, wp.float32)
    public_candidate = None
    if name.startswith("orient") or (name in ("incircle", "incircle_weighted") and dtype == wp.float32):
        public_candidate = "native" if dtype == wp.float32 else "wide"
    options = {"fast_math": False, "fuse_fp": True}
    if args.verify:
        p, w = _cases(dim, name.startswith("in"), name.endswith("_weighted"), np_dtype)
        # Include well-conditioned accepts and each fallback distribution.
        batches = [(p, w), boundary_cases(name, np_dtype), *((p, w) for _, p, w in distributions(name, 97, np_dtype))]
        p = np.concatenate([x for x, _ in batches])
        w = np.concatenate([x for _, x in batches])
        signs = expected_signs(name, p, w)
        data = [wp.array(p, dtype=Sites, device=device), wp.array(w, dtype=Weights, device=device)]
        out = wp.empty(len(p), dtype=int, device=device)
        for fast, fuse in itertools.product((False, True), repeat=2):
            caller_options = {"fast_math": fast, "fuse_fp": fuse}
            for key, cert in candidates.items():
                check = make_kernels(name, dtype, cert, "audit", caller_options)
                wp.launch(check, len(p), [*data, out], device=device)
                result = out.numpy()
                mask = result != 0
                np.testing.assert_array_equal(result[mask], signs[mask], err_msg=f"{name} {key} {fast} {fuse}")
                if not mask.any():
                    raise AssertionError("Expected at least one certified sign")
                if key == public_candidate:
                    public = make_kernels(name, dtype, cert, "public", caller_options)
                    wp.launch(public, len(p), [*data, out], device=device)
                    np.testing.assert_array_equal(out.numpy(), signs, err_msg=f"public {name} {fast} {fuse}")
        print(json.dumps({"family": name, "dtype": dtype.__name__, "verified": len(p), "modes": 4}), flush=True)
        return

    base = make_kernels(name, dtype, None, "baseline", options)
    complete = {}
    for label, cert in candidates.items():
        complete[label] = make_kernels(name, dtype, cert, "public" if label == public_candidate else "exact", options)
    audits = {label: make_kernels(name, dtype, cert, "audit", options) for label, cert in candidates.items()}
    for case, p, w in distributions(name, args.count, np_dtype, mesh=args.mesh):
        if args.cases and case not in args.cases:
            continue
        n = len(p)
        data = [wp.array(p, dtype=Sites, device=device), wp.array(w, dtype=Weights, device=device)]
        out = wp.empty(n, dtype=int, device=device)
        gp = [*data, out]
        ops = {}
        accepted = {}
        sample = np.random.default_rng(821).choice(n, min(19, n), replace=False)
        truth = expected_signs(name, p[sample], w[sample])
        for label, kernel in {"baseline": base, **complete}.items():
            launch = partial(wp.launch, kernel, n, gp, device=device)
            launch()
            actual = out.numpy()
            if label == "baseline":
                reference = actual
                np.testing.assert_array_equal(actual[sample], truth)
            else:
                np.testing.assert_array_equal(actual, reference)
                wp.launch(audits[label], n, gp, device=device)
                q = out.numpy()
                mask = q != 0
                np.testing.assert_array_equal(q[mask], reference[mask])
                accepted[label] = int(mask.sum())
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as cap:
                    for _ in range(8):
                        launch()
                ops[label] = partial(wp.capture_launch, cap.graph)
            else:
                ops[label] = launch
            ops[label]()
            wp.synchronize_device(device)
        ms, ratios = time_operations(ops, "baseline", device, args.repeats, shuffle=True, variant_over_baseline=True)
        print(
            json.dumps(
                {
                    "family": name,
                    "dtype": dtype.__name__,
                    "case": case,
                    "n": n,
                    "accepted": accepted,
                    "us": {k: t * 1000 / (8 if device.is_cuda else 1) for k, t in ms.items()},
                    "ratio": ratios,
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=(
            "ordinary",
            "1% residual",
            "ties",
            "rescaled",
            "outside window",
            "large weights",
            "common weight",
            "mesh neighbors",
        ),
    )
    parser.add_argument(
        "--mesh", action="store_true", help="Include neighboring Delaunay or regular simplex queries (requires SciPy)"
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--edge-flip", action="store_true", help="Benchmark complete FP32 Delaunay edge-flip calls")
    parser.add_argument(
        "--power-edges", action="store_true", help="Benchmark an indexed FP32 regular-triangulation legality sweep"
    )
    args = parser.parse_args()
    if args.count < 2 or args.repeats < 2:
        parser.error("count and repeats must be at least two")
    device = wp.get_device(args.device)
    if device.is_cuda and int(wp.print_diagnostics()["nvrtc"].split(".")[0]) < 13:
        parser.error("Use NVRTC 13 or newer")
    if args.power_edges:
        power_edge_sweep(device, args.repeats, args.verify)
        return
    if args.edge_flip:
        edge_flip(device, args.repeats)
        return
    for name in args.families:
        for dtype in args.dtypes:
            bench(name, getattr(wp, dtype), device, args)


if __name__ == "__main__":
    main()

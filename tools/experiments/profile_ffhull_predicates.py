# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile sign-only substitutions in ffHull a4a56c88 without modifying its checkout.

Run with uv run --with scipy -m tools.experiments.profile_ffhull_predicates.
Use --with usd-core for the bundled bunny and --hand for Warpower's refined hand NPZ.
Use --mode audit to capture disagreeing operands and check their rational determinant.
Use --mode replay to compare flip kernels on a common post-growth mesh.
"""

import argparse
import ast
import importlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import time_operations
from warp._src.geometry._predicate_math import _orient3d_exponent_certificate, _orientation_certificate
from warp._src.geometry.predicates import _orient3d_f64, _pack_orient3d
from warp.tests.geometry._predicate_reference import rational_determinant

# Only these functions use the migrated raw determinants solely for their sign.
# Leave SoS decisions, scores, pivots and tolerance comparisons on their original paths.
SIGN_CALLERS = {
    "predicates": {"in_cone": 6},
    "grow": {"init_associate": 1, "reassociate": 1},
    "flip": {"is_reflex": 1, "_same_side": 2, "_apply_31": 2},
    "hull": {"_oriented_face": 1},
}
HOT_KERNELS = ("init_associate", "reassociate", "label_kernel", "propose_claim", "apply_flips")
VARIANTS = ("original", "guarded", "roundtrip", "filter_only", "outlined", "cone_dispatch", "direct_fp64")
FP64_CONTROLS = (
    "raw_sign",
    "approx_sign",
    "certificate_raw",
    "certificate_exact",
    "serial_exact",
    "norm_exact",
    "norm_outline_cone",
    "zero_on_retry",
)
AUDIT_CAPACITY = 1024


@wp.func
def certificate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    value = geo.orient3d_approx(a, b, c, d)
    delta = wp.max(wp.abs(a - d), wp.max(wp.abs(b - d), wp.abs(c - d)))
    scale = wp.max(delta[0], wp.max(delta[1], delta[2]))
    return _orientation_certificate(value, (scale * scale) * scale)


@wp.func
def rounded_sign(value: wp.float64):
    return int(value > wp.float64(0.0)) - int(value < wp.float64(0.0))


@wp.func
def serial_certificate(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    points = wp.matrix_from_rows(a, b, c, d)
    scale = wp.float64(0.0)
    for i in range(3):
        for k in range(3):
            scale = wp.max(scale, wp.abs(points[i, k] - d[k]))
    return _orientation_certificate(geo.orient3d_approx(a, b, c, d), (scale * scale) * scale)


@wp.func
def norm_exact(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    # The FP64 scalar implementation before the exponent prefilter.
    return _orient3d_f64.sign(_pack_orient3d(a, b, c, d))


def make_audited_side(orient3d, counter_address, record_address):
    counts = wp.uint64(counter_address)
    records = wp.uint64(record_address)

    @wp.func_native("""
        auto counters = reinterpret_cast<unsigned long long*>(counts);
        atomicAdd(counters + 0, 1ULL);
        if (!quick) {
            atomicAdd(counters + 1, 1ULL);
            if (!sign) atomicAdd(counters + 4, 1ULL);
        }
        if (expanded) atomicAdd(counters + 2, 1ULL);
        if (sign == ((raw > 0.0) - (raw < 0.0))) return;
        auto slot = atomicAdd(counters + 3, 1ULL);
        if (slot >= capacity) return;
        double* row = reinterpret_cast<double*>(records) + 15 * slot;
        row[0] = site; row[1] = raw; row[2] = sign;
        for (int k = 0; k < 3; ++k) {
            row[3+k] = a[k]; row[6+k] = b[k]; row[9+k] = c[k]; row[12+k] = d[k];
        }
    """)
    def record(
        counts: wp.uint64,
        records: wp.uint64,
        capacity: int,
        site: int,
        a: wp.vec3d,
        b: wp.vec3d,
        c: wp.vec3d,
        d: wp.vec3d,
        raw: wp.float64,
        sign: int,
        quick: int,
        expanded: bool,
    ):
        pass

    @wp.func(module=orient3d.module)
    def audited(site: int, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
        raw = orient3d(a, b, c, d)
        sign = geo.orient3d(a, b, c, d)
        quick = _orient3d_exponent_certificate(a, b, c, d, geo.orient3d_approx(a, b, c, d))
        expanded = bool(False)
        if quick == 0:
            expanded = geo.orient3d_fast_filter(a, b, c, d).status == int(geo.PredicateStatus.UNCERTAIN)
        record(counts, records, AUDIT_CAPACITY, site, a, b, c, d, raw, sign, quick, expanded)
        return wp.float64(sign)

    return audited


def report_audit(cloud, counts, records, sites):
    calls, retries, expansions, disagreements, zero_retries = map(int, counts.numpy())
    if disagreements > AUDIT_CAPACITY:
        raise RuntimeError(f"Increase AUDIT_CAPACITY to capture all {disagreements} disagreements")
    stats = {
        "cloud": cloud,
        "calls": calls,
        "retries": retries,
        "expansions": expansions,
        "disagreements": disagreements,
        "zero_retries": zero_retries,
    }
    print(json.dumps(stats), flush=True)
    errors = 0
    for site, raw, sign, *coordinates in sorted(records.numpy()[:disagreements].tolist()):
        points = np.reshape(coordinates, (4, 3))
        det = rational_determinant(points, None, lifted=False)
        oracle = int(det > 0) - int(det < 0)
        mismatch = {
            "cloud": cloud,
            "site": sites[int(site)],
            "raw": raw.hex(),
            "warp": int(sign),
            "determinant": str(det),
            "oracle": oracle,
            "points": [[x.hex() for x in row] for row in points],
        }
        print(json.dumps(mismatch), flush=True)
        errors += int(oracle != sign)
    if errors:
        raise AssertionError(f"{errors} Warp signs differ from their rational determinant")


def make_side(orient3d, variant, counter_address):
    """Specialize the downstream sign adapter once when the copied package imports."""
    count = variant in ("count", "count_fp64")
    address = wp.uint64(counter_address)
    if variant == "zero_on_retry":
        # Isolate the cost of retries. The audit counts the nonzero decisions this shortcut loses.
        @wp.func(module=orient3d.module)
        def zero_on_retry(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
            return wp.float64(_orient3d_exponent_certificate(a, b, c, d, geo.orient3d_approx(a, b, c, d)))

        return zero_on_retry
    if variant in FP64_CONTROLS:
        quick = serial_certificate if variant == "serial_exact" else certificate

        @wp.func(module=orient3d.module)
        def control(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
            if wp.static(variant in ("norm_exact", "norm_outline_cone")):
                return wp.float64(norm_exact(a, b, c, d))
            elif wp.static(variant == "raw_sign"):
                return wp.float64(rounded_sign(orient3d(a, b, c, d)))
            elif wp.static(variant == "approx_sign"):
                return wp.float64(rounded_sign(geo.orient3d_approx(a, b, c, d)))
            else:
                sign = quick(a, b, c, d)
                if sign != 0:
                    return wp.float64(sign)
                if wp.static(variant == "certificate_raw"):
                    return wp.float64(rounded_sign(orient3d(a, b, c, d)))
                return wp.float64(norm_exact(a, b, c, d))

        return control
    if count:
        # The profiling run owns the device buffer through the final readback.
        @wp.func_native("atomicAdd(reinterpret_cast<unsigned long long*>(ptr) + bucket, 1ULL);")
        def bump(ptr: wp.uint64, bucket: int):
            pass

    if variant in ("direct_fp64", "count_fp64"):

        @wp.func(module=orient3d.module)
        def direct(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
            if wp.static(count):
                filtered = geo.orient3d_fast_filter(a, b, c, d)
                sign = filtered.sign
                if filtered.status == int(geo.PredicateStatus.UNCERTAIN):
                    bump(address, 2)
                    sign = geo.orient3d_slow_expansion(a, b, c, d)
                else:
                    bump(address, 1)
                raw = orient3d(a, b, c, d)
                if sign != int(raw > wp.float64(0.0)) - int(raw < wp.float64(0.0)):
                    bump(address, 3)
                return wp.float64(sign)
            return wp.float64(geo.orient3d(a, b, c, d))

        return direct

    @wp.func(module=orient3d.module, inline=False if variant == "outlined" else None)
    def guarded(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
        aa, bb, cc, dd = wp.vec3(a), wp.vec3(b), wp.vec3(c), wp.vec3(d)
        if wp.vec3d(aa) == a and wp.vec3d(bb) == b and wp.vec3d(cc) == c and wp.vec3d(dd) == d:
            if wp.static(variant == "roundtrip"):
                return orient3d(wp.vec3d(aa), wp.vec3d(bb), wp.vec3d(cc), wp.vec3d(dd))
            elif wp.static(variant == "filter_only" or count):
                result = geo.orient3d_fast_filter(aa, bb, cc, dd)
                if result.status == int(geo.PredicateStatus.CERTIFIED):
                    if wp.static(count):
                        bump(address, 1)
                    return wp.float64(result.sign)
                if wp.static(count):
                    bump(address, 2)
                    return wp.float64(geo.orient3d_slow_expansion(aa, bb, cc, dd))
                return orient3d(a, b, c, d)
            else:
                return wp.float64(geo.orient3d(aa, bb, cc, dd))
        if wp.static(count):
            bump(address, 0)
        return orient3d(a, b, c, d)

    if variant != "outlined":
        return guarded

    @wp.func(module=orient3d.module)
    def prefilter(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
        # This bound certifies FP32 inputs. For other inputs both branches
        # preserve the downstream adapter's original FP64 determinant sign.
        raw = orient3d(a, b, c, d)
        delta = wp.max(wp.abs(a - d), wp.max(wp.abs(b - d), wp.abs(c - d)))
        m = wp.max(delta[0], wp.max(delta[1], delta[2]))
        if wp.abs(raw) > wp.static(wp.float64(2.0**-40)) * m * m * m:
            return raw
        return guarded(a, b, c, d)

    return prefilter


def make_variant(source, dest, variant, counters, records=None, sites=None):
    package = dest / ("ffprobe_" + variant)
    shutil.copytree(source / "ffhull", package, ignore=shutil.ignore_patterns("__pycache__"))
    if variant == "original":
        return importlib.import_module(package.name + ".hull")
    for module, callers in SIGN_CALLERS.items():
        path = package / (module + ".py")
        src = path.read_text()
        lines = src.splitlines(keepends=True)
        edits = []
        for func in ast.parse(src).body:
            if isinstance(func, ast.FunctionDef) and func.name in callers:
                start, end = func.lineno - 1, func.end_lineno
                original = "".join(lines[start:end])
                calls = [
                    node.func
                    for node in ast.walk(func)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "orient3d"
                ]
                if len(calls) != callers[func.name]:
                    raise ValueError(f"Unexpected sign calls in {module}.{func.name}. Use ffHull a4a56c88.")
                body = lines[start:end]
                for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset), reverse=True):
                    i = call.lineno - 1 - start
                    rest = body[i][call.end_col_offset :]
                    if variant == "audit":
                        if not rest.startswith("("):
                            raise ValueError(f"Unexpected orient3d call syntax in {module}.{func.name}")
                        sites.append(f"{module}.py:{call.lineno} ({func.name})")
                        rest = f"({len(sites) - 1}, " + rest[1:]
                    body[i] = body[i][: call.col_offset] + "side" + rest
                migrated = "".join(body)
                if variant == "cone_dispatch" and func.name == "in_cone":
                    # Every cone determinant contains the constructed center s.
                    migrated = (
                        original.replace("def in_cone(", "def raw_cone(")
                        + "\n@wp.func(inline=False)\n"
                        + migrated.replace("def in_cone(", "def guarded_cone(")
                        + "\n@wp.func\ndef in_cone(s: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d):\n"
                        + "    if wp.vec3d(wp.vec3(s)) == s:\n        return guarded_cone(s, a, b, c, p)\n"
                        + "    return raw_cone(s, a, b, c, p)\n"
                    )
                edits.append((start, end, migrated))
        if len(edits) != len(callers):
            raise ValueError(f"Unexpected {module} source. Use ffHull a4a56c88.")
        for start, end, migrated in reversed(edits):
            lines[start:end] = [migrated]
        src = "".join(lines)
        if module == "predicates":
            start = src.index("@wp.func\ndef " + ("raw_cone" if variant == "cone_dispatch" else "in_cone("))
            address = counters.ptr if variant in ("count", "count_fp64") else 0
            bind = (
                "from tools.experiments.profile_ffhull_predicates import make_side\n"
                f"side = make_side(orient3d, {variant!r}, {address})\n\n"
            )
            if variant == "audit":
                bind = (
                    "from tools.experiments.profile_ffhull_predicates import make_audited_side\n"
                    f"side = make_audited_side(orient3d, {counters.ptr}, {records.ptr})\n\n"
                )
            cone = src[start:]
            if variant == "norm_outline_cone":
                cone = cone.replace("@wp.func\ndef in_cone(", "@wp.func(inline=False)\ndef in_cone(", 1)
            src = src[:start] + bind + cone
        else:
            src = src.replace("import warp as wp", "import warp as wp\nfrom .predicates import side", 1)
        path.write_text(src)
    return importlib.import_module(package.name + ".hull")


def kernel_profile(hull, points, device):
    samples = []
    flip_rounds = []
    for _ in range(5):
        wp.timing_begin(wp.TIMING_KERNEL)
        hull.convex_hull(points, device=device, use_graph=False)
        elapsed = Counter()
        launches = Counter()
        for event in wp.timing_end():
            name = event.name.removeprefix("forward kernel ").rsplit("_", 1)[0]
            elapsed[name] += event.elapsed
            launches[name] += 1
        samples.append(elapsed)
        flip_rounds.append(launches["propose_claim"])
    return {
        "median_kernel_ms": {k: float(np.median([sample[k] for sample in samples])) for k in HOT_KERNELS},
        "flip_rounds": flip_rounds,
    }


def replay_flip_round(modules, points, device, repeats):
    """Time each kernel on the same post-growth topology and pre-launch labels."""
    original = modules["original"]
    mesh, _, _ = original.build_star(points, device=device)
    size = mesh.get_tri_count()
    common = [
        mesh.points,
        mesh.s_idx,
        mesh.tri_v,
        mesh.tri_adj,
        mesh.tri_adj_slot,
        mesh.tri_active,
        mesh.tri_count,
        mesh.vertex_label,
    ]
    proposal = [mesh.tri_claim, mesh.prop_slot, mesh.prop_type]
    initial = wp.clone(mesh.vertex_label)
    wp.launch(original.flip.label_kernel, dim=size, inputs=[*common, mesh.changed], device=device)
    labeled = wp.clone(mesh.vertex_label)
    rng = np.random.default_rng(706)
    results = {}
    for key, labels, tail in (("label_kernel", initial, [mesh.changed]), ("propose_claim", labeled, proposal)):
        samples = {v: [] for v in modules}
        outputs_match = {}
        for rep in range(repeats + 1):
            variants = list(modules)
            if rep:
                rng.shuffle(variants)
            for variant in variants:
                wp.copy(mesh.vertex_label, labels)
                wp.launch(original.flip.reset_flip, dim=size, inputs=[*proposal, mesh.changed], device=device)
                wp.timing_begin(wp.TIMING_KERNEL)
                wp.launch(getattr(modules[variant].flip, key), dim=size, inputs=[*common, *tail], device=device)
                (event,) = wp.timing_end()
                if rep:
                    samples[variant].append(1000.0 * event.elapsed)
                else:
                    outputs = (
                        [array.numpy() for array in (mesh.vertex_label, mesh.changed)]
                        if key == "label_kernel"
                        else [array[:size].numpy() for array in proposal]
                    )
                    if variant == "original":
                        expected = outputs
                    outputs_match[variant] = all(np.array_equal(x, y) for x, y in zip(outputs, expected, strict=True))
        results[key] = {
            "median_us": {v: float(np.median(values)) for v, values in samples.items()},
            "outputs_match_original": outputs_match,
        }
    return {"triangles": size, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffhull", required=True, type=Path)
    parser.add_argument("--hand", type=Path, help="Warpower hand-refined384.npz")
    parser.add_argument(
        "--bunny", action="store_true", help="Include the mesh from Warp's bunny.usd (requires usd-core)"
    )
    parser.add_argument("--mode", choices=("time", "count", "profile", "warmup", "audit", "replay"), default="time")
    parser.add_argument("--variants", choices=VARIANTS + FP64_CONTROLS, nargs="+", default=VARIANTS)
    parser.add_argument("--gaussian-fp64", action="store_true", help="Also run the Gaussian before rounding it to FP32")
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    device = wp.get_device("cuda:0")
    nvrtc = wp.print_diagnostics()["nvrtc"]
    if int(nvrtc.split(".")[0]) < 13:
        parser.error("Select a Warp build with NVRTC 13 or newer")
    clouds = {}
    if args.hand:
        with np.load(args.hand) as data:
            clouds["hand"] = data["points"]
    if args.bunny:
        from pxr import Usd, UsdGeom  # noqa: PLC0415

        from warp.examples import get_asset_directory  # noqa: PLC0415

        stage = Usd.Stage.Open(str(Path(get_asset_directory()) / "bunny.usd"))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/root/bunny"))
        clouds["bunny"] = np.asarray(mesh.GetPointsAttr().Get())
    gaussian = np.random.default_rng(701).normal(size=(8192, 3))
    clouds["gaussian"] = gaussian.astype(np.float32)
    if args.gaussian_fp64:
        clouds["gaussian_fp64"] = gaussian
    counters = wp.zeros(5 if args.mode == "audit" else 4, dtype=wp.uint64, device=device)
    records = wp.empty((AUDIT_CAPACITY, 15), dtype=wp.float64, device=device) if args.mode == "audit" else None
    sites = []
    with tempfile.TemporaryDirectory() as tmp:
        sys.path.insert(0, tmp)
        variants = ("count", "count_fp64") if args.mode == "count" else dict.fromkeys(("original", *args.variants))
        if args.mode == "audit":
            variants = ("audit",)
        modules = {v: make_variant(args.ffhull, Path(tmp), v, counters, records, sites) for v in variants}
        for name, points in clouds.items():
            if args.mode == "replay":
                print(
                    json.dumps({"cloud": name, **replay_flip_round(modules, points, device, args.repeats)}), flush=True
                )
                continue
            truth = np.unique(points[ConvexHull(points).vertices], axis=0)
            ops = {v: partial(m.convex_hull, points, device=device) for v, m in modules.items()}
            for v, run in ops.items():
                counters.zero_()
                faces = run()
                np.testing.assert_array_equal(np.unique(points[np.unique(faces)], axis=0), truth)
                if args.mode == "audit":
                    report_audit(name, counters, records, sites)
                if args.mode == "count":
                    misses, certified, expanded, mismatches = map(int, counters.numpy())
                    stats = {
                        "cloud": name,
                        "variant": v,
                        "raw_fp64": misses,
                        "certified": certified,
                        "expanded": expanded,
                    }
                    if v == "count_fp64":
                        stats["raw_sign_disagreements"] = mismatches
                    print(json.dumps(stats), flush=True)
                if args.mode == "profile":
                    times = kernel_profile(modules[v], points, device)
                    print(json.dumps({"cloud": name, "variant": v, **times}), flush=True)
            if args.mode == "time":
                ms, ratios = time_operations(
                    ops, "original", device, args.repeats, shuffle=True, variant_over_baseline=True
                )
                print(
                    json.dumps({"cloud": name, "vertices": len(truth), "median_ms": ms, "ratios": ratios}), flush=True
                )
        if args.mode == "profile":
            for v, m in modules.items():
                kernels = (
                    m.grow.init_associate,
                    m.grow.reassociate,
                    m.flip.label_kernel,
                    m.flip.propose_claim,
                    m.flip.apply_flips,
                )
                props = {k.key: wp.get_cuda_kernel_properties(k, device) for k in kernels}
                print(json.dumps({"variant": v, "resources": props}), flush=True)


if __name__ == "__main__":
    main()

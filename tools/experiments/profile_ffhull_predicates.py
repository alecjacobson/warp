# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile sign-only substitutions in ffHull a4a56c88 without modifying its checkout.

Run with uv run --with scipy -m tools.experiments.profile_ffhull_predicates.
Use --with usd-core for the bundled bunny and --hand for Warpower's refined hand NPZ.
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


def make_side(orient3d, variant, counter_address):
    """Specialize the downstream sign adapter once when the copied package imports."""
    count = variant in ("count", "count_fp64")
    address = wp.uint64(counter_address)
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


def make_variant(source, dest, variant, counters):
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
                    body[i] = body[i][: call.col_offset] + "side" + body[i][call.end_col_offset :]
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
            src = src[:start] + bind + src[start:]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffhull", required=True, type=Path)
    parser.add_argument("--hand", type=Path, help="Warpower hand-refined384.npz")
    parser.add_argument(
        "--bunny", action="store_true", help="Include the mesh from Warp's bunny.usd (requires usd-core)"
    )
    parser.add_argument("--mode", choices=("time", "count", "profile", "warmup"), default="time")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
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
    counters = wp.zeros(4, dtype=wp.uint64, device=device)
    with tempfile.TemporaryDirectory() as tmp:
        sys.path.insert(0, tmp)
        variants = ("count", "count_fp64") if args.mode == "count" else dict.fromkeys(("original", *args.variants))
        modules = {v: make_variant(args.ffhull, Path(tmp), v, counters) for v in variants}
        for name, points in clouds.items():
            truth = np.unique(points[ConvexHull(points).vertices], axis=0)
            ops = {v: partial(m.convex_hull, points, device=device) for v, m in modules.items()}
            for v, run in ops.items():
                counters.zero_()
                faces = run()
                np.testing.assert_array_equal(np.unique(points[np.unique(faces)], axis=0), truth)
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

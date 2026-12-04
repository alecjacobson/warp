# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare topology signing on retained pseudonormal-tests samples without downloading data."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import warp as wp


@wp.kernel(enable_backward=False)
def topology_kernel(mesh: wp.handle, points: wp.array[wp.vec3], radius: float, output: wp.array2d[float]):
    tid = wp.tid()
    query = wp.mesh_query_point_sign_normal_with_topology(mesh, points[tid], radius)
    output[tid, 0] = float(query.result)
    output[tid, 1] = query.sign
    output[tid, 2] = float(query.face)
    if query.result:
        output[tid, 3] = wp.length(points[tid] - wp.mesh_eval_position(mesh, query.face, query.u, query.v))


@wp.kernel(enable_backward=False)
def normal_kernel(mesh: wp.handle, points: wp.array[wp.vec3], radius: float, output: wp.array2d[float]):
    tid = wp.tid()
    query = wp.mesh_query_point_sign_normal(mesh, points[tid], radius)
    output[tid, 0] = float(query.result)
    output[tid, 1] = query.sign
    output[tid, 2] = float(query.face)
    if query.result:
        output[tid, 3] = wp.length(points[tid] - wp.mesh_eval_position(mesh, query.face, query.u, query.v))


@wp.kernel(enable_backward=False)
def parity_kernel(mesh: wp.handle, points: wp.array[wp.vec3], radius: float, output: wp.array2d[float]):
    tid = wp.tid()
    query = wp.mesh_query_point_sign_parity(mesh, points[tid], radius)
    output[tid, 0] = float(query.result)
    output[tid, 1] = query.sign
    output[tid, 2] = float(query.face)
    if query.result:
        output[tid, 3] = wp.length(points[tid] - wp.mesh_eval_position(mesh, query.face, query.u, query.v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--file-ids", nargs="*")
    parser.add_argument("--performance", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = args.corpus / "results/full-4963"
    comparison = args.corpus / "results/pr2586-warp-cutoff-1e-5-4963/points"
    mesh_dir = args.corpus / ".cache/thingi10k/extracted/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/npz"
    rows = list(csv.DictReader((baseline / "per_model.csv").open()))
    if args.file_ids:
        rows = [row for row in rows if row["file_id"] in args.file_ids]
    rows = rows[args.offset : args.offset + args.limit if args.limit else None]
    wp.init()
    wp.load_module(device=args.device)
    repo = Path(wp.__file__).resolve().parent.parent
    source_files = [
        "warp/native/mesh.h",
        "warp/_src/geometry/pseudonormal.py",
        "warp/_src/types.py",
        "tools/benchmark_mesh_query_point_topology.py",
    ]
    config = {
        "device": args.device,
        "performance": args.performance,
        "sample_count_per_model": 10000,
        "relative_cutoff": 1e-5,
        "corpus": str(args.corpus.resolve()),
        "platform": platform.platform(),
        "base_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True, timeout=10
        ).stdout.strip(),
        "source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in source_files},
        "note": "Sources may have uncommitted changes; source hashes identify the implementation.",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.perf_counter()
    totals = {
        "models": 0,
        "samples": 0,
        "topology": 0,
        "normal": 0,
        "libigl_float": 0,
        "invalid": 0,
        "introduced": 0,
        "resolved": 0,
        "raw_topology": 0,
        "libigl_float_finite_errors": 0,
        "libigl_float_invalid": 0,
        "libigl_float_failures": 0,
        "topology_finite_errors": 0,
    }
    with (args.output / "per_model.jsonl").open("w") as records:
        for index, row in enumerate(rows):
            file_id = row["file_id"]
            with np.load(mesh_dir / f"{file_id}.npz") as arrays:
                vertices, faces = arrays["vertices"], arrays["facets"]
            with np.load(baseline / row["points_file"]) as arrays:
                points, reference, distance = arrays["points"], arrays["sign_w"], arrays["d"]
            with np.load(comparison / f"{file_id}.npz") as arrays:
                # The corpus uses +1 for inside; Warp uses -1.
                old_sign = arrays["warp_sign_p"]
                igl_sign = arrays["igl_float_sign"]
                igl_valid = arrays["igl_float_valid"].astype(bool)
            point_array = wp.array(points, dtype=wp.vec3, device=args.device)
            vertices_array = wp.array(vertices, dtype=wp.vec3, device=args.device)
            indices_array = wp.array(faces.flatten(), dtype=int, device=args.device)
            output = wp.zeros((len(points), 4), device=args.device)
            wp.synchronize_device(args.device)
            before = time.perf_counter()
            mesh = wp.Mesh(vertices_array, indices_array, support_sign_normal_with_topology=True)
            wp.synchronize_device(args.device)
            build_seconds = time.perf_counter() - before
            radius = 2.0 * float(row["bbd"])
            inputs = [mesh.id, point_array, radius, output]
            wp.launch(topology_kernel, len(points), inputs=inputs, device=args.device)
            result = output.numpy()
            new_sign = -result[:, 1]
            away = distance > 1e-5 * float(row["bbd"])
            invalid = result[:, 0] != 1
            new_bad = (new_sign != reference) | invalid
            old_bad = old_sign != reference
            record = {
                "file_id": file_id,
                "faces": len(faces),
                "vertices": len(vertices),
                "samples": len(points),
                "build_seconds": build_seconds,
                "topology": int(np.count_nonzero(new_bad & away)),
                "normal": int(np.count_nonzero(old_bad & away)),
                "libigl_float": int(np.count_nonzero((igl_sign != reference) & away)),
                "libigl_float_finite_errors": int(np.count_nonzero((igl_sign != reference) & igl_valid & away)),
                "libigl_float_invalid": int(np.count_nonzero(~igl_valid & away)),
                "libigl_float_failures": int(np.count_nonzero(((igl_sign != reference) | ~igl_valid) & away)),
                "topology_finite_errors": int(np.count_nonzero(new_bad & ~invalid & away)),
                "invalid": int(invalid.sum()),
                "introduced": int(np.count_nonzero(new_bad & ~old_bad & away)),
                "resolved": int(np.count_nonzero(~new_bad & old_bad & away)),
                "raw_topology": int(new_bad.sum()),
                "max_distance_error_bbd": float(
                    np.max(np.abs(result[~invalid, 3] - distance[~invalid]), initial=0.0) / float(row["bbd"])
                ),
            }
            if np.any(new_bad):
                bad_indices = np.flatnonzero(new_bad)
                np.savez_compressed(
                    args.output / f"{file_id}-failures.npz",
                    indices=bad_indices,
                    result=result[bad_indices],
                    reference=reference[bad_indices],
                    distance=distance[bad_indices],
                    points=points[bad_indices],
                )
            if args.performance:
                timings = {}
                for name, kernel in [
                    ("topology", topology_kernel),
                    ("normal", normal_kernel),
                    ("parity", parity_kernel),
                ]:
                    for _ in range(3):
                        wp.launch(kernel, len(points), inputs=inputs, device=args.device)
                    wp.synchronize_device(args.device)
                    if args.device.startswith("cuda"):
                        with wp.ScopedCapture(device=args.device) as capture:
                            for _ in range(20):
                                wp.launch(kernel, len(points), inputs=inputs, device=args.device)
                        samples = []
                        for _ in range(7):
                            begin = wp.Event(args.device, enable_timing=True)
                            end = wp.Event(args.device, enable_timing=True)
                            wp.record_event(begin)
                            wp.capture_launch(capture.graph)
                            wp.record_event(end)
                            samples.append(wp.get_event_elapsed_time(begin, end) / 20.0)
                    else:
                        samples = []
                        for _ in range(7):
                            before = time.perf_counter()
                            wp.launch(kernel, len(points), inputs=inputs, device=args.device)
                            samples.append((time.perf_counter() - before) * 1000)
                    timings[name] = samples
                record["timings_ms"] = timings
                preprocessing = {}
                for label, topology in [("plain", False), ("topology", True)]:
                    build_samples, refit_samples = [], []
                    for repetition in range(6):
                        wp.synchronize_device(args.device)
                        before = time.perf_counter()
                        measured_mesh = wp.Mesh(
                            vertices_array, indices_array, support_sign_normal_with_topology=topology
                        )
                        wp.synchronize_device(args.device)
                        elapsed_build = (time.perf_counter() - before) * 1000
                        before = time.perf_counter()
                        measured_mesh.refit()
                        wp.synchronize_device(args.device)
                        elapsed_refit = (time.perf_counter() - before) * 1000
                        if repetition:
                            build_samples.append(elapsed_build)
                            refit_samples.append(elapsed_refit)
                        del measured_mesh
                    preprocessing[label] = {"build_ms": build_samples, "refit_ms": refit_samples}
                record["preprocessing"] = preprocessing
            records.write(json.dumps(record) + "\n")
            records.flush()
            totals["models"] += 1
            for key in totals:
                if key != "models":
                    totals[key] += record[key]
            if index % 100 == 0 or index == len(rows) - 1:
                print(index + 1, "/", len(rows), totals, "seconds", round(time.perf_counter() - started, 1), flush=True)
    totals["seconds"] = time.perf_counter() - started
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")


if __name__ == "__main__":
    main()

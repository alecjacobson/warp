# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare mesh sign queries with paired CUDA-event timings and retained or synthetic inputs.

Run under the machine's exclusive GPU admission wrapper. Each invocation is a
bounded batch; use distinct output directories for independent repeats.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import warp as wp


def make_query_kernel(method):
    """Specialize the query while retaining identical inputs and output work."""

    @wp.kernel(enable_backward=False)
    def query_kernel(
        mesh: wp.handle,
        points: wp.array[wp.vec3],
        radius: float,
        epsilon: float,
        rays: int,
        distances: wp.array[float],
        signs: wp.array[int],
        faces: wp.array[int],
        closest_points: wp.array[wp.vec3],
        valid: wp.array[int],
    ):
        index = wp.tid()
        if wp.static(method == "normal"):
            query = wp.mesh_query_point_sign_normal(mesh, points[index], radius, epsilon)
        elif wp.static(method == "parity"):
            query = wp.mesh_query_point_sign_parity(mesh, points[index], radius, rays, 0.1)
        elif wp.static(method == "normal_const"):
            query = wp.mesh_query_point_sign_normal(mesh, points[index], radius)
        elif wp.static(method == "parity_const"):
            query = wp.mesh_query_point_sign_parity(mesh, points[index], radius)
        elif wp.static(method == "topology"):
            query = wp.mesh_query_point_sign_normal_with_topology(mesh, points[index], radius)
        else:
            query = wp.mesh_query_point_no_sign(mesh, points[index], radius)
        valid[index] = int(query.result)
        if query.result:
            closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
            distances[index] = wp.length(points[index] - closest)
            signs[index] = wp.where(query.sign < 0.0, 1, -1)
            faces[index] = query.face
            closest_points[index] = closest
        else:
            distances[index] = 0.0
            signs[index] = 0
            faces[index] = -1
            closest_points[index] = wp.vec3(0.0)

    return query_kernel


QUERY_KERNELS = {
    name: make_query_kernel(name)
    for name in ("normal", "parity", "unsigned", "normal_const", "parity_const", "topology")
}


def cpu_state():
    """Record the CPU quota and throttling counters."""
    return {name: Path("/sys/fs/cgroup", name).read_text().strip() for name in ("cpu.max", "cpu.stat")}


def check_gpu_activity():
    """Defer if another process is visible inside the exclusive lock."""
    records = {}
    for label, command in (
        ("compute_apps", ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv"]),
        ("pmon", ["nvidia-smi", "pmon", "-c", "1"]),
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
        records[label] = result.stdout + result.stderr
    for line in records["pmon"].splitlines():
        fields = line.split()
        if len(fields) > 1 and fields[0].isdigit() and fields[1].isdigit():
            raise RuntimeError("Visible GPU process present; defer the benchmark")
    for line in records["compute_apps"].splitlines()[1:]:
        if line.split(",")[0].strip().isdigit():
            raise RuntimeError("Visible GPU process present; defer the benchmark")
    return records


def timed_graph(graph, device, begin, end):
    """Measure a completed graph replay with CUDA events."""
    wp.record_event(begin)
    wp.capture_launch(graph)
    wp.record_event(end)
    return wp.get_event_elapsed_time(begin, end)


def measure(mesh, points, radius, args, rng):
    """Warm, calibrate, and measure balanced paired rounds on the same mesh."""
    device = mesh.device
    query_points = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
    outputs = {
        name: [wp.empty(len(points), dtype=dtype, device=device) for dtype in (float, int, int, wp.vec3, int)]
        for name in args.methods
    }
    kernels = {}
    inputs = {}
    for name in args.methods:
        kind = {"normal_zero": "normal", "parity3": "parity"}.get(name, name)
        kernels[name] = QUERY_KERNELS[kind]
        inputs[name] = [
            mesh.id,
            query_points,
            radius,
            0.0 if name == "normal_zero" else 1.0e-3,
            3 if name == "parity3" else 1,
        ]
    begin = wp.Event(device, enable_timing=True)
    end = wp.Event(device, enable_timing=True)

    def capture_method(name, launches):
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(launches):
                wp.launch(
                    kernels[name],
                    len(points),
                    inputs=inputs[name],
                    outputs=outputs[name],
                    device=device,
                    block_dim=args.block_dim,
                )
        return capture.graph

    estimates = {}
    validation = {}
    for name in args.methods:
        for _ in range(3):
            wp.launch(
                kernels[name],
                len(points),
                inputs=inputs[name],
                outputs=outputs[name],
                device=device,
                block_dim=args.block_dim,
            )
        values = outputs[name][4].numpy()
        validation[name] = {
            "valid": int(np.count_nonzero(values)),
            "inside": int(np.count_nonzero(outputs[name][1].numpy() == 1)),
        }
        calibration = capture_method(name, 16)
        wp.capture_launch(calibration)
        estimates[name] = timed_graph(calibration, device, begin, end) / 16
    launches = max(4, min(256, math.ceil(args.target_ms / min(estimates.values()))))
    graphs = {name: capture_method(name, launches) for name in args.methods}
    for graph in graphs.values():
        wp.capture_launch(graph)
    samples = {name: [] for name in args.methods}
    orders = []
    for _ in range(args.rounds // 2):
        order = list(rng.permutation(args.methods))
        for ordered in (order, list(reversed(order))):
            orders.append(ordered)
            for name in ordered:
                samples[name].append(timed_graph(graphs[name], device, begin, end) / launches)
    return {
        "samples": len(points),
        "launches_per_graph": launches,
        "timings_ms": samples,
        "medians_ms": {name: float(np.median(values)) for name, values in samples.items()},
        "orders": orders,
        "validation": validation,
    }


def surface_points(vertices, faces, count, offset, rng):
    """Sample triangle area uniformly and offset equally to either side."""
    triangles = vertices[faces]
    cross_edges = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross_edges, axis=1)
    chosen = np.searchsorted(np.cumsum(double_area), rng.random(count) * double_area.sum())
    root = np.sqrt(rng.random(count))
    fraction = rng.random(count)
    bary = np.column_stack((1 - root, root * (1 - fraction), root * fraction))
    result = np.einsum("ij,ijk->ik", bary, triangles[chosen])
    side = np.where(np.arange(count) % 2, -1.0, 1.0)
    result += offset * side[:, None] * cross_edges[chosen] / double_area[chosen, None]
    return result


def cube_mesh(resolution):
    """Tessellate the same unit cube with consistently oriented shared vertices."""
    grid = np.arange(resolution + 1)
    first, second = np.meshgrid(grid, grid, indexing="ij")
    coordinates = []
    triangles = []
    for axis in range(3):
        other = [(axis + 1) % 3, (axis + 2) % 3]
        for side in (0, resolution):
            block = np.zeros((resolution + 1, resolution + 1, 3), dtype=np.int32)
            block[:, :, axis] = side
            block[:, :, other[0]] = first
            block[:, :, other[1]] = second
            start = len(coordinates) * (resolution + 1) ** 2
            indices = np.arange((resolution + 1) ** 2).reshape((resolution + 1, resolution + 1)) + start
            a, b, c, d = (
                indices[:-1, :-1].ravel(),
                indices[1:, :-1].ravel(),
                indices[1:, 1:].ravel(),
                indices[:-1, 1:].ravel(),
            )
            faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
            if side == 0:
                faces = faces[:, [0, 2, 1]]
            coordinates.append(block.reshape((-1, 3)))
            triangles.append(faces)
    vertices, inverse = np.unique(np.concatenate(coordinates), axis=0, return_inverse=True)
    return vertices.astype(np.float64) / resolution, inverse[np.concatenate(triangles)].astype(np.int32)


def torus_mesh(resolution):
    """Tessellate a torus with major radius one and minor radius 0.35."""
    around, tube = 4 * resolution, 2 * resolution
    u, v = np.meshgrid(np.arange(around) * (2 * np.pi / around), np.arange(tube) * (2 * np.pi / tube), indexing="ij")
    vertices = np.stack(
        ((1 + 0.35 * np.cos(v)) * np.cos(u), (1 + 0.35 * np.cos(v)) * np.sin(u), 0.35 * np.sin(v)), axis=-1
    ).reshape((-1, 3))
    ids = np.arange(around * tube).reshape((around, tube))
    a, b, c, d = (
        ids.ravel(),
        np.roll(ids, -1, axis=0).ravel(),
        np.roll(np.roll(ids, -1, axis=0), -1, axis=1).ravel(),
        np.roll(ids, -1, axis=1).ravel(),
    )
    return vertices, np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d)))).astype(np.int32)


def synthetic_meshes():
    """Yield resolution sweeps and a fixed-triangle-count separated-slab sweep."""
    for family, generator, resolutions in (
        ("cube", cube_mesh, (1, 2, 4, 8, 16, 32, 64, 128, 256)),
        ("torus", torus_mesh, (2, 4, 8, 16, 32, 64, 128)),
    ):
        for resolution in resolutions:
            vertices, faces = generator(resolution)
            yield (
                {"file_id": f"{family}-{resolution}", "family": family, "resolution": resolution, "components": 1},
                vertices,
                faces,
            )
    for components, resolution in ((1, 64), (4, 32), (16, 16), (64, 8), (256, 4)):
        base_vertices, base_faces = cube_mesh(resolution)
        vertices = np.tile(base_vertices, (components, 1))
        vertices[:, 0] = (
            0.6 * vertices[:, 0] + np.repeat(np.arange(components), len(base_vertices)) + 0.2
        ) / components
        faces = np.concatenate([base_faces + i * len(base_vertices) for i in range(components)])
        yield (
            {"file_id": f"slabs-{components}", "family": "slabs", "resolution": resolution, "components": components},
            vertices,
            faces,
        )


def corpus_meshes(args):
    """Load original meshes and saved sample sets without downloading or resampling."""
    baseline = args.corpus / "results/full-4963"
    mesh_dir = args.corpus / ".cache/thingi10k/extracted/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/npz"
    with (baseline / "per_model.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if args.file_ids:
        wanted = set(args.file_ids)
        rows = [row for row in rows if row["file_id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("Some requested file IDs are missing")
    rows = rows[args.offset : args.offset + args.limit]
    for row in rows:
        with np.load(mesh_dir / (row["file_id"] + ".npz")) as data:
            vertices, faces = data["vertices"], data["facets"].astype(np.int32)
        with np.load(baseline / row["points_file"]) as data:
            queries = {
                "uniform": data["points"],
                "inside": data["points"][data["sign_w"] == 1],
                "outside": data["points"][data["sign_w"] == -1],
            }
            inside_fraction = float(np.mean(data["sign_w"] == 1))
        metadata = {
            "file_id": row["file_id"],
            "family": "corpus",
            "components": int(row["num_connected_components"]),
            "inside_fraction": inside_fraction,
            "mesh_sha256": row["mesh_sha256"],
        }
        yield metadata, vertices, faces, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("/home/horde/projects/pseudonormal-tests"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("corpus", "synthetic"), default="corpus")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--file-ids", nargs="*")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--block-dim", type=int, default=256)
    parser.add_argument("--constructor", choices=("lbvh", "sah"), default="lbvh")
    parser.add_argument("--winding", action="store_true")
    parser.add_argument(
        "--query-sets", nargs="+", choices=("uniform", "surface", "inside", "outside"), default=["uniform"]
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*QUERY_KERNELS, "normal_zero", "parity3"),
        default=["normal_const", "parity_const", "topology"],
    )
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2:
        parser.error("rounds must be even and at least four")
    args.output.mkdir(parents=True, exist_ok=False)
    activity = check_gpu_activity()
    before = cpu_state()
    wp.init()
    device = wp.get_device("cuda:0")
    wp.load_module(device=device, block_dim=args.block_dim)
    root = Path(__file__).resolve().parent.parent
    configuration = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip(),
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                root / "warp/native/mesh.h",
                root / "warp/_src/types.py",
                root / "warp/_src/geometry/pseudonormal.py",
            )
        },
        "gpu": device.name,
        "architecture": device.arch,
        "platform": platform.platform(),
        "activity": activity,
        "gpu_lock": "exclusive cooperative machine lock; MIG process visibility cannot establish hardware-wide isolation",
        "cpu_before": before,
        "protocol": "Identical five output arrays, same mesh and FP32 points; warmed CUDA graphs; balanced reverse-order pairs; CUDA events; setup excluded",
    }
    (args.output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    if args.mode == "corpus":
        meshes = corpus_meshes(args)
    else:
        meshes = ((metadata, vertices, faces, {}) for metadata, vertices, faces in synthetic_meshes())
    started = time.perf_counter()
    count = 0
    with (args.output / "results.jsonl").open("w") as stream:
        for metadata, vertices, faces, queries in meshes:
            lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            bbd = float(np.linalg.norm(upper - lower))
            metadata.update(
                faces=len(faces),
                vertices=len(vertices),
                bbd=bbd,
                bbox_aspect=float(np.max(upper - lower) / np.min(upper - lower)),
            )
            identifier = int(metadata["file_id"]) if args.mode == "corpus" else 12345
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, identifier]))
            timing_rng = np.random.default_rng(np.random.SeedSequence([args.seed, identifier, 1]))
            mesh = wp.Mesh(
                wp.array(vertices, dtype=wp.vec3, device=device),
                wp.array(faces.ravel(), dtype=int, device=device),
                bvh_constructor=args.constructor,
                support_winding_number=args.winding,
                support_sign_normal_with_topology="topology" in args.methods,
            )
            for query_set in args.query_sets:
                if query_set == "surface":
                    points = surface_points(vertices, faces, args.samples, 1e-4 * bbd, rng)
                elif args.mode == "synthetic":
                    if query_set != "uniform":
                        raise ValueError("Synthetic sweeps support uniform and surface query sets")
                    points = rng.uniform(lower, upper, size=(args.samples, 3))
                else:
                    points = queries[query_set]
                    if len(points) == 0:
                        stream.write(
                            json.dumps({**metadata, "query_set": query_set, "skipped": "empty saved query cohort"})
                            + "\n"
                        )
                        continue
                    if len(points) != args.samples:
                        points = points[rng.integers(len(points), size=args.samples)]
                result = measure(mesh, points, 2 * bbd, args, timing_rng)
                record = {
                    **metadata,
                    "query_set": query_set,
                    "points_sha256": hashlib.sha256(np.asarray(points, dtype=np.float32).tobytes()).hexdigest(),
                    **result,
                }
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                count += 1
                if count % 32 == 0 or args.mode == "synthetic":
                    print(
                        json.dumps(
                            {
                                "records": count,
                                "file_id": metadata["file_id"],
                                "query_set": query_set,
                                "medians_ms": result["medians_ms"],
                                "elapsed_seconds": time.perf_counter() - started,
                            }
                        ),
                        flush=True,
                    )
            del mesh
    wp.synchronize_device(device)
    summary = {"records": count, "elapsed_seconds": time.perf_counter() - started, "cpu_after": cpu_state()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

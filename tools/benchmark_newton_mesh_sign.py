# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure Newton mesh-sign call sites on controlled synthetic geometry.

Run under an exclusive GPU lock, passing an existing Newton checkout. Kernel
bodies are taken directly from that checkout; cloned globals replace only the
sign-query helper. This is a kernel benchmark, not a complete simulation.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from benchmark_mesh_sign_methods import (
    check_gpu_activity,
    cpu_state,
    cube_mesh,
    surface_points,
    timed_graph,
    torus_mesh,
)

import warp as wp


def clone_python(function, replacements):
    """Keep the original source and bytecode while substituting selected globals."""
    cloned = types.FunctionType(
        function.__code__,
        function.__globals__ | replacements,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    cloned.__annotations__ = function.__annotations__.copy()
    cloned.__qualname__ = function.__qualname__
    return cloned


def clone_func(function, replacements):
    return wp.func(clone_python(function.func, replacements), module="unique")


def clone_kernel(kernel, replacements):
    return wp.kernel(clone_python(kernel.func, replacements), module="unique", enable_backward=False)


@wp.func
def topology_dispatch(mesh: wp.uint64, point: wp.vec3, max_dist: float, sign_method: int):
    if sign_method == 1:
        return wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    return wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)


@wp.func_native("return threadIdx.x & 31;")
def cuda_lane() -> int: ...


@wp.func_native("""
const unsigned mask = __activemask();
const int leader = (threadIdx.x & 31) & ~(lanes - 1);
return wp::vec2i(__shfl_sync(mask, value[0], leader), __shfl_sync(mask, value[1], leader));
""")
def broadcast_sign(value: wp.vec2i, lanes: int) -> wp.vec2i: ...


@wp.func
def topology_partition_sign(
    mesh_id: wp.uint64, point: wp.vec3, radius: float, recovery_radius: float, lanes: int, parity: bool
) -> wp.vec2i:
    sign = int(0)
    recovery_face = int(-1)
    if (cuda_lane() & (lanes - 1)) == 0:
        query = topology_dispatch(mesh_id, point, radius, int(parity))
        if not query.result:
            query = topology_dispatch(mesh_id, point, recovery_radius, int(parity))
            if query.result and query.sign < 0.0:
                recovery_face = query.face
        if query.result:
            sign = -1 if query.sign < 0.0 else 1
    return broadcast_sign(wp.vec2i(sign, recovery_face), lanes)


@wp.func
def topology_distance(mesh: wp.uint64, point: wp.vec3, max_dist: wp.float32):
    query = wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        return query.sign * wp.length(closest - point)
    return max_dist


def sample_kernel(sample):
    @wp.kernel(module="unique", enable_backward=False)
    def sample_sdf_kernel(
        mesh: wp.uint64,
        points: wp.array[wp.vec3],
        radius: float,
        method: int,
        boundaries: wp.array[wp.uint8],
        result: wp.array[wp.vec4],
    ):
        i = wp.tid()
        distance, gradient = sample(mesh, points[i], radius, method, boundaries, 0)
        result[i] = wp.vec4(distance, gradient[0], gradient[1], gradient[2])

    return sample_sdf_kernel


def make_kernels():
    from newton._src.geometry import kernels, sdf_contact, sdf_texture, soft_contacts_mesh  # noqa: PLC0415

    query = clone_func(sdf_contact._query_mesh_sdf, {"mesh_query_point_sign": topology_dispatch})
    sample = clone_func(sdf_contact.sample_sdf_grad_using_mesh, {"_query_mesh_sdf": query})
    original_particle = clone_kernel(kernels.create_soft_contacts, {})
    original_vertex = clone_kernel(soft_contacts_mesh._detect_mesh_vertex_contacts, {})
    original_sample = sample_kernel(sdf_contact.sample_sdf_grad_using_mesh)
    modified_factory = clone_python(
        sdf_texture._create_source_kernels.__wrapped__, {"get_distance_to_mesh_normal": topology_distance}
    )
    bake_normal = sdf_texture._create_source_kernels(0, sdf_texture.SIGN_MODE_NORMAL)
    bake_parity = sdf_texture._create_source_kernels(0, sdf_texture.SIGN_MODE_PARITY)
    bake_topology = modified_factory(0, sdf_texture.SIGN_MODE_NORMAL)
    return {
        "particle_contacts": {
            "normal": original_particle,
            "parity": original_particle,
            "topology": clone_kernel(kernels.create_soft_contacts, {"mesh_query_point_sign": topology_dispatch}),
        },
        "surface_vertex_contacts": {
            "normal": original_vertex,
            "parity": original_vertex,
            "topology": clone_kernel(
                soft_contacts_mesh._detect_mesh_vertex_contacts, {"_mesh_partition_sign": topology_partition_sign}
            ),
        },
        "sdf_distance_gradient": {
            "normal": original_sample,
            "parity": original_sample,
            "topology": sample_kernel(sample),
        },
        "sdf_coarse_grid": {
            "normal": bake_normal.build_coarse_sdf_kernel,
            "parity": bake_parity.build_coarse_sdf_kernel,
            "topology": bake_topology.build_coarse_sdf_kernel,
        },
    }


def sheet_mesh(resolution, folded):
    x, y = np.meshgrid(np.linspace(0, 1, resolution + 1), np.linspace(0, 1, resolution + 1), indexing="ij")
    z = 0.4 * np.abs(x - 0.5) if folded else np.zeros_like(x)
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    ids = np.arange(len(vertices)).reshape(x.shape)
    a, b, c, d = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
    return vertices, np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d)))).astype(np.int32)


def make_case(kind, mesh, points, radius, method, grid_size):
    from newton._src.geometry.flags import MeshProperties, ShapeFlags  # noqa: PLC0415
    from newton._src.geometry.sdf_contact import compute_mesh_boundary_flags  # noqa: PLC0415
    from newton._src.geometry.types import GeoType  # noqa: PLC0415
    from newton._src.utils.heightfield import HeightfieldData  # noqa: PLC0415

    count = len(points)
    vertices = mesh.points.numpy()
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    strategy = 1 if method == "parity" else 0
    properties = int(MeshProperties.WATERTIGHT) if method == "parity" else 0

    def array(data, dtype):
        return wp.array(data, dtype=dtype, device=mesh.device)

    def empty(size, dtype):
        return wp.zeros(size, dtype=dtype, device=mesh.device)

    if kind == "sdf_coarse_grid":
        extent = upper - lower
        padding = 0.05 * np.linalg.norm(extent)
        minimum = lower - padding
        spacing = (extent + 2 * padding) / (grid_size - 1)
        output = empty(grid_size**3, float)
        arguments = [
            mesh.id,
            int(GeoType.MESH),
            wp.vec3(1.0),
            output,
            wp.vec3(minimum),
            wp.vec3(spacing / 8),
            8,
            grid_size,
            grid_size,
            grid_size,
            0.5,
        ]
        return grid_size**3, arguments, None, output.numpy

    query_points = array(points, wp.vec3)
    if kind == "sdf_distance_gradient":
        boundaries = array(compute_mesh_boundary_flags(mesh), wp.uint8)
        output = empty(count, wp.vec4)
        return count, [mesh.id, query_points, radius, strategy, boundaries, output], None, output.numpy

    pairs = array(np.column_stack((np.arange(count), np.zeros(count))), wp.vec2i)
    radii = array(np.full(count, radius), float)
    transforms = array([[0, 0, 0, 0, 0, 0, 1]], wp.transform)
    body = array([-1], int)
    flags = array([int(ShapeFlags.COLLIDE_PARTICLES)], int)
    scale = array([[1, 1, 1]], wp.vec3)
    mesh_ids = array([mesh.id], wp.uint64)
    mesh_properties = array([properties], int)
    margin = array([0], float)
    if kind == "particle_contacts":
        contact_count = empty(1, int)
        outputs = [
            contact_count,
            empty(count, int),
            empty(count, wp.vec3i),
            empty(count, wp.vec3),
            empty(count, int),
            empty(count, wp.vec3),
            empty(count, wp.vec3),
            empty(count, wp.vec3),
            empty(count, int),
        ]
        arguments = [
            pairs,
            query_points,
            radii,
            array(np.ones(count), int),
            array(np.zeros(count), int),
            transforms,
            transforms,
            body,
            array([int(GeoType.MESH)], int),
            scale,
            mesh_ids,
            mesh_properties,
            array([0], int),
            array([lower], wp.vec3),
            array([upper], wp.vec3),
            margin,
            0.0,
            margin,
            count,
            flags,
            array([-1], int),
            empty(0, HeightfieldData),
            empty(0, float),
            False,
            *outputs,
        ]

        def result():
            size = int(contact_count.numpy()[0])
            if size > count:
                raise ValueError("Particle contact buffer overflow")
            indices = outputs[1].numpy()[:size]
            normals = outputs[7].numpy()[:size]
            order = np.argsort(indices)
            return np.column_stack((indices[order], normals[order]))

        return count, arguments, contact_count, result

    capacity = count * 128
    contact_count = empty(1, wp.int64)
    features = empty(capacity, wp.vec3i)
    shapes = empty(capacity, int)
    arguments = [
        pairs,
        5,
        query_points,
        radii,
        transforms,
        transforms,
        body,
        flags,
        scale,
        mesh_ids,
        mesh_properties,
        array([lower], wp.vec3),
        array([upper], wp.vec3),
        margin,
        0.0,
        capacity,
        contact_count,
        features,
        shapes,
    ]

    def result():
        size = int(contact_count.numpy()[0])
        if size > capacity:
            raise ValueError("Surface contact buffer overflow")
        values = features.numpy()[:size]
        return values[np.lexsort(values.T[::-1])]

    return 32 * count, arguments, contact_count, result


def measure(kind, kernels, mesh, points, radius, args, rng):
    cases = {name: make_case(kind, mesh, points, radius, name, args.grid_size) for name in kernels}
    begin = wp.Event(mesh.device, enable_timing=True)
    end = wp.Event(mesh.device, enable_timing=True)

    def launch(name):
        dimension, arguments, counter, _ = cases[name]
        if counter is not None:
            counter.zero_()
        block_dim = 64 if kind == "surface_vertex_contacts" else 256
        wp.launch(kernels[name], dimension, inputs=arguments, block_dim=block_dim, device=mesh.device)

    def capture(name, repeats):
        with wp.ScopedCapture(device=mesh.device) as scope:
            for _ in range(repeats):
                launch(name)
        return scope.graph

    validation = {}
    results = {}
    estimates = {}
    for name in kernels:
        for _ in range(3):
            launch(name)
        results[name] = cases[name][3]()
        calibration = capture(name, 16)
        wp.capture_launch(calibration)
        estimates[name] = timed_graph(calibration, mesh.device, begin, end) / 16
    baseline = results["normal"]
    for name, values in results.items():
        same_shape = values.shape == baseline.shape
        sign_disagreements = None
        if same_shape and kind in ("sdf_coarse_grid", "sdf_distance_gradient"):
            distances = values if values.ndim == 1 else values[:, 0]
            baseline_distances = baseline if baseline.ndim == 1 else baseline[:, 0]
            # Exclude exact surface samples and their floating-point neighborhood.
            away = np.abs(baseline_distances) > 1.0e-6
            sign_disagreements = int(np.count_nonzero(away & (np.signbit(distances) != np.signbit(baseline_distances))))
        validation[name] = {
            "rows": len(values),
            "nonfinite_values": int(np.count_nonzero(~np.isfinite(values))),
            "same_shape_as_normal": same_shape,
            "different_rows": int(np.count_nonzero(np.any(np.abs(values - baseline) > 1.0e-4, axis=1)))
            if same_shape and values.ndim == 2
            else None,
            "sign_disagreements": sign_disagreements,
        }
    repeats = max(4, min(256, math.ceil(2.0 / min(estimates.values()))))
    graphs = {name: capture(name, repeats) for name in kernels}
    for graph in graphs.values():
        wp.capture_launch(graph)
    samples = {name: [] for name in kernels}
    orders = []
    for _ in range(args.rounds // 2):
        order = list(rng.permutation(list(kernels)))
        for ordering in (order, list(reversed(order))):
            orders.append(ordering)
            for name in ordering:
                samples[name].append(timed_graph(graphs[name], mesh.device, begin, end) / repeats)
    return {
        "timings_ms": samples,
        "medians_ms": {name: float(np.median(times)) for name, times in samples.items()},
        "validation": validation,
        "orders": orders,
        "launches_per_graph": repeats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--newton", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=32)
    parser.add_argument("--samples", type=int, nargs="+", default=[1024, 16384])
    parser.add_argument("--grid-size", type=int, default=33)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--order-seed", type=int, default=48219)
    parser.add_argument("--shapes", nargs="+", default=["sheet", "folded", "cube", "torus"])
    parser.add_argument(
        "--kinds",
        nargs="+",
        default=["particle_contacts", "surface_vertex_contacts", "sdf_distance_gradient", "sdf_coarse_grid"],
    )
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2:
        raise ValueError("Use an even number of rounds, at least four")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.newton.resolve()))
    activity = check_gpu_activity()
    before = cpu_state()
    wp.init()
    device = wp.get_device("cuda:0")
    kernels = make_kernels()
    root = args.newton / "newton/_src/geometry"
    metadata = {
        "newton_commit": subprocess.check_output(
            ["git", "-C", str(args.newton), "rev-parse", "HEAD"], text=True
        ).strip(),
        "warp_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "gpu": device.name,
        "gpu_activity": activity,
        "cpu_before": before,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rng = np.random.default_rng(args.order_seed)
    point_rng = np.random.default_rng(9283)
    started = time.perf_counter()
    with (args.output / "results.jsonl").open("w") as output:
        for shape in args.shapes:
            if shape in ("sheet", "folded"):
                vertices, faces = sheet_mesh(args.resolution, shape == "folded")
            elif shape == "cube":
                vertices, faces = cube_mesh(args.resolution)
            elif shape == "torus":
                vertices, faces = torus_mesh(args.resolution)
            else:
                raise ValueError(f"Unknown shape {shape}")
            with wp.ScopedDevice(device):
                mesh = wp.Mesh(
                    points=wp.array(vertices, dtype=wp.vec3),
                    indices=wp.array(faces.ravel(), dtype=int),
                    support_sign_normal_with_topology=True,
                    bvh_constructor="lbvh",
                )
                radius = float(0.002 * np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
                for kind in args.kinds:
                    for count in [args.grid_size**3] if kind == "sdf_coarse_grid" else args.samples:
                        for distribution in ["grid"] if kind == "sdf_coarse_grid" else ["near", "mixed"]:
                            points = surface_points(vertices, faces, count, radius * 0.5, point_rng)
                            if distribution == "mixed":
                                points[count // 2 :] = surface_points(
                                    vertices, faces, count - count // 2, radius * 2.0, point_rng
                                )
                            result = measure(kind, kernels[kind], mesh, points, radius, args, rng)
                            record = {
                                "shape": shape,
                                "faces": len(faces),
                                "samples": count,
                                "radius": radius,
                                "kind": kind,
                                "distribution": distribution,
                                **result,
                            }
                            output.write(json.dumps(record) + "\n")
                            output.flush()
                            print(shape, kind, count, distribution, result["medians_ms"], flush=True)
    (args.output / "summary.json").write_text(
        json.dumps({"cpu_after": cpu_state(), "elapsed_seconds": time.perf_counter() - started}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare real Newton examples in a disposable, pinned checkout under a GPU lock.

The source patch replaces mesh signing and enables adjacency; geometry, boundary
corrections, solver settings, and contact capacities remain those of the examples.
Run baseline before topology so matched-state timings can load its checkpoints.
Use bolt_topology to change only the nut/bolt example's bolt bake; optionally
preserve its original collision-edge filtering to isolate the query substitution.
Weld exactly coincident bolt vertices with --weld-bolt; retain the nut unchanged.
"""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmark_mesh_sign_methods import check_gpu_activity, cpu_state, timed_graph

import warp as wp

NEWTON_REVISION = "45916101008ed9c39637c09f84c911bcfd506465"
EXAMPLES = {
    "bear_cloth": ("vbd.example_vbd_soft_rigid_contact", 300, []),
    "bear_rigid": ("vbd.example_vbd_rigid_rigid_contact", 300, []),
    "style3d": ("cloth.example_cloth_style3d", 100, []),
    "gripper": ("vbd.example_vbd_gripper_soft_grid", 360, ["--finger-mesh"]),
    "rj45": ("contacts.example_contacts_rj45_plug", 100, []),
    "nut_bolt": ("contacts.example_nut_bolt_sdf", 120, ["--solver", "xpbd", "--world-count", "1"]),
}
SOURCE_FILES = [
    f"newton/_src/geometry/{name}" for name in ("kernels.py", "soft_contacts_mesh.py", "types.py", "sdf_utils.py")
] + ["newton/examples/contacts/example_nut_bolt_sdf.py"]

PARTITION_SIGN = '''@wp.func_native("""
#if defined(__CUDA_ARCH__)
return threadIdx.x & 31;
#else
return 0;
#endif
""")
def _topology_lane() -> int:
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const unsigned mask = __activemask();
const int leader = (threadIdx.x & 31) & ~(lanes - 1);
return wp::vec2i(__shfl_sync(mask, value[0], leader), __shfl_sync(mask, value[1], leader));
#else
return value;
#endif
""")
def _topology_broadcast(value: wp.vec2i, lanes: int) -> wp.vec2i:
    ...


@wp.func
def _mesh_partition_sign(
    mesh_id: wp.uint64, point: wp.vec3, radius: float, recovery_radius: float, lanes: int, parity: bool
) -> wp.vec2i:
    sign = int(0)
    recovery_face = int(-1)
    if (_topology_lane() & (lanes - 1)) == 0:
        query = wp.mesh_query_point_sign_normal_with_topology(mesh_id, point, radius)
        if not query.result:
            query = wp.mesh_query_point_sign_normal_with_topology(mesh_id, point, recovery_radius)
            if query.result and query.sign < 0.0:
                recovery_face = query.face
        if query.result:
            sign = -1 if query.sign < 0.0 else 1
    return _topology_broadcast(wp.vec2i(sign, recovery_face), lanes)


'''


def prepare_source(root, mode, preserve_sdf_edge_policy=False, weld_bolt=False):
    """Restore this study's source files from the pin, then apply the requested variant."""
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != NEWTON_REVISION:
        raise ValueError(f"Expected Newton {NEWTON_REVISION}, got {head}")
    manifest_path = root / ".topology-sign-benchmark-files.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    updates = {}
    for relative in SOURCE_FILES:
        name = Path(relative).name
        source = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{relative}"], text=True)
        current = (root / relative).read_text()
        if current != source and hashlib.sha256(current.encode()).hexdigest() != previous.get(relative):
            raise ValueError(f"Refusing to overwrite changes outside this benchmark: {relative}")
        if mode == "topology":
            if name == "kernels.py":
                old = """    if sign_method == MeshSignMethod.PARITY:
        return wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    return wp.mesh_query_point_sign_normal(mesh, point, max_dist)"""
                if source.count(old) != 1:
                    raise ValueError("Runtime dispatcher source changed")
                source = source.replace(
                    old, "    return wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)"
                )
                source = source.replace(
                    "res = wp.mesh_query_point_sign_parity(mesh, point, max_dist)",
                    "res = wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)",
                )
            elif name == "soft_contacts_mesh.py":
                start = source.index('@wp.func_native("""\nint sign = 0;')
                end = source.index('@wp.func_native("""', start + 1)
                source = source[:start] + PARTITION_SIGN + source[end:]
            elif name == "types.py":
                old = "mesh = wp.Mesh(points=pos, velocities=vel, indices=indices, bvh_constructor=bvh_constructor)"
                if source.count(old) != 1:
                    raise ValueError("Mesh finalization source changed")
                source = source.replace(
                    old,
                    "mesh = wp.Mesh(points=pos, velocities=vel, indices=indices, bvh_constructor=bvh_constructor, support_sign_normal_with_topology=True)",
                )
            elif name == "sdf_utils.py":
                source = source.replace(
                    "tex_mesh = wp.Mesh(points=pos, indices=indices)",
                    "tex_mesh = wp.Mesh(points=pos, indices=indices, support_sign_normal_with_topology=True)",
                )
                source = source.replace(
                    "res = wp.mesh_query_point_sign_normal(mesh, point, max_dist)",
                    "res = wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)",
                )
        elif mode == "bolt_topology" and name == "sdf_utils.py":
            # Leave runtime queries and the nut's winding bake unchanged.
            query_method = "parity" if preserve_sdf_edge_policy else "normal"
            if (
                source.count("tex_mesh = wp.Mesh(points=pos, indices=indices)") != 1
                or source.count(f"res = wp.mesh_query_point_sign_{query_method}(mesh, point, max_dist)") != 1
            ):
                raise ValueError("SDF construction or distance-query source changed")
            source = source.replace(
                "tex_mesh = wp.Mesh(points=pos, indices=indices)",
                f'tex_mesh = wp.Mesh(points=pos, indices=indices, support_sign_normal_with_topology=sign_method_resolved == "{query_method}")',
            )
            source = source.replace(
                f"res = wp.mesh_query_point_sign_{query_method}(mesh, point, max_dist)",
                "res = wp.mesh_query_point_sign_normal_with_topology(mesh, point, max_dist)",
            )
        if weld_bolt and name == "example_nut_bolt_sdf.py":
            old = "    mesh = newton.Mesh(vertices, indices)"
            if source.count(old) != 1:
                raise ValueError("Nut/bolt mesh loading source changed")
            source = source.replace(
                old,
                """    if Path(mesh_file).name == "factory_bolt_m20_loose.obj":
        vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
        indices = np.asarray(inverse[indices], dtype=np.int32)

"""
                + old,
            )
        updates[relative] = source
    for relative, source in updates.items():
        (root / relative).write_text(source)
    manifest_path.write_text(
        json.dumps({path: hashlib.sha256(source.encode()).hexdigest() for path, source in updates.items()})
    )
    return subprocess.check_output(["git", "-C", str(root), "diff", "--", *SOURCE_FILES], text=True)


def state_arrays(state):
    """Read positions and velocities used by the collision pipeline."""
    return {
        name: value.numpy()
        for name in ("body_q", "body_qd", "particle_q", "particle_qd")
        if (value := getattr(state, name, None)) is not None
    }


def summarize_state(arrays):
    summary = {}
    for name, values in arrays.items():
        summary[name] = {"shape": list(values.shape), "finite": bool(np.isfinite(values).all())}
        if len(values):
            summary[name].update(minimum=values.min(axis=0).tolist(), maximum=values.max(axis=0).tolist())
    return summary


def timing_summary(records):
    totals = defaultdict(float)
    calls = defaultdict(int)
    for record in records:
        totals[record.name] += record.elapsed
        calls[record.name] += 1
    return {name: {"ms": value, "calls": calls[name]} for name, value in totals.items()}


def mesh_summary(mesh):
    """Audit the actual imported index topology without repairing it."""
    faces = np.asarray(mesh.indices).reshape(-1, 3)
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    orientation = np.bincount(inverse, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(faces),
        "watertight": bool(mesh.is_watertight),
        "indexed_boundary_edges": int(np.count_nonzero(counts == 1)),
        "indexed_nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "inconsistent_paired_edges": int(np.count_nonzero((counts == 2) & (orientation != 0))),
        "vertices_sha256": hashlib.sha256(np.asarray(mesh.vertices).tobytes()).hexdigest(),
        "indices_sha256": hashlib.sha256(faces.tobytes()).hexdigest(),
        "triangle_positions_sha256": hashlib.sha256(np.asarray(mesh.vertices)[faces].tobytes()).hexdigest(),
    }


def profile_sign_kernels(pipeline, state, contacts, rounds):
    """Time signing-containing kernels inside a captured, complete collision pass."""
    names = {
        "create_soft_contacts",
        "_detect_mesh_vertex_contacts",
        "_detect_mesh_face_contacts",
        "_detect_mesh_edge_contacts",
        "_detect_mesh_edge_penetrations",
        "_evaluate_mesh_contacts",
        "mesh_sdf_collision_kernel",
        "mesh_sdf_collision_global_reduce_kernel",
    }
    pairs = []
    originals = {name: getattr(wp, name) for name in ("launch", "launch_tiled")}
    depth = 0

    def wrap(original):
        def measured(*args, **kwargs):
            nonlocal depth
            kernel = kwargs.get("kernel", args[0] if args else None)
            name = kernel.func.__name__ if kernel is not None else ""
            selected = name in names and depth == 0
            if selected:
                start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
                pairs.append((name, start, end))
                wp.record_event(start)
            depth += 1
            try:
                output = original(*args, **kwargs)
            finally:
                depth -= 1
            if selected:
                wp.record_event(end)
            return output

        return measured

    try:
        for name, original in originals.items():
            setattr(wp, name, wrap(original))
        with wp.ScopedCapture() as capture:
            pipeline.collide(state, contacts)
    finally:
        for name, original in originals.items():
            setattr(wp, name, original)
    if not pairs:
        return {"observed": False, "samples_ms": [], "median_sum_ms": 0.0, "kernel_calls": []}
    wp.capture_launch(capture.graph)
    samples = []
    for _ in range(rounds):
        wp.capture_launch(capture.graph)
        totals = defaultdict(float)
        for name, start, end in pairs:
            totals[name] += float(wp.get_event_elapsed_time(start, end))
        samples.append(dict(totals))
    return {
        "observed": True,
        "samples_ms": samples,
        "median_sum_ms": float(np.median([sum(sample.values()) for sample in samples])),
        "kernel_calls": [name for name, _, _ in pairs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--newton", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "topology", "bolt_topology"), required=True)
    parser.add_argument("--example", choices=EXAMPLES, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--reference-output", type=Path, help="Immutable baseline checkpoint directory for repeats.")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--launches", type=int, default=20)
    parser.add_argument("--bake-repeats", type=int, default=2)
    parser.add_argument(
        "--preserve-sdf-edge-policy", action="store_true", help="Keep the bolt's original collision-edge filtering."
    )
    parser.add_argument(
        "--weld-bolt", action="store_true", help="Merge exactly coincident bolt vertices before baking."
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "bolt_topology" and args.example != "nut_bolt":
        parser.error("bolt_topology requires --example nut_bolt")
    if args.preserve_sdf_edge_policy and args.mode != "bolt_topology":
        parser.error("--preserve-sdf-edge-policy requires --mode bolt_topology")
    if args.weld_bolt and (args.example != "nut_bolt" or args.mode not in ("baseline", "bolt_topology")):
        parser.error("--weld-bolt requires --example nut_bolt and --mode baseline or bolt_topology")
    args.newton = args.newton.resolve()
    args.output = args.output.resolve()
    reference_output = args.reference_output.resolve() if args.reference_output else args.output
    args.output.mkdir(parents=True, exist_ok=True)
    patch = prepare_source(args.newton, args.mode, args.preserve_sdf_edge_policy, args.weld_bolt)
    (args.output / f"{args.mode}.patch").write_text(patch)
    if args.prepare_only:
        return
    sys.path.insert(0, str(args.newton))
    result = {
        "example": args.example,
        "mode": args.mode,
        "newton_revision": NEWTON_REVISION,
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "gpu_activity": check_gpu_activity(),
        "cpu_before": cpu_state(),
        "bakes": [],
        "reference_output": str(reference_output),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "topology_bake_sign_method": (
            "auto" if args.preserve_sdf_edge_policy else "normal" if args.mode != "baseline" else None
        ),
        "preserve_sdf_edge_policy": args.preserve_sdf_edge_policy,
        "weld_bolt": args.weld_bolt,
    }
    out = args.output / f"{args.example}-{args.mode}.json"
    try:
        wp.init()
        wp.set_device("cuda:0")
        result["device"] = wp.get_device().name
        import newton  # noqa: PLC0415
        import newton.examples  # noqa: PLC0415
        import newton.utils  # noqa: PLC0415
        import newton.viewer  # noqa: PLC0415

        if args.assets:
            # Use the same pinned files, predownloaded outside the exclusive window.
            assets = args.assets.resolve()
            newton.utils.download_asset = lambda name, **kwargs: assets / name
            newton.examples.download_external_git_folder = lambda *a, **kwargs: assets / "factory_nut_bolt"

        original_build_sdf = newton.Mesh.build_sdf

        def measured_build_sdf(mesh, *positional, **keywords):
            # Disable disk cache in both variants; otherwise a hit skips the work being compared.
            keywords["cache_dir"] = None
            is_bolt = args.example == "nut_bolt" and len(result["bakes"]) == 0
            if args.example == "nut_bolt":
                expected_triangles = 36758 if is_bolt else 14872
                if len(mesh.indices) // 3 != expected_triangles or bool(mesh.is_watertight) != is_bolt:
                    raise ValueError("Nut/bolt import or construction order changed")
            topology_bake = args.mode == "topology" or (args.mode == "bolt_topology" and is_bolt)
            if topology_bake and not args.preserve_sdf_edge_policy:
                # Match Newton's normal-bake edge policy as well as its sign queries.
                keywords["sign_method"] = "normal"
            record = {
                "triangles": len(mesh.indices) // 3,
                "vertices": len(mesh.vertices),
                "watertight": bool(mesh.is_watertight),
                "sign_query": "topology" if topology_bake else "parity" if mesh.is_watertight else "winding",
                "samples": [],
            }
            if args.example == "nut_bolt":
                record["part"] = "bolt" if is_bolt else "nut"
            for iteration in range(args.bake_repeats + 1):
                if iteration:
                    mesh.clear_sdf()
                start = time.perf_counter()
                wp.timing_begin(wp.TIMING_KERNEL | wp.TIMING_KERNEL_BUILTIN)
                sdf = original_build_sdf(mesh, *positional, **keywords)
                records = wp.timing_end()
                record["samples"].append(
                    {
                        "warmup": iteration == 0,
                        "wall_seconds": time.perf_counter() - start,
                        "kernels": timing_summary(records),
                    }
                )
            result["bakes"].append(record)
            return sdf

        newton.Mesh.build_sdf = measured_build_sdf
        module_name, default_frames, extra = EXAMPLES[args.example]
        frames = args.frames or default_frames
        result["frames"] = frames
        result["example_options"] = extra
        module = importlib.import_module(f"newton.examples.{module_name}")
        example_class = module.Example
        example_parser = (
            example_class.create_parser()
            if hasattr(example_class, "create_parser")
            else newton.examples.create_parser()
        )
        example_args = example_parser.parse_args(["--viewer", "null", "--test", "--num-frames", str(frames), *extra])
        viewer = newton.viewer.ViewerNull(num_frames=frames)
        init_start = time.perf_counter()
        example = example_class(viewer, example_args)
        wp.synchronize_device()
        result["initialization_seconds"] = time.perf_counter() - init_start
        result["meshes"] = []
        inspected = set()
        for source in example.model.shape_source:
            if isinstance(source, newton.Mesh) and id(source) not in inspected:
                inspected.add(id(source))
                result["meshes"].append(mesh_summary(source))
        result["runtime_adjacency"] = [
            bool(mesh.support_sign_normal_with_topology) for mesh in example.model._mesh_keep_alive
        ]
        initial = state_arrays(example.state_0)
        checkpoints = sorted({1, max(2, frames // 3), max(3, 2 * frames // 3), frames})
        saved = {}
        frame_times = []
        begin, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
        run_start = time.perf_counter()
        for frame in range(1, frames + 1):
            wp.record_event(begin)
            example.step()
            wp.record_event(end)
            frame_times.append(float(wp.get_event_elapsed_time(begin, end)))
            if hasattr(example, "test_post_step"):
                example.test_post_step()
            example.render()
            if frame in checkpoints:
                arrays = state_arrays(example.state_0)
                saved[frame] = arrays
                np.savez_compressed(args.output / f"{args.example}-{args.mode}-frame-{frame}.npz", **arrays)
                if not all(np.isfinite(values).all() for values in arrays.values()):
                    raise ValueError(f"Nonfinite state at frame {frame}")
                print(f"{args.example} {args.mode}: frame {frame}/{frames}", flush=True)
        result["simulation_seconds"] = time.perf_counter() - run_start
        result["frame_gpu_ms"] = frame_times
        result["initial_state"] = summarize_state(initial)
        result["final_state"] = summarize_state(saved[frames])
        try:
            example.test_final()
            result["example_test"] = {"passed": True}
        except Exception as error:
            result["example_test"] = {"passed": False, "error": repr(error)}
        if args.example == "rj45":
            # Replay a slow gizmo insertion followed by a hold, using the example's own force controller.
            viewer.gizmo_is_using = True
            origin = np.asarray(example._rest_pos, dtype=np.float32)
            interaction = []
            for insertion_frame in range(1, 121):
                target = origin.copy()
                target[1] += 0.025 * min(insertion_frame / 90.0, 1.0)
                example.gizmo_tf[:] = wp.transform(wp.vec3(target), wp.quat_identity())
                example.step()
                example.render()
                if insertion_frame % 10 == 0:
                    body = example.state_0.body_q.numpy()
                    interaction.append(
                        {
                            "frame": insertion_frame,
                            "target": target.tolist(),
                            "plug_transform": body[example._plug_body].tolist(),
                            "latch_transform": body[example._latch_body].tolist(),
                            "rigid_contacts": int(example.contacts.rigid_contact_count.numpy()[0]),
                        }
                    )
            result["scripted_insertion"] = {"samples": interaction}
            try:
                example.test_final()
                result["scripted_insertion"]["example_test_passed"] = True
            except Exception as error:
                result["scripted_insertion"].update(example_test_passed=False, error=repr(error))
            extra_frame = frames + 120
            checkpoints.append(extra_frame)
            saved[extra_frame] = state_arrays(example.state_0)
            np.savez_compressed(
                args.output / f"{args.example}-{args.mode}-frame-{extra_frame}.npz", **saved[extra_frame]
            )
        if args.mode != "baseline":
            differences = {}
            for frame in checkpoints:
                with np.load(reference_output / f"{args.example}-baseline-frame-{frame}.npz") as reference:
                    differences[str(frame)] = {}
                    for name, values in saved[frame].items():
                        delta = values.astype(np.float64) - reference[name].astype(np.float64)
                        differences[str(frame)][name] = {
                            "max_abs": float(np.max(np.abs(delta), initial=0)),
                            "rms": float(np.sqrt(np.mean(delta**2))) if delta.size else 0.0,
                        }
            result["trajectory_differences"] = differences
        result["collision_timings"] = []
        result["simulation_graph_timings"] = []
        pipeline = getattr(example, "collision_pipeline", getattr(example, "pipeline", None))
        for frame in checkpoints:
            reference_path = reference_output / f"{args.example}-baseline-frame-{frame}.npz"
            with np.load(reference_path) as reference:
                for name in reference.files:
                    getattr(example.state_0, name).assign(reference[name])
            for _ in range(3):
                pipeline.collide(example.state_0, example.contacts)
            wp.synchronize_device()
            with wp.ScopedCapture() as capture:
                for _ in range(args.launches):
                    pipeline.collide(example.state_0, example.contacts)
            graph = capture.graph
            wp.capture_launch(graph)
            times = [float(timed_graph(graph, wp.get_device(), begin, end) / args.launches) for _ in range(args.rounds)]
            wp.timing_begin(wp.TIMING_KERNEL)
            pipeline.collide(example.state_0, example.contacts)
            records = wp.timing_end()
            sign_profile = profile_sign_kernels(pipeline, example.state_0, example.contacts, args.rounds)
            counts = {
                name: getattr(example.contacts, name).numpy().tolist()
                for name in ("soft_contact_count", "rigid_contact_count")
                if getattr(example.contacts, name, None) is not None
            }
            result["collision_timings"].append(
                {
                    "baseline_frame": frame,
                    "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                    "ms": times,
                    "median_ms": float(np.median(times)),
                    "kernel_profile": timing_summary(records),
                    "sign_kernel_profile": sign_profile,
                    "contact_counts": counts,
                }
            )
            if args.example == "nut_bolt":
                # Time the existing physics graph without the example's host-side test tracking.
                if example.graph is None:
                    raise ValueError("Nut/bolt example did not capture its simulation graph")
                with np.load(reference_path) as reference:
                    arrays = {name: reference[name] for name in reference.files}
                graph_times = []
                for iteration in range(args.rounds + 3):
                    for state in (example.state_0, example.state_1):
                        for name, values in arrays.items():
                            getattr(state, name).assign(values)
                    elapsed = float(timed_graph(example.graph, wp.get_device(), begin, end))
                    if iteration >= 3:
                        graph_times.append(elapsed)
                result["simulation_graph_timings"].append(
                    {
                        "baseline_frame": frame,
                        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                        "ms": graph_times,
                        "median_ms": float(np.median(graph_times)),
                    }
                )
        result["completed"] = True
        viewer.close()
    except Exception as error:
        result["completed"] = False
        result["error"] = repr(error)
        result["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        result["cpu_after"] = cpu_state()
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved {out}", flush=True)
    if not result.get("completed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

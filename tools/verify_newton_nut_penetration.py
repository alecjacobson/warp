# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check sampled nut-surface penetration into the closed bolt using seven-ray parity."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

import warp as wp


@wp.kernel(enable_backward=False)
def distance_kernel(mesh: wp.uint64, points: wp.array[wp.vec3], result: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point_sign_parity(mesh, points[i], 1.0, 7, 0.1)
    if query.result:
        result[i] = query.sign * wp.length(points[i] - wp.mesh_eval_position(mesh, query.face, query.u, query.v))
    else:
        result[i] = wp.nan


def main():
    """Validate the saved simulations against the original bolt geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Example benchmark output root containing assets and run directories."
    )
    parser.add_argument("--campaigns", nargs="+", default=["normal-policy", "normal-policy-long"])
    parser.add_argument("--modes", nargs="+", default=["baseline", "topology"])
    parser.add_argument("--output", type=Path, help="Write results here instead of <root>/nut-penetration.json.")
    args = parser.parse_args()
    root = args.root.resolve()
    parts = []
    for name in ("factory_bolt_m20_loose", "factory_nut_m20_loose_subdiv_3x"):
        mesh = trimesh.load(root / "assets" / "factory_nut_bolt" / f"{name}.obj", force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        vertices = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        parts.append((vertices, np.asarray(mesh.faces, dtype=np.int32)))
    # A fixed barycentric lattice including vertices, edge interiors, and face interiors.
    weights = []
    for a in range(6):
        for b in range(6 - a):
            weights.append((a / 5, b / 5, (5 - a - b) / 5))
    triangles = parts[1][0][parts[1][1]]
    samples = np.einsum("bi,fij->fbj", np.asarray(weights), triangles).reshape(-1, 3)
    wp.init()
    wp.set_device("cuda:0")
    bolt = wp.Mesh(wp.array(parts[0][0], dtype=wp.vec3), wp.array(parts[0][1].ravel(), dtype=wp.int32))
    records = {}
    for campaign in args.campaigns:
        for mode in args.modes:
            metadata = json.loads((root / campaign / f"nut_bolt-{mode}.json").read_text())
            if not metadata["completed"]:
                records[f"{campaign}/{mode}"] = {
                    "simulation_completed": False,
                    "error": metadata.get("error"),
                }
                continue
            frames = metadata["frames"]
            path = root / campaign / f"nut_bolt-{mode}-frame-{frames}.npz"
            with np.load(path) as state:
                pose = state["body_q"]
                finite_state = all(np.isfinite(state[name]).all() for name in state.files)
            if not finite_state:
                records[f"{campaign}/{mode}"] = {
                    "finite_state": False,
                    "finite_pose": bool(np.isfinite(pose).all()),
                }
                continue
            world = samples @ Rotation.from_quat(pose[1, 3:]).as_matrix().T + pose[1, :3]
            in_bolt = (world - pose[0, :3]) @ Rotation.from_quat(pose[0, 3:]).as_matrix()
            points = wp.array(in_bolt.astype(np.float32), dtype=wp.vec3)
            distances = wp.empty(len(samples), dtype=float)
            wp.launch(distance_kernel, dim=len(samples), inputs=[bolt.id, points, distances])
            d = distances.numpy()
            record = {
                "finite_state": True,
                "samples": len(d),
                "finite": bool(np.isfinite(d).all()),
                "minimum_distance_mm": float(np.min(d) * 1000),
                "penetrating_over_0.1mm": int(np.count_nonzero(d < -1e-4)),
                "penetrating_over_0.5mm": int(np.count_nonzero(d < -5e-4)),
                "penetrating_over_1mm": int(np.count_nonzero(d < -1e-3)),
            }
            records[f"{campaign}/{mode}"] = record
            print(campaign, mode, record, flush=True)
    output = args.output or root / "nut-penetration.json"
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

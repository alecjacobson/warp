# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare FP64 pseudonormal signs with retained libigl closest-feature results.

Use the pseudonormal-tests corpus without downloading or duplicating it. Supply
the machine's shared GPU admission wrapper when selecting a CUDA device. Run
bounded batches with --offset and --limit; this is a correctness comparison,
not a timing benchmark of the closest-point search.
"""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import warp as wp
import warp.geometry


@wp.kernel(enable_backward=False)
def pseudonormal_double_kernel(
    points: wp.array[wp.vec3d],
    indices: wp.array[int],
    neighbors: wp.array[int],
    faces: wp.array[int],
    barycentrics: wp.array[wp.vec3d],
    offsets: wp.array[wp.vec3d],
    signs: wp.array[wp.float64],
):
    query = wp.tid()
    signs[query] = wp.geometry.mesh_pseudonormal_test(
        points, indices, neighbors, faces[query], barycentrics[query], offsets[query]
    )


def sha256(path):
    """Hash an input file for provenance checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--file-ids", nargs="*")
    args = parser.parse_args()
    reference = args.corpus / "results/full-4963"
    features = args.corpus / "results/libigl-closest-feature-4963"
    comparison = args.corpus / "results/pr2586-warp-cutoff-1e-5-4963"
    mesh_dir = args.corpus / ".cache/thingi10k/extracted/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/npz"
    with (reference / "per_model.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if args.file_ids:
        rows = [row for row in rows if row["file_id"] in args.file_ids]
    rows = rows[args.offset : args.offset + args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "device": args.device,
        "ids": [row["file_id"] for row in rows],
        "scope": "FP64 helper on cached libigl FP64 closest faces, barycentrics, and offsets; no Warp nearest search",
        "reference": str(reference),
        "features": str(features),
        "comparison": str(comparison),
        "source_sha256": sha256(Path(wp.__file__).parent / "_src/geometry/pseudonormal.py"),
        "runner_sha256": sha256(Path(__file__)),
        "reference_config_sha256": sha256(reference / "config.json"),
        "features_config_sha256": sha256(features / "config.json"),
        "comparison_config_sha256": sha256(comparison / "config.json"),
        "libigl_core_commit": json.loads((comparison / "config.json").read_text())["build"]["core"]["commit"],
        "sign_convention": "Warp -1 inside, +1 outside; saved corpus signs use the opposite convention",
        "cutoffs": [0.0, 1.0e-5, 1.0e-3],
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    wp.init()
    totals = Counter()
    started = time.perf_counter()
    with (args.output / "per_model.jsonl").open("w") as stream:
        for row in rows:
            file_id = row["file_id"]
            mesh_path = mesh_dir / f"{file_id}.npz"
            if sha256(mesh_path) != row["mesh_sha256"]:
                raise ValueError(f"Mesh hash changed for {file_id}")
            with np.load(mesh_path) as data:
                vertices, triangles = data["vertices"], data["facets"]
            with np.load(reference / row["points_file"]) as data:
                points, distances = data["points"], data["d"]
                faces, closest = data["closest_face_index"], data["closest_point"]
                winding_sign = -data["sign_w"]
            with np.load(features / "points" / f"{file_id}.npz") as data:
                barycentrics = data["float64_barycentric"]
                feature_sign, feature_valid = -data["float64_sign_p"], data["float64_valid"]
            with np.load(comparison / "points" / f"{file_id}.npz") as data:
                libigl_sign, libigl_valid = -data["igl_double_sign"], data["igl_double_valid"]
                np.testing.assert_array_equal(data["igl_double_face"], faces)
                np.testing.assert_array_equal(data["igl_double_closest"], closest)
                np.testing.assert_array_equal(np.abs(data["igl_double_signed_distance"]), distances)
                np.testing.assert_array_equal(-data["reference_sign"], winding_sign)
            np.testing.assert_array_equal(feature_sign, libigl_sign)
            np.testing.assert_array_equal(feature_valid, libigl_valid)
            if not np.all(np.isfinite(barycentrics) & (barycentrics >= 0)):
                raise ValueError(f"Invalid cached barycentrics for {file_id}")
            if np.any(barycentrics.sum(axis=1) <= 0):
                raise ValueError(f"Empty cached feature for {file_id}")
            device_points = wp.array(vertices, dtype=wp.vec3d, device=args.device)
            indices = wp.array(triangles.flatten(), dtype=int, device=args.device)
            neighbors = wp.geometry.tri_tri_adjacency(
                indices.reshape((-1, 3)), vertex_count=len(vertices), return_neighbor_edge_indices=False
            ).flatten()
            signs = wp.empty(len(points), dtype=wp.float64, device=args.device)
            offsets = points - closest
            wp.launch(
                pseudonormal_double_kernel,
                len(points),
                inputs=[
                    device_points,
                    indices,
                    neighbors,
                    wp.array(faces, dtype=int, device=args.device),
                    wp.array(barycentrics, dtype=wp.vec3d, device=args.device),
                    wp.array(offsets, dtype=wp.vec3d, device=args.device),
                    signs,
                ],
                device=args.device,
            )
            actual = signs.numpy()
            valid = np.isfinite(actual)
            mismatch = (valid != libigl_valid) | (valid & libigl_valid & (actual != libigl_sign))
            counts = {
                "models": 1,
                "points": len(points),
                "libigl_mismatches": int(mismatch.sum()),
                "invalid": int((~valid).sum()),
                "libigl_invalid": int((~libigl_valid).sum()),
            }
            for label, cutoff in (("all", None), ("cutoff_1e5", 1.0e-5), ("cutoff_1e3", 1.0e-3)):
                mask = np.ones(len(points), dtype=bool) if cutoff is None else distances > cutoff * float(row["bbd"])
                counts[f"{label}_points"] = int(mask.sum())
                counts[f"{label}_warp_winding_errors"] = int((mask & ((~valid) | (actual != winding_sign))).sum())
                counts[f"{label}_libigl_winding_errors"] = int(
                    (mask & ((~libigl_valid) | (libigl_sign != winding_sign))).sum()
                )
                counts[f"{label}_libigl_mismatches"] = int((mask & mismatch).sum())
            exceptional = mismatch | (~valid) | (actual != winding_sign) | (libigl_sign != winding_sign)
            if np.any(exceptional):
                np.savez_compressed(
                    args.output / f"{file_id}-cases.npz",
                    point_ids=np.flatnonzero(exceptional),
                    points=points[exceptional],
                    distances=distances[exceptional],
                    faces=faces[exceptional],
                    barycentrics=barycentrics[exceptional],
                    offsets=offsets[exceptional],
                    warp_sign=actual[exceptional],
                    libigl_sign=libigl_sign[exceptional],
                    winding_sign=winding_sign[exceptional],
                )
            record = {
                "file_id": file_id,
                "triangles": len(triangles),
                "bbd": float(row["bbd"]),
                "mesh_sha256": row["mesh_sha256"],
                "query_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
                "feature_sha256": hashlib.sha256(
                    faces.tobytes() + barycentrics.tobytes() + offsets.tobytes()
                ).hexdigest(),
                **counts,
            }
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            totals.update(counts)
            if totals["models"] % 32 == 0 or mismatch.any():
                print(json.dumps({"last_id": file_id, **totals}), flush=True)
    summary = {"totals": dict(totals), "wall_seconds": time.perf_counter() - started}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

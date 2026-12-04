# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check and optionally time public Warp predicates on Shewchuk Revisited operands."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import FAMILIES, benchmark_inputs, make_kernels
from warp.tests.geometry._predicate_reference import rational_determinant

# Order of the predicate IDs in Revisited's normal-form fuzz seeds.
PREDICATES = ("orient2d", "orient3d", "incircle", "insphere")


def read_cases(path):
    batches = defaultdict(list)
    if path.is_dir():
        for file in sorted(path.iterdir()):
            data = file.read_bytes()
            if not data or data[0] >= len(PREDICATES):
                raise ValueError(f"{file} is not a normal-form Revisited seed")
            name = PREDICATES[data[0]]
            shape = FAMILIES[name]
            if len(data) != 1 + 8 * np.prod(shape):
                raise ValueError(f"Incorrect normal-form seed length in {file}")
            points = np.frombuffer(data, dtype="<f8", offset=1).reshape(shape)
            batches[name].append((points, None))
    else:
        with path.open() as sample:
            for line, row in enumerate(sample, 1):
                name, *hex_coords, sign = row.split()
                if name not in PREDICATES or sign not in ("-1", "0", "1"):
                    raise ValueError(f"Invalid predicate or oracle sign in {path}, line {line}")
                points = np.array([float.fromhex(x) for x in hex_coords]).reshape(FAMILIES[name])
                batches[name].append((points, int(sign)))
    if not batches:
        raise ValueError(f"Empty case set in {path}")
    return batches


def oracle_sign(name, points):
    det = rational_determinant(points, (0,) * len(points), not name.startswith("orient"))
    return (det > 0) - (det < 0)


def make_probe(name, Sites, Weights):
    fast = getattr(geo, name + "_fast_filter")
    approx = getattr(geo, name + "_approx")
    weighted = name.endswith("_weighted")

    @wp.kernel(module="unique", enable_backward=False)
    def probe(sites: wp.array[Sites], powers: wp.array[Weights], finite: wp.array[bool], out: wp.array2d[int]):
        i = wp.tid()
        if wp.static(weighted):
            result = fast(*sites[i], *powers[i])
        else:
            result = fast(*sites[i])
        out[i, 0] = result.status
        out[i, 1] = result.sign
        if finite[i]:
            if wp.static(weighted):
                value = approx(*sites[i], *powers[i])
            else:
                value = approx(*sites[i])
            out[i, 2] = wp.where(wp.isfinite(value), int(value > 0) - int(value < 0), 2)

    return probe


def check_filter(probe, kernels, points, weights, finite, signs, device):
    Sites, Weights = kernels[:2]
    out = wp.empty((len(points), 3), dtype=int, device=device)
    wp.launch(
        probe,
        dim=len(points),
        inputs=[
            wp.array(points, dtype=Sites, device=device),
            wp.array(weights, dtype=Weights, device=device),
            wp.array(finite, dtype=bool, device=device),
        ],
        outputs=[out],
        device=device,
    )
    status, certified_sign, approx = out.numpy().T
    np.testing.assert_array_equal(status == geo.PredicateStatus.INVALID, ~finite)
    certified = status[finite] == geo.PredicateStatus.CERTIFIED
    np.testing.assert_array_equal(status[finite] == geo.PredicateStatus.UNCERTAIN, ~certified)
    np.testing.assert_array_equal(certified_sign[finite][certified], signs[certified])
    approximate_signs = approx[finite]
    return {
        "approx_wrong_sign": int(np.count_nonzero((approximate_signs != 2) & (approximate_signs != signs))),
        "approx_nonfinite": int(np.count_nonzero(approximate_signs == 2)),
    }


def replay(path, dtype, device, repeats, affine_weights, kernels):
    for name, cases in read_cases(path).items():
        original = np.stack([p for p, _ in cases])
        finite64 = np.isfinite(original).all(axis=(1, 2))
        with np.errstate(over="ignore", invalid="ignore"):
            points = original.astype(wp.dtype_to_numpy(dtype), copy=False)
        finite = np.isfinite(points).all(axis=(1, 2))
        labels = [
            target if target is not None else oracle_sign(name, p)
            for (p, target), keep in zip(cases, finite, strict=True)
            if keep
        ]
        signs = np.array(labels, dtype=np.int32)
        if dtype == wp.float32:
            signs = np.array([oracle_sign(name, p) for p in points[finite]], dtype=np.int32)
        families = [name]
        if affine_weights and name in ("incircle", "insphere"):
            families.append(name + "_weighted")
        for family in families:
            # Subtracting an existing coordinate column from the lift preserves the determinant.
            weights = points[:, :, 0].copy() if family != name else np.zeros(points.shape[:2], dtype=points.dtype)
            if family not in kernels:
                schedules = make_kernels(family, dtype=dtype)
                kernels[family] = schedules, make_probe(family, *schedules[:2])
            schedules, probe = kernels[family]
            row = {
                "dataset": path.name,
                "predicate": family,
                "dtype": points.dtype.name,
                "device": str(device),
                "source_rows": len(points),
                "source_nonfinite": int(sum(~finite64)),
                "cast_overflow_rows": int(sum(finite64 & ~finite)),
                "sign_changes_after_cast": int(np.count_nonzero(signs != labels)),
                "exact_zeros": int(np.count_nonzero(signs == 0)),
                "source_sha256": hashlib.sha256(original.astype("<f8", copy=False).tobytes()).hexdigest(),
                "calls": len(signs),
            }
            row.update(check_filter(probe, schedules, points, weights, finite, signs, device))
            if len(signs):
                result = benchmark_inputs(
                    family,
                    schedules,
                    points[finite],
                    weights[finite],
                    device,
                    repeats,
                    graph=device.is_cuda and repeats > 0,
                    block_dim=32,
                    signs=signs,
                )
                row.update({k: result[k] for k in ("queued", "ms", "scalar_over_variant")})
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Hex sample files or a normal-form fuzz seed directory")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--affine-weights", action="store_true", help="Also check weighted lifts with w = x")
    parser.add_argument(
        "--repeats", type=int, default=0, help="Paired timing rounds per schedule (default checks only)"
    )
    args = parser.parse_args()
    if args.repeats < 0 or args.repeats == 1:
        parser.error("Use zero or at least two timing rounds")
    device = wp.get_device(args.device)
    kernels = {}
    for path in args.inputs:
        try:
            replay(path, getattr(wp, args.dtype), device, args.repeats, args.affine_weights, kernels)
        except AssertionError as error:
            raise AssertionError(f"Failed replay of {path} on {device} with {args.dtype}") from error


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time Nick Leaf's split CUDA predicates alongside split, scalar and cooperative Warp.

Supply a mesh-experiments checkout with primitives/common/pc_predicate_kernels.cuh
and an NVCC compatible with the selected device. Both implementations start with
the same resident sites and write int32 signs.
"""

import argparse
import ctypes
import json
import math
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

import warp as wp
import warp.geometry as geo
from tools.experiments.benchmark_predicates import inputs, launch_split, make_kernels, time_operations, verify_signs


def benchmark(args, device, native, nvcc_version, nvrtc_version):
    dtype = getattr(wp, args.dtype)
    Sites, Weights, scalar, cooperative, enqueue, retry = make_kernels(args.predicate, dtype=dtype)
    points, weights = inputs(args.predicate, args.count, args.hard, shape=args.shape, dtype=wp.dtype_to_numpy(dtype))
    sites = wp.array(points, dtype=Sites, device=device)
    powers = wp.array(weights, dtype=Weights, device=device)
    out = wp.empty(args.count, dtype=int, device=device)
    packed = wp.empty((points.shape[1] * points.shape[2], args.count), dtype=wp.float64, device=device)
    det = wp.empty(args.count, dtype=wp.float64, device=device)
    native.split_workspace_bytes.argtypes = []
    native.split_workspace_bytes.restype = ctypes.c_size_t
    workspace = wp.empty(native.split_workspace_bytes(), dtype=wp.uint8, device=device)
    queue = wp.empty(args.count, dtype=wp.uint32, device=device)
    count = wp.empty(1, dtype=wp.uint32, device=device)
    native.split_predicate.argtypes = [ctypes.c_uint] + [ctypes.c_void_p] * 8
    native.split_predicate.restype = ctypes.c_int
    stream = wp.get_stream(device)
    native_args = (
        args.count,
        sites.ptr,
        out.ptr,
        packed.ptr,
        det.ptr,
        workspace.ptr,
        queue.ptr,
        count.ptr,
        stream.cuda_stream,
    )

    def native_split():
        status = native.split_predicate(*native_args)
        if status:
            raise RuntimeError(f"mesh-experiments launch failed with CUDA error {status}")

    common = {"inputs": [sites, powers, out], "device": device}
    warp_queue = wp.empty_like(out)
    warp_count = wp.empty(1, dtype=int, device=device)
    ops = {
        "mesh_split": native_split,
        "warp_split": partial(launch_split, enqueue, retry, sites, powers, out, warp_queue, warp_count, device),
        "warp_scalar": partial(wp.launch, scalar, dim=args.count, **common),
    }
    for width in (32, 64):
        ops[f"warp_cooperative_{width}"] = partial(
            wp.launch_tiled, cooperative, dim=math.ceil(args.count / width), block_dim=width, **common
        )

    expand = getattr(geo, args.predicate + "_slow_expansion_cooperative")
    # Match the number of independent queue workers in the native launch.
    workers = min(512 if args.predicate == "orient2d" else 256, args.count)

    @wp.kernel(module="unique", enable_backward=False)
    def retry_cooperative(sites: wp.array[Sites], out: wp.array[int], queue: wp.array[int], count: wp.array[int]):
        block, lane = wp.tid()
        for slot in range(block, count[0], wp.static(workers)):
            i = queue[slot]
            sign = expand(*sites[i])
            if lane == 0:
                out[i] = sign

    def split_cooperative(width):
        warp_count.zero_()
        wp.launch(enqueue, dim=args.count, inputs=[sites, powers, out, warp_queue, warp_count], device=device)
        wp.launch_tiled(
            retry_cooperative, dim=workers, block_dim=width, inputs=[sites, out, warp_queue, warp_count], device=device
        )

    for width in (4, 32, 64):
        ops[f"warp_split_cooperative_{width}"] = partial(split_cooperative, width)

    ops["warp_scalar"]()
    expected = out.numpy()
    if args.verify:
        verify_signs(args.predicate, points, weights, expected)
    for name, call in ops.items():
        out.fill_(2)
        call()
        np.testing.assert_array_equal(out.numpy(), expected, err_msg=name)
    queued = int(count.numpy()[0])
    warp_queued = int(warp_count.numpy()[0])
    ms, speedup = time_operations(ops, "mesh_split", device, args.repeats, shuffle=True, variant_over_baseline=True)
    print(
        json.dumps(
            {
                "device": device.name,
                "predicate": args.predicate,
                "dtype": args.dtype,
                "nvrtc_version": nvrtc_version,
                "nvcc_version": nvcc_version,
                "calls": args.count,
                "hard": args.hard,
                "shape": args.shape,
                "native_queued": queued,
                "warp_queued": warp_queued,
                "repeats": args.repeats,
                "oracle_checked": args.count if args.verify else 0,
                "median_us": {name: t * 1000 for name, t in ms.items()},
                "warp_over_mesh_split": speedup,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-experiments", type=Path, required=True)
    parser.add_argument("--predicate", choices=("orient2d", "orient3d", "incircle", "insphere"), default="insphere")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--hard", type=float, default=0.01)
    parser.add_argument("--shape", choices=("residual", "rotated", "box"), default="residual")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--verify", action="store_true", help="Check each input against a rational determinant.")
    args = parser.parse_args()
    if not 0 < args.count <= np.iinfo(np.int32).max or not 0 <= args.hard <= 1 or args.repeats < 2:
        parser.error("Require a positive int32 count, a hard fraction in [0, 1], and at least two repeats.")
    include = args.mesh_experiments / "primitives" / "common"
    if not (include / "pc_predicate_kernels.cuh").is_file():
        parser.error(f"Missing pc_predicate_kernels.cuh in {include}")
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("The mesh-experiments split kernels require a CUDA device.")
    adapter = Path(__file__).with_name("mesh_insphere_split.cu")
    with tempfile.TemporaryDirectory() as directory, wp.ScopedDevice(device):
        library = Path(directory) / "mesh_insphere.so"
        subprocess.run(
            [
                args.nvcc,
                "-std=c++17",
                "-O3",
                f"-arch=sm_{device.arch}",
                f"-DWARP_BENCH_PREDICATE={args.predicate}",
                f"-DWARP_BENCH_INPUT_DOUBLE={int(args.dtype == 'float64')}",
                "--fmad=false",
                "-Xcompiler=-ffp-contract=off,-fPIC",
                "--shared",
                "-I",
                str(include),
                str(adapter),
                "-o",
                str(library),
            ],
            check=True,
        )
        version = subprocess.check_output([args.nvcc, "--version"], text=True).strip()
        benchmark(args, device, ctypes.CDLL(str(library)), version, wp.print_diagnostics()["nvrtc"])


if __name__ == "__main__":
    main()

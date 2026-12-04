// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Benchmark adapter for an external mesh-experiments checkout.
#include "pc_predicate_kernels.cuh"

namespace pr = pc::predicates;

namespace {

#ifndef WARP_BENCH_PREDICATE
#define WARP_BENCH_PREDICATE insphere
#endif
#if WARP_BENCH_INPUT_DOUBLE
using Input = double;
#else
using Input = float;
#endif
constexpr auto predicate = pr::Predicate::WARP_BENCH_PREDICATE;
constexpr unsigned int blocks = 32;
constexpr unsigned int lanes = predicate == pr::Predicate::orient2d ? 2 : 4;
constexpr unsigned int threads = 128;
using Workspace = pr::Workspace<predicate>;

__global__ void pack_sites(size_t n, const Input* sites, double* packed)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        for (size_t c = 0; c < pr::coordinate_count<predicate>; ++c)
            packed[c * n + i] = sites[i * pr::coordinate_count<predicate> + c];
    }
}

__global__ void unpack_signs(size_t n, const double* det, int* out)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const double x = det[i];
        out[i] = isfinite(x) ? (x > 0.0) - (x < 0.0) : 2;
    }
}

}  // namespace

extern "C" size_t split_workspace_bytes() { return blocks * (32 / lanes) * sizeof(Workspace); }

extern "C" cudaError_t split_predicate(
    unsigned int n,
    const Input* sites,
    int* signs,
    double* packed,
    double* determinants,
    Workspace* workspace,
    unsigned int* queue,
    unsigned int* count,
    cudaStream_t stream
)
{
    const unsigned int tiles = (n - 1) / threads + 1;
    pack_sites<<<tiles, threads, 0, stream>>>(n, sites, packed);
    const cudaError_t err = cudaMemsetAsync(count, 0, sizeof(*count), stream);
    if (err != cudaSuccess)
        return err;
    pr::predicate_filter_kernel<predicate><<<tiles, threads, 0, stream>>>(packed, determinants, queue, count, n);
    pr::predicate_robust_kernel<predicate, lanes>
        <<<blocks, 32, 0, stream>>>(packed, determinants, queue, count, n, workspace);
    unpack_signs<<<tiles, threads, 0, stream>>>(n, determinants, signs);
    return cudaGetLastError();
}

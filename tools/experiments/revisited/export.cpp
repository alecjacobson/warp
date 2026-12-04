// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "delaunay_stream.h"
#include "filter_extremes.h"
#include "oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace shewchuk_bench;
using namespace shewchuk_test;

// Match differential --dump-sample so both exporters use one lossless replay format.
static void emit(Pred pred, const double* coords)
{
    std::printf("%s", PRED_NAME[pred]);
    for (int i = 0; i < NUM_COORDS[pred]; ++i)
        std::printf(" %a", coords[i]);
    std::printf(" %d\n", oracle_sign(pred, coords));
}

template <typename Stream> static void emit_stream(Stream& stream, Pred pred, long count)
{
    if (!stream.ok() || !stream.prepare(count))
        throw std::runtime_error(stream.error());
    std::vector<double> buffer(256 * NUM_COORDS[pred]);
    while (count > 0) {
        const long chunk = std::min(count, 256L);
        if (!stream.fill(buffer.data(), chunk))
            throw std::runtime_error(stream.error());
        for (long i = 0; i < chunk; ++i)
            emit(pred, buffer.data() + i * NUM_COORDS[pred]);
        count -= chunk;
    }
}

int main(int argc, char** argv)
try {
    if (argc < 2 || argc > 5)
        throw std::invalid_argument("Usage: export_revisited filter_cases | WORKLOAD COUNT [SEED [SCALE]]");
    const std::string name = argv[1];
    initialize_implementations();
    if (name == "filter_cases" && argc == 2) {
        for (const auto& row : FILTER_EXTREMES)
            emit(row.pred, row.coords);
        for (const auto& row : FILTER_TIES)
            emit(row.pred, row.coords);
        return 0;
    }
    if (argc < 3)
        throw std::invalid_argument("Supply the maximum number of calls per predicate");
    const auto count = std::stol(argv[2]);
    const auto seed = argc > 3 ? std::stoull(argv[3]) : 0;
    const auto scale = argc > 4 ? std::stod(argv[4]) : 1.0;
    if (count <= 0 || !std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Count and scale must be positive");
    for (const auto* suite : { &all_workloads(), &delaunay_workloads() }) {
        for (const auto& spec : *suite) {
            if (spec.name != name)
                continue;
            for (int i = 0; i < NUM_PREDS; ++i) {
                if (!spec.calls[i])
                    continue;
                const auto pred = static_cast<Pred>(i);
                if (spec.dimension) {
                    DelaunayStream stream(spec, pred, seed, scale, true);
                    if (!stream.trace())
                        throw std::runtime_error(stream.error());
                    emit_stream(stream, pred, std::min(count, stream.available()));
                } else {
                    WorkloadStream stream(spec, pred, seed);
                    emit_stream(stream, pred, count);
                }
            }
            return 0;
        }
    }
    throw std::invalid_argument("Unknown workload: " + name);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

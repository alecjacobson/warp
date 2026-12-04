# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(warp_revisited_replay LANGUAGES C CXX)
set(REVISITED_SOURCE "" CACHE PATH "Path to a shewchuk-revisited checkout")
set(SHEWCHUK_BUILD_TESTS ON)
add_subdirectory("${REVISITED_SOURCE}" revisited EXCLUDE_FROM_ALL)
add_executable(export_revisited export.cpp
  "${REVISITED_SOURCE}/bench/workloads.cpp" "${REVISITED_SOURCE}/bench/delaunay_stream.cpp")
target_include_directories(export_revisited PRIVATE "${REVISITED_SOURCE}/bench")
target_compile_features(export_revisited PRIVATE cxx_std_20)
target_link_libraries(export_revisited PRIVATE shewchuk_test_support)

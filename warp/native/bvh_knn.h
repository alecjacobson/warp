// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bvh.h"

namespace wp {

// Use the same non-contracting, monotone accumulation for primitive distances
// and box bounds. In particular, do not compare an FMA bound to an unfused score.
CUDA_CALLABLE inline float bvh_knn_distance_sq(const vec3& a, const vec3& b)
{
    const vec3 d = a - b;
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fadd_rn(__fmul_rn(d[0], d[0]), __fmul_rn(d[1], d[1])), __fmul_rn(d[2], d[2]));
#else
    volatile float x = d[0] * d[0];
    volatile float y = d[1] * d[1];
    volatile float z = d[2] * d[2];
    volatile float xy = x + y;
    return xy + z;
#endif
}

CUDA_CALLABLE inline bool bvh_knn_pair_less(float da, int ia, float db, int ib)
{
    return da < db || (da == db && ia < ib);
}

// Kernel-local state of a k-nearest-neighbor query. No owner, device allocation, or public fields.
template <int K> struct bvh_query_knn_t {
    static_assert(K > 0, "nearest-neighbor queries require a positive capacity");
    float distances[K];
    int indices[K];
    int count;
    int cursor;

    // Only entries [0, count) are read, so the heap arrays are left uninitialized to avoid
    // filling K entries per query in this per-thread state.
    // cppcheck-suppress uninitMemberVar
    CUDA_CALLABLE bvh_query_knn_t()
        : count(0)
        , cursor(0)
    {
    }
    // Required for adjoint computations.
    CUDA_CALLABLE bvh_query_knn_t& operator+=(const bvh_query_knn_t&) { return *this; }

    CUDA_CALLABLE inline float bound() const { return count == K ? distances[0] : INFINITY; }

    // Max heap; the root is the worst pair, including its original-index tie.
    CUDA_CALLABLE inline void insert(float d, int id)
    {
        if (count < K) {
            int j = count++;
            while (j > 0) {
                int p = (j - 1) / 2;
                if (!bvh_knn_pair_less(distances[p], indices[p], d, id))
                    break;
                distances[j] = distances[p];
                indices[j] = indices[p];
                j = p;
            }
            distances[j] = d;
            indices[j] = id;
        } else if (bvh_knn_pair_less(d, id, distances[0], indices[0])) {
            sift(d, id, K);
        }
    }

    CUDA_CALLABLE inline void sift(float d, int id, int size)
    {
        int j = 0;
        for (;;) {
            int c = j * 2 + 1;
            if (c >= size)
                break;
            if (c + 1 < size && bvh_knn_pair_less(distances[c], indices[c], distances[c + 1], indices[c + 1]))
                ++c;
            if (!bvh_knn_pair_less(d, id, distances[c], indices[c]))
                break;
            distances[j] = distances[c];
            indices[j] = indices[c];
            j = c;
        }
        distances[j] = d;
        indices[j] = id;
    }

    // Sort the heap into ascending (distance, index) order.
    CUDA_CALLABLE inline void finish()
    {
        for (int end = count - 1; end > 0; --end) {
            const float d = distances[end];
            const int id = indices[end];
            distances[end] = distances[0];
            indices[end] = indices[0];
            sift(d, id, end);
        }
    }
};

// Dedicated scalar selector: avoid dynamically indexed heap operations for the nearest neighbor.
template <> struct bvh_query_knn_t<1> {
    float distances[1];
    int indices[1];
    int count;
    int cursor;
    // Only distances[0] and indices[0] are read once count is 1, so they start uninitialized.
    // cppcheck-suppress uninitMemberVar
    CUDA_CALLABLE bvh_query_knn_t()
        : count(0)
        , cursor(0)
    {
    }
    // Required for adjoint computations.
    CUDA_CALLABLE bvh_query_knn_t& operator+=(const bvh_query_knn_t&) { return *this; }
    CUDA_CALLABLE inline float bound() const { return count ? distances[0] : INFINITY; }
    CUDA_CALLABLE inline void insert(float d, int id)
    {
        if (!count || bvh_knn_pair_less(d, id, distances[0], indices[0])) {
            distances[0] = d;
            indices[0] = id;
            count = 1;
        }
    }
    CUDA_CALLABLE inline void finish() { }
};

CUDA_CALLABLE inline bool bvh_knn_valid_input(const vec3& q, float radius)
{
    return radius > 0.0f && isfinite(q[0]) && isfinite(q[1]) && isfinite(q[2]);
}

CUDA_CALLABLE inline float bvh_knn_cutoff_sq(float radius)
{
    // Overflow to infinity is intentional within the supported finite-distance domain.
    const float r2 = radius * radius;
    return r2 == 0.0f ? 0x1p-149f : r2;
}

CUDA_CALLABLE inline float bvh_knn_box_distance_sq(const BVH& bvh, int node, const vec3& q)
{
    const BVHPackedNodeHalf lo = bvh_load_node(bvh.node_lowers, node);
    const BVHPackedNodeHalf hi = bvh_load_node(bvh.node_uppers, node);
    const vec3 closest(
        std_min(std_max(q[0], lo.x), hi.x), std_min(std_max(q[1], lo.y), hi.y), std_min(std_max(q[2], lo.z), hi.z)
    );
    return bvh_knn_distance_sq(q, closest);
}

// Offer the points of one leaf, primitives [begin, end), to the selection.
template <typename Selector>
CUDA_CALLABLE inline void bvh_knn_scan_leaf(
    const BVH& bvh,
    const array_t<vec3>& points,
    const vec3& q,
    float cutoff_sq,
    int exclude,
    int begin,
    int end,
    Selector& selected
)
{
    float threshold = selected.bound();
    for (int p = begin; p < end; ++p) {
        const int i = bvh_load_int(bvh.primitive_indices, p);
        if (i == exclude)
            continue;
        const float d = bvh_knn_distance_sq(q, bvh_load_vec3(points.data, i));
        if (d < cutoff_sq && d <= threshold) {
            selected.insert(d, i);
            threshold = selected.bound();
        }
    }
}

// Select from the subtree below `top` without a stack: descend to the left child first and use the
// parent links to find the right sibling on the way back up. Slower than bvh_knn_traverse(), which
// visits the nearer child first, and used only when that traversal runs out of stack.
template <typename Selector>
CUDA_CALLABLE inline void bvh_knn_walk(
    const BVH& bvh,
    const array_t<vec3>& points,
    const vec3& q,
    float cutoff_sq,
    int exclude,
    int top,
    Selector& selected
)
{
    int node = top;
    for (;;) {
        const float lower_bound = bvh_knn_box_distance_sq(bvh, node, q);
        if (lower_bound < cutoff_sq && lower_bound <= selected.bound()) {
            const BVHPackedNodeHalf lo = bvh_load_node(bvh.node_lowers, node);
            if (!lo.b) {
                node = lo.i;
                continue;
            }
            const BVHPackedNodeHalf hi = bvh_load_node(bvh.node_uppers, node);
            bvh_knn_scan_leaf(bvh, points, q, cutoff_sq, exclude, int(lo.i), int(hi.i), selected);
        }
        // This subtree is done. Climb until arriving from a left child, then enter its right sibling.
        for (;;) {
            if (node == top)
                return;
            const int parent = bvh_load_int(bvh.node_parents, node);
            const int right = int(bvh_load_node(bvh.node_uppers, parent).i);
            if (node != right) {
                node = right;
                break;
            }
            node = parent;
        }
    }
}

// Stack capacity is checked, not assumed from a particular constructor. Tests
// instantiate STACK_SIZE=1 to exercise the restart without requiring a malformed BVH.
template <int STACK_SIZE = BVH_QUERY_STACK_SIZE, typename Selector>
CUDA_CALLABLE inline void bvh_knn_traverse(
    const BVH& bvh,
    const array_t<vec3>& points,
    const vec3& q,
    float cutoff_sq,
    int exclude,
    int root,
    Selector& selected
)
{
    if (!bvh.num_items)
        return;
    int stack[STACK_SIZE];
    float bounds[STACK_SIZE];
    int size = 0;
    const int top = root == -1 ? *bvh.root : root;
    int node = top;
    float lower_bound = bvh_knn_box_distance_sq(bvh, node, q);
    float threshold = selected.bound();
    for (;;) {
        if (lower_bound < cutoff_sq && lower_bound <= threshold) {
            const BVHPackedNodeHalf lo = bvh_load_node(bvh.node_lowers, node);
            const BVHPackedNodeHalf hi = bvh_load_node(bvh.node_uppers, node);
            if (lo.b) {
                bvh_knn_scan_leaf(bvh, points, q, cutoff_sq, exclude, int(lo.i), int(hi.i), selected);
                threshold = selected.bound();
            } else {
                int near_node = lo.i;
                int far_node = hi.i;
                float near_bound = bvh_knn_box_distance_sq(bvh, near_node, q);
                float far_bound = bvh_knn_box_distance_sq(bvh, far_node, q);
                if (far_bound < near_bound) {
                    const int n = near_node;
                    near_node = far_node;
                    far_node = n;
                    const float d = near_bound;
                    near_bound = far_bound;
                    far_bound = d;
                }
                if (far_bound < cutoff_sq && far_bound <= threshold) {
                    if (size == STACK_SIZE) {
                        // Out of stack: start over with the traversal that needs none.
                        selected = Selector();
                        bvh_knn_walk(bvh, points, q, cutoff_sq, exclude, top, selected);
                        return;
                    }
                    stack[size] = far_node;
                    bounds[size++] = far_bound;
                }
                node = near_node;
                lower_bound = near_bound;
                continue;
            }
        }
        if (!size)
            break;
        node = stack[--size];
        lower_bound = bounds[size];  // recheck against the now smaller threshold
    }
}

template <int K>
CUDA_CALLABLE inline bvh_query_knn_t<K>
bvh_query_knn(uint64_t id, const array_t<vec3>& points, const vec3& q, float max_dist, int exclude_index, int root)
{
    bvh_query_knn_t<K> result;
    if (!bvh_knn_valid_input(q, max_dist))
        return result;
    const BVH bvh = bvh_get(id);
#if !defined(NDEBUG)
    assert(points.ndim == 1 && points.strides[0] == sizeof(vec3));
    assert(points.shape[0] == bvh.num_items);
    assert(exclude_index >= -1 && exclude_index < points.shape[0]);
    assert(root >= -1);
#endif
    bvh_knn_traverse(bvh, points, q, bvh_knn_cutoff_sq(max_dist), exclude_index, root, result);
    result.finish();
    return result;
}

CUDA_CALLABLE inline int
bvh_query_nearest(uint64_t id, const array_t<vec3>& points, const vec3& q, float max_dist, int exclude_index, int root)
{
    const bvh_query_knn_t<1> result = bvh_query_knn<1>(id, points, q, max_dist, exclude_index, root);
    return result.count ? result.indices[0] : -1;
}

template <int K> CUDA_CALLABLE inline bool bvh_query_knn_next(bvh_query_knn_t<K>& query, int& index)
{
    if (query.cursor == query.count)
        return false;
    index = query.indices[query.cursor++];
    return true;
}

}  // namespace wp

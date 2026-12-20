// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "bvh.h"
#include "cuda_util.h"
#include "error.h"
#include "sort.h"

#include <algorithm>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#define THRUST_IGNORE_CUB_VERSION_CHECK
#define REORDER_HOST_TREE

#include <cub/cub.cuh>

extern CUcontext get_current_context();

namespace wp {
void bvh_create_host(vec3* lowers, vec3* uppers, int num_items, int constructor_type, BVH& bvh, int leaf_size);
void bvh_destroy_host(BVH& bvh);

// for LBVH: this will start with some muted leaf nodes, but that is okay, we can still trace up because there parents
// information is still valid the only thing worth mentioning is that when the parent leaf node is also a leaf node, we
// need to recompute its bounds, since their child information are lost for a compact tree such as those from SAH or
// Median constructor, there is no muted leaf nodes
__global__ void bvh_refit_kernel(
    int n,
    const int* __restrict__ parents,
    int* __restrict__ child_count,
    const int* __restrict__ primitive_indices,
    BVHPackedNodeHalf* __restrict__ node_lowers,
    BVHPackedNodeHalf* __restrict__ node_uppers,
    const vec3* __restrict__ item_lowers,
    const vec3* __restrict__ item_uppers
)
{
    int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        bool leaf = node_lowers[index].b;
        int parent = parents[index];

        if (leaf) {
            BVHPackedNodeHalf& lower = node_lowers[index];
            BVHPackedNodeHalf& upper = node_uppers[index];
            // update the leaf node

            // Single-node trees store the root leaf without a parent.
            if (parent == -1 || !node_lowers[parent].b) {
                const int start = lower.i;
                const int end = upper.i;

                bounds3 bound;
                for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
                    const int primitive = primitive_indices[primitive_counter];
                    bound.add_bounds(item_lowers[primitive], item_uppers[primitive]);
                }
                (vec3&)lower = bound.lower;
                (vec3&)upper = bound.upper;
            }
        } else {
            // only keep leaf threads
            return;
        }

        // update hierarchy
        for (;;) {
            parent = parents[index];
            // reached root
            if (parent == -1)
                return;

            // ensure all writes are visible
            __threadfence();

            int finished = atomicAdd(&child_count[parent], 1);

            // if we have are the last thread (such that the parent node is now complete)
            // then update its bounds and move onto the next parent in the hierarchy
            if (finished == 1) {
                BVHPackedNodeHalf& parent_lower = node_lowers[parent];
                BVHPackedNodeHalf& parent_upper = node_uppers[parent];
                if (parent_lower.b)
                // a packed leaf node can still be a parent in LBVH, we need to recompute its bounds
                // since we've lost its left and right child node index in the muting process
                {
                    // update the leaf node
                    int parent_parent = parents[parent];

                    // only need to compute bound when this is a valid leaf node
                    if (parent_parent == -1 || !node_lowers[parent_parent].b) {
                        const int start = parent_lower.i;
                        const int end = parent_upper.i;
                        bounds3 bound;
                        for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
                            const int primitive = primitive_indices[primitive_counter];
                            bound.add_bounds(item_lowers[primitive], item_uppers[primitive]);
                        }

                        (vec3&)parent_lower = bound.lower;
                        (vec3&)parent_upper = bound.upper;
                    }
                } else {
                    const int left_child = parent_lower.i;
                    const int right_child = parent_upper.i;

                    vec3 left_lower = (vec3&)(node_lowers[left_child]);
                    vec3 left_upper = (vec3&)(node_uppers[left_child]);
                    vec3 right_lower = (vec3&)(node_lowers[right_child]);
                    vec3 right_upper = (vec3&)(node_uppers[right_child]);

                    // union of child bounds
                    vec3 lower = min(left_lower, right_lower);
                    vec3 upper = max(left_upper, right_upper);

                    // write new BVH nodes
                    (vec3&)parent_lower = lower;
                    (vec3&)parent_upper = upper;
                }
                // move onto processing the parent
                index = parent;
            } else {
                // parent not ready (we are the first child), terminate thread
                break;
            }
        }
    }
}

/////////////////////////////////////////////////////////////////////////////////////////////

// Create a linear BVH as described in Fast and Simple Agglomerative LBVH construction
// this is a bottom-up clustering method that outputs one node per-leaf
//
// What the layout of the sort key depends on, and the layout itself (see lbvh_key_layout and
// lbvh_morton_bits_for_item_size). All of it stays on the device, so that choosing the layout needs no CPU<->GPU sync.
struct LBVHKeyState {
    // largest group id as uint32_t: 0 without groups, 0xFFFFFFFF for the fixed layout
    uint32_t max_group;
    // smallest item, measured by the longest edge of its bounds
    float min_item_size;
    // set by compute_total_inv_edges_and_key_layout
    LBVHKeyLayout layout;
};

class LinearBVHBuilderGPU {
public:
    LinearBVHBuilderGPU();
    ~LinearBVHBuilderGPU();

    // takes a bvh (host ref), and pointers to the GPU lower and upper bounds for each triangle
    bool build(
        BVH& bvh,
        const vec3* item_lowers,
        const vec3* item_uppers,
        int num_items,
        bounds3* total_bounds,
        int* item_groups
    );

private:
    void* stream;

    // temporary data used during building
    int* indices;
    uint64_t* keys;
    int* deltas;
    int* range_lefts;
    int* range_rights;
    int* num_children;

    // bounds data when total item bounds built on GPU
    vec3* total_lower;
    vec3* total_upper;
    vec3* total_inv_edges;
    // what the sort key layout depends on, and the layout, on the device
    LBVHKeyState* key_state;
};

////////////////////////////////////////////////////////


__global__ void compute_morton_codes(
    const vec3* __restrict__ item_lowers,
    const vec3* __restrict__ item_uppers,
    int n,
    const vec3* grid_lower,
    const vec3* grid_inv_edges,
    int* __restrict__ indices,
    uint64_t* __restrict__ keys,
    const int* __restrict__ item_groups,
    const LBVHKeyState* key_state
)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        vec3 lower = item_lowers[index];
        vec3 upper = item_uppers[index];

        vec3 center = 0.5f * (lower + upper);

        vec3 local = cw_mul((center - grid_lower[0]), grid_inv_edges[0]);

        // Morton code in the low bits, group id above it; see LBVHKeyState for how the 64 bits are split. The keys
        // are sorted as unsigned integers, while the group root lookup and the CPU builders order the groups as
        // signed integers. Group ids that are all nonnegative sort the same either way. With a negative one the
        // field has its full 32 bits (see lbvh_key_layout), and flipping the sign bit gives the signed order.
        const LBVHKeyLayout layout = key_state->layout;
        const uint64_t morton_code = morton3_64(local[0], local[1], local[2], layout.morton_bits);
        const uint32_t sign_flip = key_state->max_group & 0x80000000u;
        const uint64_t group = item_groups ? (static_cast<uint32_t>(item_groups[index]) ^ sign_flip) : 0u;
        const uint64_t key = (group << layout.group_shift) | morton_code;

        indices[index] = index;
        keys[index] = key;
    }
}

// max of two uint32_t for cub::BlockReduce::Reduce; cub::Max was removed in CCCL 3.0 (CUDA 13)
struct MaxU32 {
    __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const { return a > b ? a : b; }
};

// largest group id as uint32_t, reduced on the device so that the key layout needs no CPU<->GPU sync
__global__ void compute_max_group(const int* __restrict__ item_groups, LBVHKeyState* key_state, int n)
{
    typedef cub::BlockReduce<uint32_t, 256> BlockReduce;

    __shared__ typename BlockReduce::TempStorage temp_storage;

    const int blockStart = blockDim.x * blockIdx.x;
    const int numValid = ::min(n - blockStart, blockDim.x);

    const int tid = blockStart + threadIdx.x;
    const uint32_t group = tid < n ? static_cast<uint32_t>(item_groups[tid]) : 0u;

    const uint32_t block_max = BlockReduce(temp_storage).Reduce(group, MaxU32(), numValid);

    if (threadIdx.x == 0)
        atomicMax(&key_state->max_group, block_max);
}

// Common prefix length of adjacent sort keys, in bits (larger means more similar; smaller across groups).
// Equal keys, i.e. primitives whose centroids fall into the same Morton cell, are told apart by their position in
// the sorted order, as in Karras 2012, section 4: a run of equal keys then forms a balanced subtree instead of a
// chain that is one primitive deep per primitive.
__global__ void compute_key_deltas(const uint64_t* __restrict__ keys, int* __restrict__ deltas, int n)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        const uint64_t diff = keys[index] ^ keys[index + 1];
        deltas[index] = (diff == 0) ? 64 + __clz(index ^ (index + 1)) : __clzll(diff);
    }
}

__global__ void build_leaves(
    const vec3* __restrict__ item_lowers,
    const vec3* __restrict__ item_uppers,
    int n,
    const int* __restrict__ indices,
    int* __restrict__ range_lefts,
    int* __restrict__ range_rights,
    BVHPackedNodeHalf* __restrict__ lowers,
    BVHPackedNodeHalf* __restrict__ uppers
)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        const int item = indices[index];

        vec3 lower = item_lowers[item];
        vec3 upper = item_uppers[item];

        // write leaf nodes using position indices and [start, end) range
        lowers[index] = make_node(lower, index, true);
        uppers[index] = make_node(upper, index, false);

        // write leaf key ranges
        range_lefts[index] = index;
        range_rights[index] = index;
    }
}

// this bottom-up process assigns left and right children and combines bounds to form internal nodes
// there is one thread launched per-leaf node, each thread calculates it's parent node and assigns
// itself to either the left or right parent slot, the last child to complete the parent and moves
// up the hierarchy
__global__ void build_hierarchy(
    int n,
    int* root,
    const int* __restrict__ deltas,
    const uint64_t* __restrict__ keys,
    const LBVHKeyState* key_state,
    int* __restrict__ num_children,
    volatile int* __restrict__ range_lefts,
    volatile int* __restrict__ range_rights,
    volatile int* __restrict__ parents,
    volatile BVHPackedNodeHalf* __restrict__ lowers,
    volatile BVHPackedNodeHalf* __restrict__ uppers
)
{
    int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        const int internal_offset = n;
        const int group_shift = key_state->layout.group_shift;

        for (;;) {
            int left = range_lefts[index];
            int right = range_rights[index];

            // check if we are the root node, if so then store out our index and terminate
            if (left == 0 && right == n - 1) {
                *root = index;
                parents[index] = -1;

                break;
            }

            int childCount = 0;

            int parent;

            // group away selection of parent. We need to make sure that:
            // 1) If node spans a single group and exactly one neighbor keeps us in-group, choose that side
            // 2) Otherwise, use the delta rule: merge towards the neighbor with the longer common prefix
            // This is important to make sure that our tree does not mix groups until a single group root is formed.
            bool parent_right = false;
            if (left == 0) {
                parent_right = true;
            } else {
                bool decided = false;
                const uint32_t group_left = (uint32_t)(keys[left] >> group_shift);
                const uint32_t group_right = (uint32_t)(keys[right] >> group_shift);

                // Check if either of the neighbors keep us in the same group
                if (group_left == group_right) {
                    const uint32_t group = group_left;
                    const bool can_go_right_same
                        = (right < n - 1) && ((uint32_t)(keys[right + 1] >> group_shift) == group);
                    const bool can_go_left_same = ((uint32_t)(keys[left - 1] >> group_shift) == group);

                    // If exactly one neighbor keeps us in the same group, choose that side
                    if (can_go_right_same ^ can_go_left_same) {
                        parent_right = can_go_right_same;
                        decided = true;
                    }

                    // If both or neither keep us in the same group, fall through to delta rule
                }

                if (!decided) {
                    // prefer the side with the longer common prefix. The two deltas are never equal: the sort keys
                    // are unique once equal Morton codes are told apart by position (see compute_key_deltas), and in
                    // a sorted sequence of unique keys the neighbors on both sides of a node cannot share the same
                    // prefix length with it.
                    parent_right = (right != n - 1) && (deltas[right] > deltas[left - 1]);
                }
            }

            if (parent_right) {
                parent = right + internal_offset;

                // set parent left child
                parents[index] = parent;
                lowers[parent].i = index;
                range_lefts[parent] = left;

                // ensure above writes are visible to all threads
                __threadfence();

                childCount = atomicAdd(&num_children[parent], 1);
            } else {
                parent = left + internal_offset - 1;

                // set parent right child
                parents[index] = parent;
                uppers[parent].i = index;
                range_rights[parent] = right;

                // ensure above writes are visible to all threads
                __threadfence();

                childCount = atomicAdd(&num_children[parent], 1);
            }

            // if we have are the last thread (such that the parent node is now complete)
            // then update its bounds and move onto the next parent in the hierarchy
            if (childCount == 1) {
                const int left_child = lowers[parent].i;
                const int right_child = uppers[parent].i;

                vec3 left_lower = vec3(lowers[left_child].x, lowers[left_child].y, lowers[left_child].z);

                vec3 left_upper = vec3(uppers[left_child].x, uppers[left_child].y, uppers[left_child].z);

                vec3 right_lower = vec3(lowers[right_child].x, lowers[right_child].y, lowers[right_child].z);


                vec3 right_upper = vec3(uppers[right_child].x, uppers[right_child].y, uppers[right_child].z);

                // bounds_union of child bounds; ensure min on lowers and max on uppers
                vec3 lower = min(left_lower, right_lower);
                vec3 upper = max(left_upper, right_upper);

                // write new BVH nodes
                make_node(lowers + parent, lower, left_child, false);
                make_node(uppers + parent, upper, right_child, false);

                // move onto processing the parent
                index = parent;
            } else {
                // parent not ready (we are the first child), terminate thread
                break;
            }
        }
    }
}

/*
 * LBVH uses a bottom-up constructor which makes variable-sized leaf nodes more challenging to achieve.
 * Simply splitting the ordered primitives into uniform groups of size leaf_size will result in poor
 * quality. Instead, after the hierarchy is built, we convert any intermediate node whose size is
 * <= leaf_size into a new leaf node. This process is done using the new kernel function called
 * mark_packed_leaf_nodes .
 */
__global__ void mark_packed_leaf_nodes(
    int n,
    const int* __restrict__ range_lefts,
    const int* __restrict__ range_rights,
    const int* __restrict__ parents,
    const uint64_t* __restrict__ keys,
    const LBVHKeyState* key_state,
    BVHPackedNodeHalf* __restrict__ lowers,
    BVHPackedNodeHalf* __restrict__ uppers,
    const int leaf_size
)
{
    int node_index = blockDim.x * blockIdx.x + threadIdx.x;
    if (node_index < n) {
        const int group_shift = key_state->layout.group_shift;
        // mark the node as leaf if its range is less than leaf_size or it is deeper than BVH_QUERY_STACK_SIZE
        // this will forever mute its child nodes so that they will never be accessed

        // calculate depth
        int depth = 1;
        int parent = parents[node_index];
        while (parent != -1) {
            parent = parents[parent];
            depth++;
        }

        int left = range_lefts[node_index];
        // the LBVH constructor's range is defined as left <= i <= right
        // we need to convert it to our convention: left <= i < right
        int right = range_rights[node_index] + 1;

        // avoid creating packed leaves that straddle group boundaries
        bool single_group = true;
        const uint64_t group_left = keys[left] >> group_shift;
        const uint64_t group_right = keys[right - 1] >> group_shift;
        single_group = (group_left == group_right);

        if (single_group && (right - left <= leaf_size || depth >= BVH_QUERY_STACK_SIZE)) {
            lowers[node_index].b = 1;
            lowers[node_index].i = left;
            uppers[node_index].i = right;
        }
    }
}


CUDA_CALLABLE inline vec3 Vec3Max(const vec3& a, const vec3& b) { return wp::max(a, b); }
CUDA_CALLABLE inline vec3 Vec3Min(const vec3& a, const vec3& b) { return wp::min(a, b); }

// min of two floats for cub::BlockReduce::Reduce
struct MinF32 {
    __device__ __forceinline__ float operator()(float a, float b) const { return a < b ? a : b; }
};

// total bounds of the items, and the size of the smallest one for the sort key layout (see LBVHKeyState)
__global__ void compute_total_bounds(
    const vec3* item_lowers,
    const vec3* item_uppers,
    vec3* total_lower,
    vec3* total_upper,
    LBVHKeyState* key_state,
    int num_items
)
{
    typedef cub::BlockReduce<vec3, 256> BlockReduce;
    typedef cub::BlockReduce<float, 256> BlockReduceSize;

    __shared__ typename BlockReduce::TempStorage temp_storage;
    __shared__ typename BlockReduceSize::TempStorage temp_storage_size;

    const int blockStart = blockDim.x * blockIdx.x;
    const int numValid = ::min(num_items - blockStart, blockDim.x);

    const int tid = blockStart + threadIdx.x;

    // The reductions and the barrier between them are block-wide operations, so every lane of the block calls them,
    // also in the last block, where the lanes past the last item have nothing to load. numValid keeps those lanes
    // out of the results.
    const bool valid = tid < num_items;
    const vec3 lower = valid ? item_lowers[tid] : vec3(0.0f);
    const vec3 upper = valid ? item_uppers[tid] : vec3(0.0f);

    vec3 block_upper = BlockReduce(temp_storage).Reduce(upper, Vec3Max, numValid);

    // sync threads because second reduce uses same temp storage as first
    __syncthreads();

    vec3 block_lower = BlockReduce(temp_storage).Reduce(lower, Vec3Min, numValid);

    // an item is as large as the longest edge of its bounds
    const vec3 edges = upper - lower;
    const float size = wp::max(edges[0], wp::max(edges[1], edges[2]));
    const float block_min_size = BlockReduceSize(temp_storage_size).Reduce(size, MinF32(), numValid);

    if (threadIdx.x == 0) {
        // write out block results, expanded by the radius
        atomic_max(total_upper, block_upper);
        atomic_min(total_lower, block_lower);
        atomic_min(&key_state->min_item_size, block_min_size);
    }
}

// start values of the reductions that follow: empty total bounds (unless the host supplies them and passes null),
// and what the sort key layout is sized from (see LBVHKeyState). One launch for all of them, on the GPU to avoid a
// CPU->GPU sync point.
__global__ void init_build_reductions(
    vec3* total_lower, vec3* total_upper, LBVHKeyState* key_state, uint32_t max_group_init, float min_item_size_init
)
{
    // a launch always starts a whole block of threads; one of them writes
    if (threadIdx.x == 0) {
        if (total_lower) {
            total_lower[0] = vec3(FLT_MAX);
            total_upper[0] = vec3(-FLT_MAX);
        }
        key_state->max_group = max_group_init;
        key_state->min_item_size = min_item_size_init;
    }
}

// inverse edge lengths of the total bounds and the layout of the sort key, once the reductions are done; on the GPU
// to avoid a CPU->GPU sync point
__global__ void compute_total_inv_edges_and_key_layout(
    const vec3* total_lower, const vec3* total_upper, vec3* total_inv_edges, LBVHKeyState* key_state, bool uniform_scale
)
{
    if (threadIdx.x == 0) {
        vec3 edges = (total_upper[0] - total_lower[0]);
        // One scale for all axes keeps the Morton order of points close to their Euclidean order. Scaling every axis
        // to the full range of the code would stretch a thin cloud into a cube, where points that are neighbors in
        // the code are far apart along the long axes.
        if (uniform_scale)
            edges = vec3(wp::max(edges[0], wp::max(edges[1], edges[2])));
        edges += vec3(0.0001f);

        total_inv_edges[0] = vec3(1.0f / edges[0], 1.0f / edges[1], 1.0f / edges[2]);

        // The Morton code can have every bit the group ids do not need. It takes no more of them than it needs for
        // a cell of its grid to be as small as the smallest item: more would only widen the keys for the sort.
        LBVHKeyLayout layout = lbvh_key_layout(key_state->max_group);
        const float extent = wp::max(edges[0], wp::max(edges[1], edges[2]));
        const int needed_bits = lbvh_morton_bits_for_item_size(extent, key_state->min_item_size);
        if (needed_bits < layout.morton_bits) {
            layout.morton_bits = needed_bits;
            layout.group_shift = 3 * needed_bits;
        }
        key_state->layout = layout;
    }
}


LinearBVHBuilderGPU::LinearBVHBuilderGPU()
    : stream(wp_cuda_stream_get_current())
    , indices(NULL)
    , keys(NULL)
    , deltas(NULL)
    , range_lefts(NULL)
    , range_rights(NULL)
    , num_children(NULL)
    , total_lower(NULL)
    , total_upper(NULL)
    , total_inv_edges(NULL)
    , key_state(NULL)
{
    total_lower = (vec3*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(vec3), "(native:bvh)");
    total_upper = (vec3*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(vec3), "(native:bvh)");
    total_inv_edges = (vec3*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(vec3), "(native:bvh)");
    key_state = (LBVHKeyState*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(LBVHKeyState), "(native:bvh)");
}

LinearBVHBuilderGPU::~LinearBVHBuilderGPU()
{
    free_device_on_stream(WP_CURRENT_CONTEXT, total_lower, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, total_upper, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, total_inv_edges, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, key_state, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, indices, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, keys, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, deltas, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, range_lefts, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, range_rights, stream);
    free_device_on_stream(WP_CURRENT_CONTEXT, num_children, stream);
}


bool LinearBVHBuilderGPU::build(
    BVH& bvh, const vec3* item_lowers, const vec3* item_uppers, int num_items, bounds3* total_bounds, int* item_groups
)
{
    if (!total_lower || !total_upper || !total_inv_edges || !key_state)
        return false;

    // Allocate temporary memory used during building.
    indices
        = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * num_items * 2, "(native:bvh)");  // *2 for radix sort
    keys = (uint64_t*)wp_alloc_device(
        WP_CURRENT_CONTEXT, sizeof(uint64_t) * num_items * 2, "(native:bvh)"
    );  // *2 for radix sort
    deltas = (int*)wp_alloc_device(
        WP_CURRENT_CONTEXT, sizeof(int) * num_items, "(native:bvh)"
    );  // highest differentiating bit between keys for item i and i+1
    range_lefts = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh.max_nodes, "(native:bvh)");
    range_rights = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh.max_nodes, "(native:bvh)");
    num_children = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh.max_nodes, "(native:bvh)");
    if ((num_items > 0 && (!indices || !keys || !deltas))
        || (bvh.max_nodes > 0 && (!range_lefts || !range_rights || !num_children)))
        return false;

    // The sort key layout is sized on the device from LBVHKeyState. The fixed layout, with or without groups, keeps
    // a full 32-bit group id field and 10 Morton bits per axis. The adaptive layout sizes the group id field from
    // the largest group id, which is 0 without groups and is otherwise reduced below, and the Morton code from the
    // smallest item.
    const uint32_t max_group_init = bvh.adaptive_world_id_width ? 0u : 0xFFFFFFFFu;

    if (total_bounds) {
        // total bounds supplied by the host: upload them. The item sizes are not reduced on this path, and a
        // smallest size of zero lets the Morton code keep every bit it can have.
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, total_lower, &total_bounds->lower[0], sizeof(vec3));
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, total_upper, &total_bounds->upper[0], sizeof(vec3));
        wp_launch_device(
            WP_CURRENT_CONTEXT, init_build_reductions, 1,
            (static_cast<vec3*>(nullptr), static_cast<vec3*>(nullptr), key_state, max_group_init, 0.0f)
        );
    } else {
        // total_lower := +FLT_MAX, total_upper := -FLT_MAX, and the start values of the key state
        wp_launch_device(
            WP_CURRENT_CONTEXT, init_build_reductions, 1, (total_lower, total_upper, key_state, max_group_init, FLT_MAX)
        );

        // compute the total bounds and the smallest item on the GPU
        wp_launch_device(
            WP_CURRENT_CONTEXT, compute_total_bounds, num_items,
            (item_lowers, item_uppers, total_lower, total_upper, key_state, num_items)
        );
    }

    if (item_groups && bvh.adaptive_world_id_width) {
        wp_launch_device(WP_CURRENT_CONTEXT, compute_max_group, num_items, (item_groups, key_state, num_items));
    }

    // compute the inverse of the total edge lengths and the layout of the sort key. Items given by one array as
    // both bounds are points; without groups their Morton grid gets one scale for all axes.
    const bool uniform_scale = item_lowers == item_uppers && !item_groups;
    wp_launch_device(
        WP_CURRENT_CONTEXT, compute_total_inv_edges_and_key_layout, 1,
        (total_lower, total_upper, total_inv_edges, key_state, uniform_scale)
    );

    // assign Morton code based on the centroid of each item, combined with its group id into the 64-bit sort key
    wp_launch_device(
        WP_CURRENT_CONTEXT, compute_morton_codes, num_items,
        (item_lowers, item_uppers, num_items, total_lower, total_inv_edges, indices, keys, item_groups, key_state)
    );

    // sort items based on the 64-bit key (group id in the high bits, Morton code in the low bits)
    if (!radix_sort_pairs_device(WP_CURRENT_CONTEXT, keys, indices, num_items))
        return false;
    if (!wp_memcpy_d2d(WP_CURRENT_CONTEXT, bvh.primitive_indices, indices, sizeof(int) * num_items))
        return false;

    // calculate deltas between adjacent keys
    wp_launch_device(WP_CURRENT_CONTEXT, compute_key_deltas, num_items, (keys, deltas, num_items - 1));

    // initialize leaf nodes
    wp_launch_device(
        WP_CURRENT_CONTEXT, build_leaves, num_items,
        (item_lowers, item_uppers, num_items, indices, range_lefts, range_rights, bvh.node_lowers, bvh.node_uppers)
    );

    // reset children count, this is our atomic counter so we know when an internal node is complete, only used during
    // building
    wp_memset_device(WP_CURRENT_CONTEXT, num_children, 0, sizeof(int) * bvh.max_nodes);

    // build the tree and internal node bounds
    wp_launch_device(
        WP_CURRENT_CONTEXT, build_hierarchy, num_items,
        (num_items, bvh.root, deltas, keys, key_state, num_children, range_lefts, range_rights, bvh.node_parents,
         bvh.node_lowers, bvh.node_uppers)
    );
    wp_launch_device(
        WP_CURRENT_CONTEXT, mark_packed_leaf_nodes, bvh.max_nodes,
        (bvh.max_nodes, range_lefts, range_rights, bvh.node_parents, keys, key_state, bvh.node_lowers, bvh.node_uppers,
         bvh.leaf_size)
    );

    return true;
}

// buffer_size is the number of T, not the number of bytes
template <typename T> T* make_device_buffer_of(void* context, T* host_buffer, size_t buffer_size)
{
    T* device_buffer = (T*)wp_alloc_device(context, sizeof(T) * buffer_size, "(native:bvh)");
    ;
    wp_memcpy_h2d(context, device_buffer, host_buffer, sizeof(T) * buffer_size);

    return device_buffer;
}

void copy_host_tree_to_device(void* context, BVH& bvh_host, BVH& bvh_device_on_host)
{
    // Skip the reorder for cuBQL trees: it scrambles cuBQL's natural
    // contiguous child-pair layout (root at 0, children at offset/offset+1)
    // and hurts ray traversal cache behaviour. Grouped BVHs are already
    // reordered by the builder so they don't need it either.
    if (!bvh_host.item_groups && bvh_host.constructor_type != BVH_CONSTRUCTOR_CUBQL) {
        reorder_top_down_bvh(bvh_host);
    }

    bvh_device_on_host.num_nodes = bvh_host.num_nodes;
    bvh_device_on_host.num_leaf_nodes = bvh_host.num_leaf_nodes;
    bvh_device_on_host.max_nodes = bvh_host.max_nodes;
    bvh_device_on_host.num_items = bvh_host.num_items;
    bvh_device_on_host.max_depth = bvh_host.max_depth;
    bvh_device_on_host.leaf_size = bvh_host.leaf_size;
    bvh_device_on_host.constructor_type = bvh_host.constructor_type;

    bvh_device_on_host.root = (int*)wp_alloc_device(context, sizeof(int), "(native:bvh)");
    wp_memcpy_h2d(context, bvh_device_on_host.root, bvh_host.root, sizeof(int));
    bvh_device_on_host.context = context;

    bvh_device_on_host.node_lowers = make_device_buffer_of(context, bvh_host.node_lowers, bvh_host.max_nodes);
    bvh_device_on_host.node_uppers = make_device_buffer_of(context, bvh_host.node_uppers, bvh_host.max_nodes);
    bvh_device_on_host.node_parents = make_device_buffer_of(context, bvh_host.node_parents, bvh_host.max_nodes);
    bvh_device_on_host.primitive_indices
        = make_device_buffer_of(context, bvh_host.primitive_indices, bvh_host.num_items);
}

// Create in-place given an existing descriptor. Release partial allocations on failure.
bool bvh_create_device(
    void* context,
    vec3* lowers,
    vec3* uppers,
    int num_items,
    int constructor_type,
    int* groups,
    int leaf_size,
    int adaptive_world_id_width,
    BVH& bvh_device_on_host
)
{
    ContextGuard guard(context);
    bvh_device_on_host = {};
    if (constructor_type == BVH_CONSTRUCTOR_CUBQL) {
        if (groups) {
            wp::set_error_string("Warp error: grouped BVHs are not supported with cuBQL construction");
            return false;
        }
        cubql_bvh_create_device(context, lowers, uppers, num_items, leaf_size, bvh_device_on_host);
        bvh_device_on_host.constructor_type = constructor_type;
        return num_items == 0 || bvh_device_on_host.node_lowers;
    }

    if (constructor_type == BVH_CONSTRUCTOR_SAH || constructor_type == BVH_CONSTRUCTOR_MEDIAN)
    // CPU based constructors
    {
        // copy bounds back to CPU
        std::vector<vec3> lowers_host(num_items);
        std::vector<vec3> uppers_host(num_items);
        wp_memcpy_d2h(WP_CURRENT_CONTEXT, lowers_host.data(), lowers, sizeof(vec3) * num_items);
        wp_memcpy_d2h(WP_CURRENT_CONTEXT, uppers_host.data(), uppers, sizeof(vec3) * num_items);

        // copy groups back to CPU (if exists)
        std::vector<int> groups_host(num_items);
        int* groups_host_ptr = nullptr;
        if (groups) {
            wp_memcpy_d2h(WP_CURRENT_CONTEXT, groups_host.data(), groups, sizeof(int) * num_items);
            groups_host_ptr = groups_host.data();
        }

        // run CPU based constructor
        wp::BVH bvh_host;
        wp::bvh_create_host(
            lowers_host.data(), uppers_host.data(), num_items, constructor_type, groups_host_ptr, leaf_size, bvh_host
        );

        // copy host tree to device
        wp::copy_host_tree_to_device(WP_CURRENT_CONTEXT, bvh_host, bvh_device_on_host);
        // replace host bounds with device bounds
        bvh_device_on_host.item_lowers = lowers;
        bvh_device_on_host.item_uppers = uppers;
        bvh_device_on_host.item_groups = groups;
        bvh_device_on_host.constructor_type = constructor_type;
        bvh_device_on_host.adaptive_world_id_width = adaptive_world_id_width;
        // node_counts is not allocated for host tree
        bvh_device_on_host.node_counts
            = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh_device_on_host.max_nodes, "(native:bvh)");
        wp::bvh_destroy_host(bvh_host);
        if (num_items > 0 && !bvh_device_on_host.node_lowers) {
            bvh_destroy_device(bvh_device_on_host, /*free_on_current_stream=*/true);
            return false;
        }
    } else if (constructor_type == BVH_CONSTRUCTOR_LBVH) {
        bvh_device_on_host.leaf_size = leaf_size;
        bvh_device_on_host.num_items = num_items;
        bvh_device_on_host.item_lowers = lowers;
        bvh_device_on_host.item_uppers = uppers;
        bvh_device_on_host.item_groups = groups;
        bvh_device_on_host.context = context ? context : wp_cuda_context_get_current();
        bvh_device_on_host.constructor_type = constructor_type;
        bvh_device_on_host.adaptive_world_id_width = adaptive_world_id_width;
        if (num_items == 0) {
            return true;
        }
        bvh_device_on_host.max_nodes = 2 * num_items - 1;
        bvh_device_on_host.num_leaf_nodes = num_items;
        const size_t node_bytes = sizeof(BVHPackedNodeHalf) * bvh_device_on_host.max_nodes;
        bvh_device_on_host.node_lowers
            = (BVHPackedNodeHalf*)wp_alloc_device(WP_CURRENT_CONTEXT, node_bytes, "(native:bvh)");
        bvh_device_on_host.node_uppers
            = (BVHPackedNodeHalf*)wp_alloc_device(WP_CURRENT_CONTEXT, node_bytes, "(native:bvh)");
        bvh_device_on_host.node_parents
            = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh_device_on_host.max_nodes, "(native:bvh)");
        bvh_device_on_host.node_counts
            = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * bvh_device_on_host.max_nodes, "(native:bvh)");
        bvh_device_on_host.root = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int), "(native:bvh)");
        bvh_device_on_host.primitive_indices
            = (int*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(int) * num_items, "(native:bvh)");
        if (!bvh_device_on_host.node_lowers || !bvh_device_on_host.node_uppers || !bvh_device_on_host.node_parents
            || !bvh_device_on_host.node_counts || !bvh_device_on_host.root || !bvh_device_on_host.primitive_indices
            || !wp_memset_device(WP_CURRENT_CONTEXT, bvh_device_on_host.node_lowers, 0, node_bytes)
            || !wp_memset_device(WP_CURRENT_CONTEXT, bvh_device_on_host.node_uppers, 0, node_bytes)) {
            bvh_destroy_device(bvh_device_on_host, /*free_on_current_stream=*/true);
            return false;
        }

        LinearBVHBuilderGPU builder;
        if (!builder.build(bvh_device_on_host, lowers, uppers, num_items, nullptr, groups)) {
            bvh_destroy_device(bvh_device_on_host, /*free_on_current_stream=*/true);
            return false;
        }
    } else {
        wp::set_error_string("Warp error: unrecognized GPU BVH constructor type: %d", constructor_type);
        return false;
    }
    return true;
}

void bvh_destroy_device(BVH& bvh, bool free_on_current_stream)
{
    ContextGuard guard(bvh.context);
    void* stream = wp_cuda_stream_get_current();
    auto free_buffer = [free_on_current_stream, stream](void* ptr) {
        if (free_on_current_stream) {
            free_device_on_stream(WP_CURRENT_CONTEXT, ptr, stream);
        } else {
            wp_free_device(WP_CURRENT_CONTEXT, ptr);
        }
    };

    free_buffer(bvh.node_lowers);
    bvh.node_lowers = NULL;
    free_buffer(bvh.node_uppers);
    bvh.node_uppers = NULL;
    free_buffer(bvh.node_parents);
    bvh.node_parents = NULL;
    free_buffer(bvh.node_counts);
    bvh.node_counts = NULL;
    free_buffer(bvh.primitive_indices);
    bvh.primitive_indices = NULL;
    free_buffer(bvh.root);
    bvh.root = NULL;
}

void bvh_refit_device(BVH& bvh)
{
    ContextGuard guard(bvh.context);

    if (!bvh.node_lowers || !bvh.node_uppers || !bvh.node_parents || !bvh.node_counts || !bvh.primitive_indices
        || bvh.num_leaf_nodes <= 0) {
        return;
    }

    // clear child counters
    wp_memset_device(WP_CURRENT_CONTEXT, bvh.node_counts, 0, sizeof(int) * bvh.max_nodes);
    wp_launch_device(
        WP_CURRENT_CONTEXT, bvh_refit_kernel, bvh.num_leaf_nodes,
        (bvh.num_leaf_nodes, bvh.node_parents, bvh.node_counts, bvh.primitive_indices, bvh.node_lowers, bvh.node_uppers,
         bvh.item_lowers, bvh.item_uppers)
    );
}

bool bvh_rebuild_device(BVH& bvh)
{
    ContextGuard guard(bvh.context);

    if (bvh.num_items == 0) {
        return true;
    }

    if (bvh.constructor_type == BVH_CONSTRUCTOR_CUBQL) {
        cubql_bvh_rebuild_device(bvh);
        bvh.constructor_type = BVH_CONSTRUCTOR_CUBQL;
        return true;
    }

    LinearBVHBuilderGPU builder;
    if (!builder.build(bvh, bvh.item_lowers, bvh.item_uppers, bvh.num_items, NULL, bvh.item_groups))
        return false;
    bvh.constructor_type = BVH_CONSTRUCTOR_LBVH;
    return true;
}


}  // namespace wp


void wp_bvh_refit_device(uint64_t id)
{
    wp::BVH bvh;
    if (bvh_get_descriptor(id, bvh)) {
        ContextGuard guard(bvh.context);

        wp::bvh_refit_device(bvh);
    }
}

void wp_bvh_rebuild_device(uint64_t id)
{
    wp::BVH bvh;
    if (bvh_get_descriptor(id, bvh)) {
        ContextGuard guard(bvh.context);

        // A cuBQL rebuild reallocates the device buffers, so the BVH struct (pointers
        // and sizes) changes; an in-place LBVH rebuild reuses its buffers, leaving the
        // struct unchanged.
        const bool was_cubql = (bvh.constructor_type == BVH_CONSTRUCTOR_CUBQL);

        if (!wp::bvh_rebuild_device(bvh))
            return;

        // Refresh the host-side descriptor in case any fields changed.
        wp::bvh_add_descriptor(id, bvh);

        // Only the cuBQL path needs the device-side descriptor refreshed. The host->device
        // copy of pageable memory is not CUDA-graph-capture safe, so we must skip it for the
        // in-place LBVH rebuild to keep grouped/LBVH rebuilds capture-safe (its device struct
        // is unchanged anyway).
        if (was_cubql) {
            wp_memcpy_h2d(WP_CURRENT_CONTEXT, (void*)id, &bvh, sizeof(wp::BVH));
        }
    }
}

/*
 * Since we don't even know the number of true leaf nodes, never mention where they are, we will launch
 * the num_items threads, which are identical to the number of leaf nodes in the original tree. The
 * refitting threads will start from the nodes corresponding to the original leaf nodes, which might be
 * muted. However, the muted leaf nodes will still have the pointer to their parents, thus the up-tracing
 * can still work. We will only compute the bounding box of a leaf node if its parent is not a leaf node.
 */
uint64_t wp_bvh_create_device(
    void* context,
    wp::vec3* lowers,
    wp::vec3* uppers,
    int num_items,
    int constructor_type,
    int* groups,
    int leaf_size,
    int adaptive_world_id_width
)
{
    ContextGuard guard(context);
    wp::BVH bvh_device_on_host;
    if (!wp::bvh_create_device(
            WP_CURRENT_CONTEXT, lowers, uppers, num_items, constructor_type, groups, leaf_size, adaptive_world_id_width,
            bvh_device_on_host
        )) {
        return 0;
    }

    // create device-side BVH descriptor
    wp::BVH* bvh_device_ptr = (wp::BVH*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(wp::BVH), "(native:bvh)");
    if (!bvh_device_ptr || !wp_memcpy_h2d(WP_CURRENT_CONTEXT, bvh_device_ptr, &bvh_device_on_host, sizeof(wp::BVH))) {
        free_device_on_stream(WP_CURRENT_CONTEXT, bvh_device_ptr, wp_cuda_stream_get_current());
        wp::bvh_destroy_device(bvh_device_on_host, /*free_on_current_stream=*/true);
        return 0;
    }

    uint64_t bvh_id = (uint64_t)bvh_device_ptr;
    wp::bvh_add_descriptor(bvh_id, bvh_device_on_host);
    return bvh_id;
}


void wp_bvh_destroy_device(uint64_t id)
{
    wp::BVH bvh;
    if (wp::bvh_get_descriptor(id, bvh)) {
        wp::bvh_destroy_device(bvh);
        wp::bvh_rem_descriptor(id);

        // free descriptor
        wp_free_device(WP_CURRENT_CONTEXT, (void*)id);
    }
}

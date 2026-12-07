# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry processing operations.

This module provides functions to process 2D and 3D geometry and their
associated topological data structures (e.g., meshes), and GPU-accelerated
isosurface extraction.

Dense-grid isosurface backends take a 3-D ``wp.float32`` field sampled at grid
nodes and share the :class:`IsoSurfaceBase` interface, so they can be swapped
without changing calling code: :class:`IsoSurfaceMarchingCubes` produces
triangles, and :class:`IsoSurfaceNets` produces triangles or quads.

Sparse extraction skips the dense grid entirely. :func:`sparse_marching_cubes`
takes an implicit function and builds a Lipschitz octree around the level set,
so cost scales with surface area rather than volume. :func:`lipschitz_octree`
and :func:`sparse_marching_cubes_from_cells` expose its two stages separately.

The Python API includes array-level functions, such as :func:`swept_volume_mesh`,
that launch kernels over a whole mesh or grid. The kernel API includes Warp
functions, such as :func:`swept_volume_sdf`, that evaluate a single point and may
be called from your own :func:`warp.kernel` definitions and other Warp functions.

Geometric predicates accept finite binary32 or binary64 sites. Use ``wp.vec2``
or ``wp.vec3`` for binary32 and ``wp.vec2d`` or ``wp.vec3d`` for binary64.
Power predicates take one weight of the same precision per site, in the same
order and in squared-distance units. Exact signs are -1, 0 and +1.
A zero preserves a tie for the caller's boundary or perturbation rule.
Multiply a circle or sphere sign by the orientation sign for a winding-independent
inside test on a nonsingular base.

Scalar calls can occur in divergent control flow. Use ``_with_estimate`` for
a signed FP64 magnitude in determinant units and ``_approx`` for a determinant
in the input precision. For FP64 sites the estimate may round to signed zero
or infinity. Read the separate ``sign`` field for decisions. Only a certified ``_fast_filter`` result carries a usable
sign. Retry uncertain cases with ``_slow_expansion`` on the original operands.
Nonfinite sites and weights are outside the contract: ``_fast_filter`` reports
``PredicateStatus.INVALID`` for them, and every other call returns an unspecified
result.
For the filtered ``_cooperative`` calls, every lane supplies its own query
or passes ``active=False`` for padding. With ``*_slow_expansion_cooperative``,
all lanes supply the same query and receive the same exact sign. Exact calls accept
either caller setting for ``fast_math`` and ``fuse_fp``.

Start with scalar calls. For guidance on when to try cooperative calls or a
separate retry pass, see :doc:`/user_guide/execution_and_performance/geometric_predicates`.
That guide also covers the CUDA block size and stack memory limits of binary64 scalar calls.

Usage:
    This module must be explicitly imported::

        import warp.geometry
"""

# isort: skip_file

# category: Python API

from warp._src.geometry.iso_surface import IsoSurfaceBase as IsoSurfaceBase
from warp._src.geometry.marching_cubes import IsoSurfaceMarchingCubes as IsoSurfaceMarchingCubes
from warp._src.geometry.surface_nets import IsoSurfaceNets as IsoSurfaceNets
from warp._src.geometry.sparse_marching_cubes import (
    lipschitz_octree as lipschitz_octree,
    sparse_marching_cubes as sparse_marching_cubes,
    sparse_marching_cubes_from_cells as sparse_marching_cubes_from_cells,
)
from warp._src.geometry import OBBMeasureType as OBBMeasureType
from warp._src.geometry import oriented_bounding_box as oriented_bounding_box
from warp._src.geometry import oriented_bounding_boxes as oriented_bounding_boxes
from warp._src.geometry import SweptVolumeSignMode as SweptVolumeSignMode
from warp._src.geometry import delaunay_edge_flip as delaunay_edge_flip
from warp._src.geometry import swept_volume_bounds as swept_volume_bounds
from warp._src.geometry import swept_volume_field as swept_volume_field
from warp._src.geometry import swept_volume_mesh as swept_volume_mesh

# Don't expose these quite yet in case we want to change the naming conventions.
# from warp._src.geometry import in_circle as in_circle
# from warp._src.geometry import signed_area as signed_area
from warp._src.geometry import tri_tri_adjacency as tri_tri_adjacency

# category: Kernel API

from warp._src.geometry.closest import SegmentFeature as SegmentFeature
from warp._src.geometry.closest import TriangleFeature as TriangleFeature
from warp._src.geometry.closest import closest_point_point_tri as closest_point_point_tri

from warp._src.geometry.closest import closest_point_seg_seg as closest_point_seg_seg
from warp._src.geometry.closest import closest_point_seg_tri as closest_point_seg_tri

from warp._src.geometry import find_triangle_neighbor_edge_index as find_triangle_neighbor_edge_index
from warp._src.geometry.intersect import intersect_aabb_aabb as intersect_aabb_aabb
from warp._src.geometry.intersect import intersect_seg_aabb as intersect_seg_aabb
from warp._src.geometry.intersect import intersect_seg_tri as intersect_seg_tri
from warp._src.geometry.intersect import intersect_tri_aabb as intersect_tri_aabb
from warp._src.geometry.intersect import intersect_tri_tri as intersect_tri_tri
from warp._src.geometry.intersect import intersect_tri_tri_self as intersect_tri_tri_self
from warp._src.geometry import super_fibonacci as super_fibonacci
from warp._src.geometry import swept_volume_sdf as swept_volume_sdf

from warp._src.geometry._predicate_math import (
    PredicateEstimate as PredicateEstimate,
    PredicateFilterResult as PredicateFilterResult,
    PredicateStatus as PredicateStatus,
)
from warp._src.geometry.predicates import (
    incircle as incircle,
    incircle_approx as incircle_approx,
    incircle_cooperative as incircle_cooperative,
    incircle_fast_filter as incircle_fast_filter,
    incircle_slow_expansion as incircle_slow_expansion,
    incircle_slow_expansion_cooperative as incircle_slow_expansion_cooperative,
    incircle_weighted as incircle_weighted,
    incircle_weighted_approx as incircle_weighted_approx,
    incircle_weighted_cooperative as incircle_weighted_cooperative,
    incircle_weighted_fast_filter as incircle_weighted_fast_filter,
    incircle_weighted_slow_expansion as incircle_weighted_slow_expansion,
    incircle_weighted_slow_expansion_cooperative as incircle_weighted_slow_expansion_cooperative,
    incircle_weighted_with_estimate as incircle_weighted_with_estimate,
    incircle_with_estimate as incircle_with_estimate,
    insphere as insphere,
    insphere_approx as insphere_approx,
    insphere_cooperative as insphere_cooperative,
    insphere_fast_filter as insphere_fast_filter,
    insphere_slow_expansion as insphere_slow_expansion,
    insphere_slow_expansion_cooperative as insphere_slow_expansion_cooperative,
    insphere_weighted as insphere_weighted,
    insphere_weighted_approx as insphere_weighted_approx,
    insphere_weighted_cooperative as insphere_weighted_cooperative,
    insphere_weighted_fast_filter as insphere_weighted_fast_filter,
    insphere_weighted_slow_expansion as insphere_weighted_slow_expansion,
    insphere_weighted_slow_expansion_cooperative as insphere_weighted_slow_expansion_cooperative,
    insphere_weighted_with_estimate as insphere_weighted_with_estimate,
    insphere_with_estimate as insphere_with_estimate,
    orient2d as orient2d,
    orient2d_approx as orient2d_approx,
    orient2d_cooperative as orient2d_cooperative,
    orient2d_fast_filter as orient2d_fast_filter,
    orient2d_slow_expansion as orient2d_slow_expansion,
    orient2d_slow_expansion_cooperative as orient2d_slow_expansion_cooperative,
    orient2d_with_estimate as orient2d_with_estimate,
    orient3d as orient3d,
    orient3d_approx as orient3d_approx,
    orient3d_cooperative as orient3d_cooperative,
    orient3d_fast_filter as orient3d_fast_filter,
    orient3d_slow_expansion as orient3d_slow_expansion,
    orient3d_slow_expansion_cooperative as orient3d_slow_expansion_cooperative,
    orient3d_with_estimate as orient3d_with_estimate,
)

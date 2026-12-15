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

Scalar calls can occur in divergent control flow. The base call of each family,
such as :func:`orient3d`, returns ``(sign, estimate, valid)``, which a kernel
unpacks into three variables. ``sign`` is the exact sign as an ``int32``.
``estimate`` is NaN unless the call passes ``estimate=True``, which requests an
approximate determinant in the precision of the sites. Pass the flag as a
constant: with a variable, the kernel compiles both paths. ``valid`` is ``False``
when a site or weight is not finite. Use ``_approx`` for a differentiable
determinant in the input precision, whose sign can be wrong near a tie. Only a
certified ``_fast_filter`` result carries a usable sign. Retry uncertain cases
with ``_slow_expansion`` on the original operands.
The base call reports nonfinite sites and weights through ``valid``, and
``_fast_filter`` reports them as ``PredicateStatus.INVALID``. Every other call
returns an unspecified result for them.
The ``tile_`` calls, such as :func:`tile_orient3d`, let the lanes of a tiled
block share the work of the exact expansion. They take one tile per site and
weight, made with :func:`warp.tile`, and return a tile of signs. Every lane
supplies its own query, and a tile of ``bool`` values marks the padding lanes
as inactive. With ``tile_*_slow_expansion``, all lanes supply the same query and
receive the same exact sign. Exact calls accept either caller setting for
``fast_math`` and ``fuse_fp``.

Start with scalar calls. For guidance on when to try the tile calls or a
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
    PredicateFilterResult as PredicateFilterResult,
    PredicateStatus as PredicateStatus,
)
from warp._src.geometry.predicates import (
    incircle as incircle,
    incircle_approx as incircle_approx,
    incircle_fast_filter as incircle_fast_filter,
    incircle_slow_expansion as incircle_slow_expansion,
    incircle_weighted as incircle_weighted,
    incircle_weighted_approx as incircle_weighted_approx,
    incircle_weighted_fast_filter as incircle_weighted_fast_filter,
    incircle_weighted_slow_expansion as incircle_weighted_slow_expansion,
    insphere as insphere,
    insphere_approx as insphere_approx,
    insphere_fast_filter as insphere_fast_filter,
    insphere_slow_expansion as insphere_slow_expansion,
    insphere_weighted as insphere_weighted,
    insphere_weighted_approx as insphere_weighted_approx,
    insphere_weighted_fast_filter as insphere_weighted_fast_filter,
    insphere_weighted_slow_expansion as insphere_weighted_slow_expansion,
    orient2d as orient2d,
    orient2d_approx as orient2d_approx,
    orient2d_fast_filter as orient2d_fast_filter,
    orient2d_slow_expansion as orient2d_slow_expansion,
    orient3d as orient3d,
    orient3d_approx as orient3d_approx,
    orient3d_fast_filter as orient3d_fast_filter,
    orient3d_slow_expansion as orient3d_slow_expansion,
    tile_incircle as tile_incircle,
    tile_incircle_slow_expansion as tile_incircle_slow_expansion,
    tile_incircle_weighted as tile_incircle_weighted,
    tile_incircle_weighted_slow_expansion as tile_incircle_weighted_slow_expansion,
    tile_insphere as tile_insphere,
    tile_insphere_slow_expansion as tile_insphere_slow_expansion,
    tile_insphere_weighted as tile_insphere_weighted,
    tile_insphere_weighted_slow_expansion as tile_insphere_weighted_slow_expansion,
    tile_orient2d as tile_orient2d,
    tile_orient2d_slow_expansion as tile_orient2d_slow_expansion,
    tile_orient3d as tile_orient3d,
    tile_orient3d_slow_expansion as tile_orient3d_slow_expansion,
)

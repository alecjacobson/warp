warp.geometry
=============

.. automodule:: warp.geometry
   :no-members:

.. currentmodule:: warp.geometry

Python API
----------

.. autosummary::
   :nosignatures:
   :toctree: _generated

   IsoSurfaceBase
   IsoSurfaceMarchingCubes
   IsoSurfaceNets
   OBBMeasureType
   SweptVolumeSignMode
   delaunay_edge_flip
   lipschitz_octree
   oriented_bounding_box
   oriented_bounding_boxes
   sparse_marching_cubes
   sparse_marching_cubes_from_cells
   swept_volume_bounds
   swept_volume_field
   swept_volume_mesh
   tri_tri_adjacency

Kernel API
----------

.. autosummary::
   :nosignatures:
   :toctree: _generated

   PredicateEstimate
   PredicateFilterResult
   PredicateStatus
   SegmentFeature
   TriangleFeature
   closest_point_point_tri
   closest_point_seg_seg
   closest_point_seg_tri
   find_triangle_neighbor_edge_index
   incircle
   incircle_approx
   incircle_cooperative
   incircle_fast_filter
   incircle_slow_expansion
   incircle_slow_expansion_cooperative
   incircle_weighted
   incircle_weighted_approx
   incircle_weighted_cooperative
   incircle_weighted_fast_filter
   incircle_weighted_slow_expansion
   incircle_weighted_slow_expansion_cooperative
   incircle_weighted_with_estimate
   incircle_with_estimate
   insphere
   insphere_approx
   insphere_cooperative
   insphere_fast_filter
   insphere_slow_expansion
   insphere_slow_expansion_cooperative
   insphere_weighted
   insphere_weighted_approx
   insphere_weighted_cooperative
   insphere_weighted_fast_filter
   insphere_weighted_slow_expansion
   insphere_weighted_slow_expansion_cooperative
   insphere_weighted_with_estimate
   insphere_with_estimate
   intersect_aabb_aabb
   intersect_seg_aabb
   intersect_seg_tri
   intersect_tri_aabb
   intersect_tri_tri
   intersect_tri_tri_self
   orient2d
   orient2d_approx
   orient2d_cooperative
   orient2d_fast_filter
   orient2d_slow_expansion
   orient2d_slow_expansion_cooperative
   orient2d_with_estimate
   orient3d
   orient3d_approx
   orient3d_cooperative
   orient3d_fast_filter
   orient3d_slow_expansion
   orient3d_slow_expansion_cooperative
   orient3d_with_estimate
   super_fibonacci
   swept_volume_sdf

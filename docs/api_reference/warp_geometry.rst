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

   SegmentFeature
   TriangleFeature
   closest_point_point_tri
   closest_point_seg_seg
   closest_point_seg_tri
   find_triangle_neighbor_edge_index
   incircle
   incircle_approx
   incircle_weighted
   incircle_weighted_approx
   insphere
   insphere_approx
   insphere_weighted
   insphere_weighted_approx
   intersect_aabb_aabb
   intersect_seg_aabb
   intersect_seg_tri
   intersect_tri_aabb
   intersect_tri_tri
   intersect_tri_tri_self
   orient2d
   orient2d_approx
   orient3d
   orient3d_approx
   super_fibonacci
   swept_volume_sdf
   tile_incircle
   tile_incircle_weighted
   tile_insphere
   tile_insphere_weighted
   tile_orient2d
   tile_orient3d

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate pseudonormals using the incidence of the selected closest feature."""

from typing import Any

import warp as wp


@wp.func
def _face_normal(points: wp.array[Any], indices: wp.array[int], face: int):
    a = points[indices[3 * face]]
    b = points[indices[3 * face + 1]]
    c = points[indices[3 * face + 2]]
    return wp.normalize(wp.cross(b - a, c - a))


@wp.func
def _pseudonormal_test(
    points: wp.array[Any],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: Any,
    offset: Any,
):
    zero = type(offset[0])(0.0)
    if triangle_neighbors.shape[0] != indices.shape[0]:
        return type(offset[0])(wp.nan)
    positive = int(bary[0] > zero) + int(bary[1] > zero) + int(bary[2] > zero)
    normal = type(offset)(zero)
    if positive == 3:
        normal = _face_normal(points, indices, face)
    elif positive == 2:
        edge = int(0)
        if not (bary[1] > zero):
            edge = 1
        elif not (bary[2] > zero):
            edge = 2
        normal = _face_normal(points, indices, face)
        neighbor = triangle_neighbors[3 * face + edge]
        if neighbor >= 0:
            normal += _face_normal(points, indices, neighbor)
    elif positive == 1:
        corner = int(0)
        if bary[1] > zero:
            corner = 1
        elif bary[2] > zero:
            corner = 2
        vertex = indices[3 * face + corner]
        current = face
        previous = int(-1)
        first_edge = (corner + 1) % 3
        other_edge = (corner + 2) % 3
        reversed_fan = bool(False)
        # A manifold vertex is a cycle or a path. For a path, visit both sides
        # of the starting triangle without counting the starting face twice.
        for step in range(indices.shape[0] // 3):
            local = int(0)
            if indices[3 * current + 1] == vertex:
                local = 1
            elif indices[3 * current + 2] == vertex:
                local = 2
            a = points[vertex]
            b = points[indices[3 * current + (local + 1) % 3]]
            c = points[indices[3 * current + (local + 2) % 3]]
            ab = b - a
            ac = c - a
            cross_edges = wp.cross(ab, ac)
            angle = wp.atan2(wp.length(cross_edges), wp.dot(ab, ac))
            normal += angle * wp.normalize(cross_edges)

            next_face = triangle_neighbors[3 * current + (local + 1) % 3]
            if current != face and next_face == previous:
                next_face = triangle_neighbors[3 * current + (local + 2) % 3]
            if current == face:
                next_face = triangle_neighbors[3 * face + first_edge]
            if next_face == face:
                break
            previous = current
            current = next_face
            if current == -1:
                if reversed_fan:
                    break
                reversed_fan = True
                previous = face
                current = triangle_neighbors[3 * face + other_edge]
                if current == -1:
                    break
            if step == indices.shape[0] // 3 - 1:
                # the fan did not close: the adjacency does not describe a manifold vertex
                return type(offset[0])(wp.nan)

    if not wp.isfinite(normal) or wp.length_sq(normal) == zero:
        return type(offset[0])(wp.nan)
    return wp.where(wp.dot(normal, offset) >= zero, type(offset[0])(1.0), type(offset[0])(-1.0))


@wp.func
def pseudonormal_test(
    points: wp.array[wp.vec3],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: wp.vec3,
    offset: wp.vec3,
) -> float:
    """Classify a point using the pseudonormal of its closest mesh feature.

    Supply the barycentric coordinates produced by the closest-point
    search, preserving exact zeros for edges and vertices. Nonpositive coordinates
    are treated as zero, including small negative roundoff; positive coordinates
    are never rounded to zero. Recomputing coordinates from a rounded Cartesian
    point can select a different feature. Triangles must be
    consistently oriented and vertex- and edge-manifold. Closed, nonintersecting
    surfaces are required for inside/outside classification; on an open surface
    the result describes the local oriented side. No geometric epsilon is used.

    Use either ``vec3`` or ``vec3d`` consistently for positions, barycentrics,
    and offset. Arithmetic and the returned scalar use the corresponding
    precision. Double precision requires a caller-supplied closest feature;
    :class:`warp.Mesh` queries use single precision.

    Args:
        points: Vertex positions as a one-dimensional array of ``vec3`` or
            ``vec3d`` values.
        indices: Flattened triangle vertex indices, with three ``int32`` values
            per face. Each index must refer to a vertex in ``points``.
        triangle_neighbors: Flattened ``int32`` adjacency from
            :func:`warp.geometry.tri_tri_adjacency`, with the same length as
            ``indices``. Entry ``3 * f + c`` is the face across the edge opposite
            corner ``c`` of face ``f``, or -1 at a boundary.
        face: Index of the closest triangle, in ``[0, len(indices) // 3)``.
        bary: Three barycentric coordinates of the closest point on ``face``,
            with the same vector type as ``points``.
        offset: Query point minus the closest point, in mesh coordinates,
            with the same vector type as ``points``.

    Returns:
        ``-1.0`` on the inside and ``1.0`` on the outside, including a zero dot
        product. Returns NaN if the pseudonormal is undefined, the adjacency and
        index lengths differ, or the adjacency fan cannot be traversed. The
        return type is ``float32`` for ``vec3`` inputs and
        ``float64`` for ``vec3d`` inputs. The sign is not differentiable.

    Example:

        .. testcode::

            import warp.geometry

            @wp.kernel
            def classify_face_side(
                points: wp.array[wp.vec3], indices: wp.array[int],
                neighbors: wp.array[int], signs: wp.array[float],
            ):
                signs[0] = wp.geometry.pseudonormal_test(
                    points, indices, neighbors, 0,
                    wp.vec3(0.5, 0.25, 0.25), wp.vec3(0.0, 0.0, 1.0)
                )

            vertices = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
            faces = wp.array([0, 1, 2], dtype=wp.int32)
            neighbors = wp.geometry.tri_tri_adjacency(
                faces.reshape((-1, 3)), vertex_count=3, return_neighbor_edge_indices=False
            ).flatten()
            signs = wp.zeros(1)
            wp.launch(classify_face_side, 1, inputs=[vertices, faces, neighbors, signs])
            print(signs.numpy())

        .. testoutput::

            [1.]

        For double-precision inputs and output:

        .. testcode::

            @wp.kernel
            def classify_face_side_double(
                points: wp.array[wp.vec3d], indices: wp.array[int],
                neighbors: wp.array[int], signs: wp.array[wp.float64],
            ):
                signs[0] = wp.geometry.pseudonormal_test(
                    points, indices, neighbors, 0,
                    wp.vec3d(0.5, 0.25, 0.25), wp.vec3d(0.0, 0.0, 1.0)
                )

            vertices_double = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3d)
            signs_double = wp.empty(1, dtype=wp.float64)
            wp.launch(classify_face_side_double, 1, inputs=[vertices_double, faces, neighbors, signs_double])
            print(signs_double.numpy())

        .. testoutput::

            [1.]
    """
    return _pseudonormal_test(points, indices, triangle_neighbors, face, bary, offset)


@wp.func
def pseudonormal_test(
    points: wp.array[wp.vec3d],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    bary: wp.vec3d,
    offset: wp.vec3d,
) -> wp.float64:
    """Classify the closest feature's side in double precision.

    Pass ``vec3d`` positions, barycentrics, and offset; receive a ``float64`` sign.
    The topology requirements and the NaN result are the same as for the
    single-precision overload of :func:`warp.geometry.pseudonormal_test`.
    """
    return _pseudonormal_test(points, indices, triangle_neighbors, face, bary, offset)


@wp.func
def mesh_query_point_sign_normal_with_topology(id: wp.uint64, point: wp.vec3, max_dist: float):
    """Find the closest point and classify its side using mesh topology.

    The mesh must be constructed with ``support_sign_normal_with_topology=True``.
    Triangles must be consistently oriented, vertex- and edge-manifold, with shared
    vertices represented by shared indices. A mesh whose triangles do not share
    vertex indices (a triangle soup) gives incorrect signs without a diagnostic;
    weld its vertices first. A closed, non-self-intersecting surface
    is required for inside/outside classification. Open surfaces give a local side.
    Triangles with zero computed squared area are excluded from the search.

    The closest feature selects its incident face normals without a geometric
    epsilon. Normals and vertex angles are evaluated at query time. Call
    :meth:`warp.Mesh.refit` after editing points, and with
    ``rebuild_topology=True`` after editing indices. Floating-point
    degeneracies and nearly equal distances can still affect classification.
    Sliver triangles can cause cancellation in the single-precision closest-feature
    calculation and produce incorrect signs, even on otherwise valid closed meshes.
    Gradients of the barycentric coordinates with respect to ``point`` are
    supported away from feature transitions; the sign is discrete.

    Args:
        id: Mesh identifier.
        point: Query point in the mesh's local space.
        max_dist: Strict upper bound on the distance to the closest point.

    Returns:
        A :class:`warp.MeshQueryPoint`. ``result`` is true when a face is strictly
        closer than ``max_dist``. ``face``, ``u`` and ``v`` then identify the closest
        point, as for :func:`warp.mesh_query_point_no_sign`. ``sign`` is -1 inside
        and +1 outside (including a zero dot product), or NaN when the pseudonormal
        of the closest feature is undefined or the stored adjacency cannot be
        traversed. A mesh built without topology support, a nonpositive radius and
        an empty mesh return ``result=False``. Kernels compiled in debug mode print
        a message for a mesh without topology support and for a NaN sign.

    Example:

        .. testcode::

            import warp.geometry

            @wp.kernel
            def classify_topology(mesh_id: wp.handle, signs: wp.array[float]):
                query = wp.geometry.mesh_query_point_sign_normal_with_topology(
                    mesh_id, wp.vec3(0.1, 0.1, 0.1), 10.0
                )
                signs[0] = query.sign

            points = wp.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=wp.vec3)
            indices = wp.array([0,2,1, 0,3,2, 0,1,3, 1,2,3], dtype=wp.int32)
            mesh = wp.Mesh(points, indices, support_sign_normal_with_topology=True)
            signs = wp.zeros(1)
            wp.launch(classify_topology, 1, inputs=[mesh.id, signs])
            print(signs.numpy())

        .. testoutput::

            [-1.]"""
    # Bind the callable locally so its implementation participates in the kernel cache key.
    pseudonormal_callback = pseudonormal_test
    return wp._mesh_query_point_sign_normal_with_topology(id, point, max_dist, pseudonormal_callback)


wp._src.context.register_api_function(pseudonormal_test, module="warp.geometry", differentiable=False)
wp._src.context.register_api_function(mesh_query_point_sign_normal_with_topology, module="warp.geometry")

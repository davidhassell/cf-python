import logging
from time import perf_counter

import numpy as np

from cf import atol as cf_atol

logger = logging.getLogger(__name__)


def _ugrid_locate(
    y, x, f, latlon=True, unique=True, atol=None, return_domain_operator=False
):
    """Locate UGRID cells containing points.

    The cells must be defined by a horizontal UGRID discrete axis that
    has 1-d coordinates. The discrete axis indices of the cell
    containing the points are returned.

    The points are defined either within the domain's
    latitude_longitude coordinate system (*latlon* is True), or else
    within the coordinate system that defines the discrete axis cell
    coordinates (*latlon* is False).

    This is a worker function that is called by `cf.locate`.

    .. versionadded:: NEXTVERSION

    .. seealso:: `cf.locate`

    :Parameters:

        y: array_like or `None`
            The Y coordinates of the points to locate, either in units
            of degrees north within the domain's (implied)
            latitude_longitude coordinate system (``latlon=True``), or
            in the same units and coordinate system as the discrete
            axis Y cell coordinates (``latlon=False``).

            A scalar or multi-dimensional array is flattened to
            1-d. If *y* has size 1 and *x* has size greater than 1
            then *y* is automatically broadcast to the shape of
            *x*. `None` is equivalent to an empty list.

        x: array_like or `None`
            The X coordinates of the points to locate, either in units
            of degrees east within the domain's (implied)
            latitude_longitude coordinate system (``latlon=True``), or
            in the same units and coordinate system as the discrete
            axis X cell coordinates (``latlon=False``).

            A scalar or multi-dimensional array is flattened to
            1-d. If *x* has size 1 and *y* has size greater than 1
            then *x* is automatically broadcast to the shape of
            *y*. `None` is equivalent to an empty list.

        f: `Field` or `Domain` or `None`, optional
            The field or domain containing the horizontal UGRID grid.

            If `None` (the default) then a callable function is
            returned, which when called with a field or domain as its
            only positional argument returns the indices for that
            field, i.e ``cf.locate(y, x, f)`` is equivalent to
            ``cf.locate(y, x)(f)``. This returned function may be used
            as a condition in the field or domain's `subspace` and
            `indices` methods, for instance
            ``f.subspace(X=cf.locate(0, 45))`` is equivalent to
            ``f.subspace(X=cf.locate(0, 45, f))``.

        latlon: `bool`, optional
            If True (the default) then *y* and *x* are points in the
            latitude_longitude coordinate system that is explicitly or
            implicitly defined by the domain. If False then *y* and
            *x* are points in the coordinate system of the discrete
            axis cell coordinates.

            When the discrete axis cell coordinates have a
            latitude_longitude coordinate system, *latlon* must be
            True.

            When the discrete axis cell coordinates have a
            non-latitude_longitude coordinate system, it is still
            allowed to provide *y* and *x* points in latitude and
            longitude by setting *latlon* to True. In this case, the
            latitude and longitude points will be automatically
            converted to equivalent points in the coordinate system of
            the discrete axis cell coordinates.

        unique: `bool`, optional
            If True (the default) then return cell indices without
            duplicates, without placeholders for points that are
            out-of-domain (i.e that do not lie inside any cell), and
            sorted into ascending order. If False then an index is
            returned for every point, including placeholders for
            out-of-domain points.

            The out-of-domain placeholder is ``-N-1``, where ``N`` is
            the size of the discrete axis, which is always a non-valid
            index.

            A point on a shared cell boundary may lie in more than one
            cell. Only the first matching cell found in the
            nearest-sub-triangle-centroid search is returned; all
            matches are not returned, and no tie-break is guaranteed
            for equally near candidates.

        atol: `float`, optional
            The absolute tolerance, expressed as a distance, used for
            geometric tests during cell decomposition and point
            location. See `cf.locate` for details. The default value
            is set by the `cf.atol` function.

        return_domain_operator: `bool`, optional
            If True then do not locate cells, but return a callable
            operator that is able to do the locating for the domain
            defined by *f*. The operator is a function that takes the
            same *y*, *x*, *latlon*, and *unique* arguments as this
            function, and also the extra *k_initial* configuration
            parameter. When multiple `_ugrid_locate` calls for the
            same field or domain are expected, using the domain
            operator to do the locating can be much faster. When
            *return_domain_operator* is True, the *y* and *x*
            parameters are ignored (so may both be set to `None`), and
            the *latlon* and *unique* parameters are also ignored.

            Using a domain operator can give a large increase in
            performance over repeated `_ugrid_locate` calls, because
            the kd-tree used in the location of the points is cached
            inside the domain operator, and so does not need to be
            recreated each time a set of points is located.

    :Returns:

        `numpy.ndarray` or function
            The cell indices for the discrete axis that contain the
            points. See the *unique* parameter.

            If *f* is `None` then a function is returned that
            calculates cell indices for a given field or domain.

            If *return_domain_operator* is True then a function is
            returned that, for the field or domain defined by *f*,
            calculates cell indices for the given (Y, X) locations.

    """
    # Get the face_node_connectivity array, and normalise it.
    key, face_node_connectivity = f.domain_topology(
        filter_by_cell=("face",), item=True
    )
    face_node_connectivity = face_node_connectivity.normalise(
        start_index=0, remove_empty_columns=True
    )

    nodes = f.node_coordinates()
    if nodes[0].Y and nodes[1].X:
        nodes_y, nodes_x = nodes
    elif nodes[0].X and nodes[1].Y:
        nodes_x, nodes_y = nodes
    else:
        raise ValueError(
            "Can't locate points for a UGRID domain that does not have "
            f"well-defined X and Y node coordinates: {f!r}"
        )

    # Find the coordinate references for the UGRID face cell
    # coordinates (if there are any). We might need them to convert the
    # y and x points to a different coordinate system.
    cr = None
    cr_latlon = None
    coordinate_references = f.coordinate_references(todict=True)
    if coordinate_references:
        # Find the UGRID face coordinates
        ugrid_axis = f.get_data_axes(key)[0]
        coordinates = f.auxiliary_coordinates(
            filter_by_axis=(ugrid_axis,), axis_mode="exact", todict=True
        )
        coordinate_keys = [k for k, c in coordinates.items() if c.X or c.Y]
        if len(coordinate_keys) != 2:
            raise ValueError(
                "Can't locate points: There are not both X and Y "
                f"face cell auxiliary coordinate constructs in {f!r}"
            )

        # Find the coordinate references
        for c in coordinate_references.values():
            if c.coordinates().issuperset(coordinate_keys):
                if cr is None:
                    cr = c
                else:
                    raise ValueError(
                        "Can't locate points: There are two coordinate "
                        "reference constructs for the X and Y face cell "
                        f"auxiliary coordinate constructs in {f!r}"
                    )
            elif c.identity("") == "grid_mapping_name:latitude_longitude":
                cr_latlon = c

    # Initialise a polygon locator instance
    locator = PolygonWindow(
        nodes_y.array,
        nodes_x.array,
        face_node_connectivity.array,
        cr=cr,
        cr_latlon=cr_latlon,
        atol=atol,
        units_y=nodes_y.Units,
        units_x=nodes_x.Units,
    )

    if return_domain_operator:
        return locator.locate

    # Still here? The find the indices for the points
    return locator.locate(y, x, latlon=latlon, unique=unique)


class PolygonWindow:
    r"""Locate polygon cells that contain points.

    Works for concave, convex, and multipart cells, including cells
    with interior rings.

    Exterior ring vertices are assumed to be ordered anticlockwise and
    interior ring vertices clockwise. Spherical edges are treated as
    minor great-circle arcs.

    .. versionadded:: NEXTVERSION

    .. seealso:: `cf.locate`

                        \o
                         |\
                        / \
        .---.         __===__         .---.         .---.
       /     \       /       \       /     \       /     \
    --'-------'-----'---------'-----'-------'-----'-------'--
               \   /           \   /         \   /
                '-'             '-'           '-'

    """

    def __init__(
        self,
        nodes_y,
        nodes_x,
        face_nodes,
        cr=None,
        cr_latlon=None,
        atol=None,
        units_y=None,
        units_x=None,
        cell_indices=None,
        interior_ring=None,
        n_cells=None,
    ):
        """**Initialisation**

        :Parameters:

            nodes_y: array-like
                The 1-d Y coordinates of the nodes.

            nodes_x: array-like
                The 1-d X coordinates of the nodes.

            face_nodes: array-like
                The 2-d integer ring-node connectivity matrix. For
                UGRID each row represents a face. For polygon
                geometries each row represents one exterior or
                interior ring. The node indices must lie in the range
                [0, N-1], where N is the size of *nodes_y* and
                *nodes_x*. If some rings have fewer vertices than
                others then *face_nodes* must be a `numpy` masked
                array padded with masked elements.

            cell_indices: array-like, optional
                The cell index for each row of *face_nodes*. Rows for
                a cell must be consecutive. By default each row is a
                separate cell.

            interior_ring: array-like, optional
                Boolean flags identifying interior rings. Each interior
                ring must follow its exterior ring, possibly with other
                interior rings between them. By default all rings are
                exterior rings.

            n_cells: `int`, optional
                The number of cells, including any without rings.
                Defaults to the number of rows of *face_nodes*, or one
                more than the largest value of *cell_indices*.

            cr: `None` or `CoordinateReference` or `str`, optional
                The definition of the coordinate system of the mesh
                node coordinates given by *nodes_y* and *nodes_x*. If
                `None` (the default), then a spherical
                latitude_longitude coordinate system is assumed. If
                the string ``'Cartesian'`` then an arbitrary 2-d
                Cartesian coordinate system is assumed, and if
                conversions of points from a latitude_longitude
                coordinate system are required then an exception will
                be raised.

            cr_latlon: `None` or `CoordinateReference`, optional
                The definition of the latitude_longitude coordinate
                system when *latlon* is True. If `None` (the default),
                then the latitude_longitude coordinate system implied
                *cr* is used.

            atol: `float`, optional
                The absolute tolerance, expressed as a distance, used
                for geometric tests during cell decomposition and
                point location. The tolerance expands each
                sub-triangle edge by *atol* in the perpendicular
                direction for point-in-cell tests. Three consecutive
                cell vertices are considered to be collinear if the
                third lies within a distance of *atol* of the line
                through the first two. The distance is in the units
                of the node coordinates for a planar coordinate
                system, or in radians (i.e. on the unit sphere) for
                a spherical one. If `None` (the default) then the
                value returned by `cf.atol` is used. Note that all
                floating-point calculations are carried out at 64-bit
                precision.

            units_y: `Units`or `None`, optional
                The units of the *nodes_y* coordinates. Only required
                if the points are defined within a latitude_longitude
                coordinate system (*latlon* is True) need to be
                converted to points within the coordinate system of
                the discrete axis cell coordinates.

            units_x: `Units` or `None`, optional
                The units of the *nodes_x* coordinates. Only required
                if the points are defined within a latitude_longitude
                coordinate system (*latlon* is True) need to be
                converted to points within the coordinate system of
                the discrete axis cell coordinates.

        """
        if logger.isEnabledFor(logging.DEBUG):
            s0 = perf_counter()
        else:
            s0 = None

        s = s0

        self.cr = cr
        self.cr_latlon = cr_latlon
        self.units_y = units_y
        self.units_x = units_x

        # Parse atol
        if atol is None:
            atol = cf_atol()

        atol = float(atol)
        if atol < 0:
            raise ValueError("atol must be non-negative")

        self.atol = atol

        # Find the grid mapping name
        if cr is None:
            self.grid_mapping = "latitude_longitude"
        elif isinstance(cr, str):
            if cr == "Cartesian":
                self.grid_mapping = cr
            else:
                raise ValueError(
                    "If cr is a string then it must be 'Cartesian'. "
                    f"Got: {cr!r}"
                )
        else:
            identity = cr.identity("")
            if identity.startswith("grid_mapping_name:"):
                self.grid_mapping = identity[18:]
            else:
                raise ValueError(
                    "The cr parameter must be an appropriate "
                    "cf.CoordinateReference object, None, or 'Cartesian'. "
                    f"Got: {cr!r}"
                )

        self.spherical = self.grid_mapping in (
            "latitude_longitude",
            "rotated_latitude_longitude",
        )

        geometry = cell_indices is not None or interior_ring is not None
        if geometry:
            face_nodes, cell_indices, interior_ring, n_cells = (
                self._prepare_rings(
                    nodes_y,
                    nodes_x,
                    face_nodes,
                    cell_indices,
                    interior_ring,
                    n_cells,
                )
            )

        self._set_nodes(nodes_y, nodes_x)
        if s is not None:
            now = perf_counter()
            logger.debug("PolygonWindow: create node vectors: %.6f s", now - s)
            s = now

        s = self._triangulate(face_nodes, s)
        self.hole_parts = {}
        self.triangle_parts = None
        if geometry:
            self._set_ring_parents(
                face_nodes, cell_indices, interior_ring, n_cells
            )
        elif n_cells is not None and n_cells != self.n_cells:
            raise ValueError("n_cells must equal the number of faces")

        self._build_index(s)
        if s0 is not None:
            logger.debug(
                "PolygonWindow: total initialization: %.6f s",
                perf_counter() - s0,
            )

    def _prepare_rings(
        self,
        nodes_y,
        nodes_x,
        face_nodes,
        cell_indices,
        interior_ring,
        n_cells,
    ):
        """Validate ring metadata and normalize ring vertex order.

        Closed rings are made open, and interior rings are reversed
        for anticlockwise triangulation. Masked padding is retained.

        .. versionadded:: NEXTVERSION

        :Parameters:

            nodes_y, nodes_x: array_like
                The Y and X node coordinates.

            face_nodes: array_like
                The masked ring-node connectivity array.

            cell_indices: array_like or `None`
                The cell index for each ring.

            interior_ring: array_like or `None`
                The interior-ring flags.

            n_cells: `int` or `None`
                The number of cells.

        :Returns:

            `tuple`
                Normalized connectivity, cell indices, interior-ring
                flags, and number of cells.

        """
        face_nodes = np.ma.array(face_nodes, copy=True)
        if face_nodes.ndim != 2:
            raise ValueError("face_nodes must be a two-dimensional array")

        n_rings = face_nodes.shape[0]
        if cell_indices is None:
            cell_indices = np.arange(n_rings)
        else:
            cell_indices = np.asarray(cell_indices)
            if (
                cell_indices.shape != (n_rings,)
                or cell_indices.dtype.kind not in "iu"
                or (cell_indices < 0).any()
                or (np.diff(cell_indices.astype(np.int64)) < 0).any()
            ):
                raise ValueError(
                    "cell_indices must be non-negative, ordered integers "
                    "with one entry per ring"
                )

        if n_cells is None:
            n_cells = 0
            if n_rings:
                n_cells = int(cell_indices[-1]) + 1

        if not isinstance(n_cells, (int, np.integer)) or n_cells < 0:
            raise ValueError("n_cells must be a non-negative integer")

        if n_rings and cell_indices[-1] >= n_cells:
            raise ValueError("cell_indices must be less than n_cells")

        if interior_ring is None:
            interior_ring = np.zeros(n_rings, dtype=bool)
        else:
            interior_ring = np.asarray(interior_ring)
            if (
                interior_ring.shape != (n_rings,)
                or not np.isin(interior_ring, (0, 1)).all()
            ):
                raise ValueError("interior_ring must have one 0 or 1 per ring")

            interior_ring = interior_ring.astype(bool)

        nodes_y = np.asarray(nodes_y)
        nodes_x = np.asarray(nodes_x)
        for i in range(n_rings):
            if interior_ring[i] and (
                not i or cell_indices[i] != cell_indices[i - 1]
            ):
                raise ValueError("An interior ring must follow its exterior")

            ids = face_nodes[i].compressed()
            if ids.size and (
                ids.dtype.kind not in "iu"
                or (ids < 0).any()
                or (ids >= nodes_y.size).any()
                or (ids >= nodes_x.size).any()
            ):
                raise ValueError("Ring node indices are out of range")

            if (
                ids.size > 1
                and nodes_y[ids[0]] == nodes_y[ids[-1]]
                and nodes_x[ids[0]] == nodes_x[ids[-1]]
            ):
                ids = ids[:-1]

            if interior_ring[i]:
                ids = ids[::-1]

            face_nodes[i] = np.ma.masked
            face_nodes[i, : ids.size] = ids

        if face_nodes.shape[1] < 3:
            padding = np.ma.masked_all(
                (n_rings, 3 - face_nodes.shape[1]), dtype=face_nodes.dtype
            )
            face_nodes = np.ma.concatenate((face_nodes, padding), axis=1)

        return face_nodes, cell_indices, interior_ring, int(n_cells)

    def _set_ring_parents(
        self, face_nodes, cell_indices, interior_ring, n_cells
    ):
        """Separate hole triangles and map exterior triangles to cells.

        .. versionadded:: NEXTVERSION

        :Parameters:

            face_nodes: `numpy.ma.MaskedArray`
                Normalized ring-node connectivity.

            cell_indices: `numpy.ndarray`
                The cell index of each ring.

            interior_ring: `numpy.ndarray`
                Boolean interior-ring flags.

            n_cells: `int`
                The number of cells, including any without rings.

        :Returns:

            `None`

        """
        ring_triangles = self.triangle_nodes
        ring_parents = self.triangle_parents
        exterior = None
        for ring, is_hole in enumerate(interior_ring):
            if not is_hole:
                exterior = ring
                continue

            triangles = ring_triangles[ring_parents == ring]
            if triangles.size:
                ids = face_nodes[ring].compressed()
                self.hole_parts.setdefault(exterior, []).append(
                    (triangles, self.nodes[ids])
                )

        is_exterior = ~interior_ring[ring_parents]
        self.triangle_parts = ring_parents[is_exterior]
        self.triangle_nodes = ring_triangles[is_exterior]
        self.triangle_parents = cell_indices[self.triangle_parts]
        self.n_cells = n_cells

    def _set_nodes(self, nodes_y, nodes_x):
        """Store node coordinates in Cartesian or unit-sphere form.

        Sets ``self.nodes`` to a float64 array containing 2-d Cartesian
        coordinates or 3-d unit-sphere N-vectors, according to
        ``self.spherical``.

        .. versionadded:: NEXTVERSION

        :Parameters:

            nodes_y: array_like
                The 1-d Y coordinates of the mesh nodes.

            nodes_x: array_like
                The 1-d X coordinates of the mesh nodes.

        :Returns:

            `None`

        """
        # ------------------------------------------------------------
        # Store the nodes as float64 N-d coordinates
        # ------------------------------------------------------------
        nodes_y = np.asarray(nodes_y, dtype=np.float64)
        nodes_x = np.asarray(nodes_x, dtype=np.float64)
        if self.spherical:
            # Spherical polar node coordinates (possibly rotated):
            # Convert to 3-d N-vectors. Array shape is (n_nodes, 3).
            nodes_x = np.radians(nodes_x)
            nodes_y = np.radians(nodes_y)
            cos_nodes_y = np.cos(nodes_y)
            self.nodes = np.column_stack(
                [
                    cos_nodes_y * np.cos(nodes_x),
                    cos_nodes_y * np.sin(nodes_x),
                    np.sin(nodes_y),
                ]
            )
            del cos_nodes_y
        else:
            # 2-d Cartesian node coordinates. Array shape is (n_nodes,
            # 2).
            self.nodes = np.column_stack([nodes_x, nodes_y])

        del nodes_x, nodes_y

    def _triangulate(self, face_nodes, s):
        """Populate triangle node and parent arrays for the mesh.

        Triangular cells are used directly, convex polygons are
        triangulated as fans, and other polygons are triangulated by
        ear clipping. Sets ``self.n_cells``, ``self.max_vertices``,
        ``self.triangle_nodes``, and ``self.triangle_parents``.

        .. versionadded:: NEXTVERSION

        :Parameters:

            face_nodes: array_like
                The 2-d face-node connectivity array. Missing vertices
                must be masked. See `__init__` for details.

            s: `float` or `None`
                Start time for the next timing interval, in seconds
                as returned by `time.perf_counter`, or `None` when
                debug timing is disabled.

        :Returns:

            `float` or `None`
                Start time for the next timing interval. This is
                updated after timed triangulation stages, or returned
                unchanged when no timing is performed.

        """
        # Get the face_node_connectivity Boolean mask (True only where
        # a cell has fewer than the maximum number of vertices per
        # cell)
        face_nodes = np.asanyarray(face_nodes)
        mask = np.ma.getmaskarray(face_nodes)

        if np.ma.isMA(face_nodes):
            # Fill missing values with -1. It is important that this
            # fill value is a valid index of 'self.nodes', a fact that
            # gets used in `_check_convexity`.
            face_nodes = face_nodes.filled(-1)

        self.n_cells, self.max_vertices = face_nodes.shape

        # Find out if each cell is concave or convex
        parents_base = np.arange(
            self.n_cells, dtype=np.min_scalar_type(self.n_cells - 1)
        )

        if self.max_vertices == 3:
            # --------------------------------------------------------
            # All cells are triangles => All cells are convex, and
            # there is no need for any sub-triangulation
            # --------------------------------------------------------
            if not mask.any():
                # All cells have 3 vertices (though some might still be
                # geometrically degenerate)
                self.triangle_nodes = face_nodes
                self.triangle_parents = parents_base
            else:
                # Skip cells with fewer than 3 valid vertices
                valid = (~mask).all(axis=1)
                self.triangle_nodes = face_nodes[valid]
                self.triangle_parents = parents_base[valid]

            all_cells_are_convex = True
        else:
            # --------------------------------------------------------
            # Some cells are not triangles => Some cells might not be
            # convex, and we will need to do some sub-triangulation
            # --------------------------------------------------------
            is_convex = self._check_convexity(face_nodes, mask, self.atol)
            all_cells_are_convex = is_convex.all()
            if s is not None:
                now = perf_counter()
                logger.debug("PolygonWindow: check convexity: %.6f s", now - s)
                s = now

            # Pre-allocate output arrays: Any simple polygon with V
            # vertices triangulates into at most V-2 triangles.
            if not mask.any():
                max_triangles = self.n_cells * (self.max_vertices - 2)
            else:
                max_triangles = int(
                    np.maximum(0, (~mask).sum(axis=1) - 2).sum()
                )

            self.triangle_nodes = np.empty(
                (max_triangles, 3), dtype=face_nodes.dtype
            )
            self.triangle_parents = np.empty(
                max_triangles, dtype=parents_base.dtype
            )
            offset = 0

            # Triangulation of convex polygons using fan triangulation
            # (https://en.wikipedia.org/wiki/Fan_triangulation)
            convex_faces = face_nodes
            convex_mask = mask
            convex_parents = parents_base
            if not all_cells_are_convex:
                convex_faces = convex_faces[is_convex]
                convex_mask = convex_mask[is_convex]
                convex_parents = convex_parents[is_convex]

            n_convex_cells = convex_faces.shape[0]
            if n_convex_cells:
                # There are some convex cells
                convex_cells_have_same_number_of_vertices = (
                    not convex_mask.any()
                )

                vertex_0 = convex_faces[:, 0]
                vertex_k1 = convex_faces[:, 1]
                if not convex_cells_have_same_number_of_vertices:
                    # Create a mask that is True where convex cells have
                    # valid vertices
                    vertex_valid = ~convex_mask
                    valid_0 = vertex_valid[:, 0]
                    valid_k1 = vertex_valid[:, 1]

                for k in range(1, self.max_vertices - 1):
                    vertex_k = vertex_k1
                    vertex_k1 = convex_faces[:, k + 1]

                    if convex_cells_have_same_number_of_vertices:
                        end = offset + n_convex_cells
                        self.triangle_nodes[offset:end, 0] = vertex_0
                        self.triangle_nodes[offset:end, 1] = vertex_k
                        self.triangle_nodes[offset:end, 2] = vertex_k1
                        self.triangle_parents[offset:end] = convex_parents
                        offset = end
                    else:
                        valid_k = valid_k1
                        valid_k1 = vertex_valid[:, k + 1]
                        valid_triangle = valid_0 & valid_k & valid_k1

                        end = offset + int(valid_triangle.sum())
                        self.triangle_nodes[offset:end, 0] = vertex_0[
                            valid_triangle
                        ]
                        self.triangle_nodes[offset:end, 1] = vertex_k[
                            valid_triangle
                        ]
                        self.triangle_nodes[offset:end, 2] = vertex_k1[
                            valid_triangle
                        ]
                        self.triangle_parents[offset:end] = convex_parents[
                            valid_triangle
                        ]
                        offset = end

                del vertex_0, vertex_k, vertex_k1
                if not convex_cells_have_same_number_of_vertices:
                    del (
                        vertex_valid,
                        valid_0,
                        valid_k,
                        valid_k1,
                        valid_triangle,
                    )

            del convex_faces, convex_mask, convex_parents

            if s is not None:
                now = perf_counter()
                logger.debug(
                    "PolygonWindow: fan triangulation: %.6f s", now - s
                )
                s = now

            # Triangulation of concave polygons using the ear clipping
            # algorithm
            # (https://en.wikipedia.org/wiki/Polygon_triangulation)
            #
            # "Concave" here means any polygons that have not been
            # previously registered as being convex, and so it is
            # possible for a polygon that is actually convex to end up
            # going through the ear clipping algorithm.
            if all_cells_are_convex:
                concave_indices = ()
            else:
                concave_indices = np.where(~is_convex)[0]

            del is_convex

            for f_index in concave_indices:
                row_mask = mask[f_index]
                valid_node_ids = face_nodes[f_index, ~row_mask]
                if len(valid_node_ids) < 3:
                    # Skip degenerate cells
                    continue

                # Coordinates of each vertex of this cell
                face_vertices = self.nodes[valid_node_ids]

                # 2-d array of the 0-indexed relative vertex positions of
                # the sub-triangles within the polygon
                try:
                    local_triangles = self._ear_clip(face_vertices, self.atol)
                except ValueError as error:
                    raise ValueError(
                        f"Can't triangulate cell {f_index}: {error}"
                    ) from error

                n_local = len(local_triangles)
                if n_local:
                    end = offset + n_local
                    self.triangle_nodes[offset:end] = valid_node_ids[
                        local_triangles
                    ]
                    self.triangle_parents[offset:end] = f_index
                    offset = end

            del mask, concave_indices, parents_base

            if offset < max_triangles:
                # Trim the arrays if some expected triangles didn't
                # appear (e.g. because the are degenerate cells)
                self.triangle_nodes = self.triangle_nodes[:offset]
                self.triangle_parents = self.triangle_parents[:offset]

            if s is not None:
                now = perf_counter()
                logger.debug("PolygonWindow: ear clipping: %.6f s", now - s)
                s = now

        return s

    def _build_index(self, s):
        """Build the triangle centroid search tree and radius.

        Sets ``self.kdtree`` and ``self.max_cell_radius``. If there are
        no triangles, the tree is `None` and the radius is zero.

        .. versionadded:: NEXTVERSION

        :Parameters:

            s: `float` or `None`
                Start time for the next timing interval, in seconds
                as returned by `time.perf_counter`, or `None` when
                debug timing is disabled.

        :Returns:

            `None`

        """
        from scipy.spatial import cKDTree

        if not len(self.triangle_nodes):
            # No sub-triangles, so return now.
            self.triangle_nodes = np.empty((0, 3), dtype=int)
            self.triangle_parents = np.empty((0,), dtype=int)
            self.max_cell_radius = 0.0
            self.kdtree = None
            return

        # ------------------------------------------------------------
        # Find the centroid coordinates for each sub-triangle, with
        # shape (n_triangles, N) for N-d coordinates.
        #
        # In the 2-d Cartesian case the centroid​=(v1+v2+v3)/3
        #
        # In the 3-d spherical case we use the projected planar
        # centroid, rather than the true spherical area centroid,
        # because it is fast to calculate and guaranteed to lie inside
        # the triangle (which is the main requirement here):
        # centroid​=(v1+v2+v3)/∥v1​+v2​+v3​∥. np.einsum("ij,ij->i", s, s)
        # is an efficient way of calculating ∥s∥=∥v1​+v2​+v3​∥.
        # ------------------------------------------------------------
        centroids = self.nodes[self.triangle_nodes[:, 0]]
        centroids += self.nodes[self.triangle_nodes[:, 1]]
        centroids += self.nodes[self.triangle_nodes[:, 2]]

        if self.spherical:
            norm = np.einsum("ij,ij->i", centroids, centroids)
            norm = np.sqrt(norm, out=norm)
            centroids /= norm[:, None]
        else:
            centroids /= 3.0

        if s is not None:
            now = perf_counter()
            logger.debug(
                "PolygonWindow: centroids calculation: %.6f s", now - s
            )
            s = now

        # ------------------------------------------------------------
        # Compute the maximum cell radius across the entire mesh,
        # i.e. the maximum over all triangles of the straight-line
        # (Euclidean) distance from the triangle's centroid to any one
        # of its three vertices.
        #
        # Note: In the 3-d spherical case, each straight-line chord
        # lies in the sphere's interior, and is not an arc on the
        # sphere's surface.
        #
        # If a point is greater than this Euclidean distance away from
        # all triangle centroids, then it is impossible for it to lie
        # in any sub-triangle, and therefore it can't lie in any cell.
        #
        # Method: Calculate d = ∥v_i-centroid∥ for i=0,1,2, and take
        # the largest of the elements of d.
        #
        # A point within a distance of atol of a sub-triangle's edge
        # is deemed to be inside it, so we add atol to the radius. We
        # also add a small relative margin so that points at the
        # farthest vertex are not excluded by floating-point rounding
        # errors in the kd-tree distance calculation, even when atol
        # is zero.
        # ------------------------------------------------------------
        max_norm_2 = np.float64(0.0)
        for k in range(3):
            v = self.nodes[self.triangle_nodes[:, k]] - centroids
            max_norm_2 = np.maximum(
                max_norm_2,
                np.einsum("ij,ij->i", v, v).max(initial=0.0),
            )

        self.max_cell_radius = np.sqrt(max_norm_2) * (1 + 1e-12) + self.atol
        del v

        if s is not None:
            now = perf_counter()
            logger.debug(
                "PolygonWindow: max_cell_radius calculation: %.6f s", now - s
            )
            s = now

        # ------------------------------------------------------------
        # Create the kd-tree used for nearest-triangle lookups
        # ------------------------------------------------------------
        self.kdtree = cKDTree(
            centroids, compact_nodes=True, balanced_tree=False, copy_data=False
        )

        if s is not None:
            logger.debug(
                "PolygonWindow: kd-tree creation: %.6f s", perf_counter() - s
            )

    def _check_convexity(self, face_nodes, mask, atol, block_size=100_000):
        """Convexity check for all cells.

        :Method:

        Determines whether each cell is strictly convex by checking
        that the interior angle at every pair of adjacent edges is
        strictly less than 180 degrees (i.e. that all consecutive edge
        pairs "turn" in the same direction around the cell perimeter).

        A cell is convex if all of its vertices turn consistently
        anticlockwise or consistently clockwise. The turn at a vertex
        is calculated as the cross product of the vertex's two edges
        (2-d case), or as the dot product of the cell centroid with
        the cross product of the vertex's two edges (3-d case).

        The turn is compared with a tolerance that is proportional to
        the length of the first edge, so that it is equivalent to
        testing the distance of the third vertex from the line
        through the first two vertices. If turn > atol * length then
        it is anticlockwise and if turn < -atol * length then it is
        clockwise.

        If a cell has both anticlockwise and clockwise turns at
        different vertices then the cell is concave.

        If -atol * length <= turn <= atol * length for any vertex,
        then the cell has collinear edges (three vertices lying on
        the same straight line) or degenerate edges (the co-location
        of two adjacent vertices), and is flagged as non-convex.

        Cells are processed in blocks to bound the temporary memory
        needed for vertex coordinates and edge calculations.

        .. versionadded:: NEXTVERSION

        :Parameters:

            face_nodes: `numpy.array`
                The face_node_connectivity array with shape (n_cells,
                max_vertices) that contains the node index of each
                vertex of each cell, padded with ``-1`` when a cell
                has fewer than `max_vertices` vertices.

            mask: `numpy.array`
                The face_node_connectivity mask that has the same
                shape as *face_nodes* and is False for each valid
                vertex of each cell, and True where *face_nodes* is
                padded with ``-1`` for missing vertices.

            atol: `float`
                The positive absolute tolerance used to assess the turn
                of a vertex. See the method description.

            block_size: `int`, optional
                The maximum number of cells processed at once. The
                default is 100,000. Larger values increase peak
                temporary memory usage, approximately in proportion
                to the block size and maximum vertices per cell, but
                require fewer block iterations. For example, for
                spherical quadrilateral cells, each float64 vertex
                array uses about 10 MB at 100,000 cells, or 100 MB at
                1,000,000 cells. Several such arrays coexist, so the
                temporary working set is of the order of tens or
                hundreds of MB, respectively. These estimates exclude
                the input arrays, stored mesh nodes, and the Boolean
                result for the whole mesh.

        :Returns:

            `numpy.array`
                1-d Boolean array of shape (n_cells,) that is True for
                convex cells and False otherwise.

        """
        if face_nodes.shape[1] <= 3:
            # All cells are triangles (or degenerate)
            return (~mask).all(axis=1)

        n_cells = face_nodes.shape[0]
        is_convex = np.empty(n_cells, dtype=bool)
        for start in range(0, n_cells, block_size):
            stop = min(start + block_size, n_cells)
            is_convex[start:stop] = self._check_convexity_block(
                face_nodes[start:stop], mask[start:stop], atol
            )

        return is_convex

    def _check_convexity_block(self, face_nodes, mask, atol):
        """Check convexity for a block of cells.

        The arguments and return value are as for `_check_convexity`,
        restricted to the cells in this block.
        """
        n_cells, max_vertices = face_nodes.shape

        # Coordinates of cell's vertices, with shape (n_cells,
        # max_vertices, N) for N-d coordinates.
        #
        # When a cell has fewer than 'max_vertices' vertices, the
        # array is padded with an arbitrary value, and these dummy
        # vertices are ignored later on by applying the 'mask' Boolean
        # array.
        vertices = self.nodes[face_nodes]

        cells_have_same_number_of_vertices = not mask.any()
        if cells_have_same_number_of_vertices:
            v_next = np.roll(vertices, -1, axis=1)
            v_next_next = np.roll(vertices, -2, axis=1)
        else:
            # Number of vertices for each cell. Array with shape
            # (n_cells,).
            dtype = np.min_scalar_type(max_vertices + 1)
            n_vertices = (~mask).sum(axis=1, dtype=dtype)

            # Column indices. Array with shape (1, max_vertices).
            columns = np.arange(max_vertices, dtype=dtype)
            nv_table = np.arange(max_vertices + 1, dtype=dtype)[:, None]
            safe_nv = np.maximum(nv_table, 1)
            valid_cell = columns < nv_table

            next_table = np.where(
                valid_cell,
                (columns + np.ones((), dtype=dtype)) % safe_nv,
                columns,
            ).astype(dtype, copy=False)
            next2_table = np.where(
                valid_cell,
                (columns + np.asarray(2, dtype=dtype)) % safe_nv,
                columns,
            ).astype(dtype, copy=False)
            del columns

            # Row indices. Array with shape (n_cells, 1).
            rows = np.arange(n_cells, dtype=np.intp)[:, None]

            v_next = vertices[rows, next_table[n_vertices]]
            v_next_next = vertices[rows, next2_table[n_vertices]]
            del rows, next_table, next2_table

        edges1 = v_next - vertices
        edges2 = v_next_next - v_next
        del v_next, v_next_next

        # The turn tolerance for each vertex: atol times the length of
        # the first edge
        tol = np.linalg.norm(edges1, axis=2)
        tol *= atol

        # Work out whether each cell is convex
        if self.spherical:
            if cells_have_same_number_of_vertices:
                centroids = vertices.sum(axis=1)
            else:
                centroids = np.where(mask[:, :, None], 0.0, vertices).sum(
                    axis=1
                )

            del vertices

            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            centroids /= norms
            del norms

            # 3-d scalar triple products ((edges1 x edges2).centroids)
            turns = (
                (
                    edges1[:, :, 1] * edges2[:, :, 2]
                    - edges1[:, :, 2] * edges2[:, :, 1]
                )
                * centroids[:, 0:1]
                + (
                    edges1[:, :, 2] * edges2[:, :, 0]
                    - edges1[:, :, 0] * edges2[:, :, 2]
                )
                * centroids[:, 1:2]
                + (
                    edges1[:, :, 0] * edges2[:, :, 1]
                    - edges1[:, :, 1] * edges2[:, :, 0]
                )
                * centroids[:, 2:3]
            )
            del centroids
        else:
            del vertices
            # 2-d planar cross product (edges1 x edges2)
            turns = (
                edges1[:, :, 0] * edges2[:, :, 1]
                - edges1[:, :, 1] * edges2[:, :, 0]
            )

        del edges1, edges2

        if cells_have_same_number_of_vertices:
            anticlockwise = np.all(turns > tol, axis=1)
            clockwise = np.all(turns < -tol, axis=1)
        else:
            valid = n_vertices >= 3
            anticlockwise = np.all((turns > tol) | mask, axis=1) & valid
            clockwise = np.all((turns < -tol) | mask, axis=1) & valid

        return anticlockwise | clockwise

    def _convert_from_latlon(self, lat, lon):
        """Convert lat/lon points to y/x points in a different CRS.

        The y/x CRS is defined by 'self.cr'. The CRS for the lat/lon
        points is defined by 'self.cr_latlon'. If 'self.cr_latlon' is
        `None` then the shape of the ellipsoid is taken from 'self.cr'
        (and if 'self.cr' is `None` then the ellipsoid is assumed to
        be spherical).

        The returned y and x points will have the same units as the Y
        and X node coordinates, respectively.

        .. versionadded:: NEXTVERSION

        :Parameters:

            lat: `numpy.ndarray`
                The 1-d latitudes in degrees north.

            lon: `numpy.ndarray`
                The 1-d longitudes in degrees east.

        :Returns:

            `numpy.ndarray`, `numpy.ndarray`
                The 1-d y and x arrays.

        """
        for name in ("units_y", "units_x"):
            if getattr(self, name) is None:
                raise ValueError(
                    f"Can't convert latitude_longitude points: {name} "
                    "must be provided to match the node coordinate units"
                )

        try:
            import pyproj
        except Exception:
            raise ImportError(
                "Can't locate points that need converting from latlon, "
                "unless the 'pyproj' library is installed."
            )

        from .mixin.utils.grid_mapping import create_projection_CRS
        from .units import Units

        # Create the source latitude-longitude CRS
        cr_latlon = self.cr_latlon
        if cr_latlon is None:
            cr_latlon = self.cr

        proj_latlon = create_projection_CRS(cr_latlon, "latitude_longitude")
        if proj_latlon is None:
            raise ValueError(
                "Can't locate points: Unable to create a "
                f"latitude_longitude pyproj.CRS object from {cr_latlon!r}"
            )

        # Create the destination CRS
        proj_dst = create_projection_CRS(self.cr, self.grid_mapping)
        if proj_dst is None:
            raise ValueError(
                "Can't locate points: Unable to create a "
                f"{self.grid_mapping} pyproj.CRS object from {self.cr!r}"
            )

        # Create the transform function that converts latitude and
        # longitudes to y and x coordinates
        try:
            transformer = pyproj.Transformer.from_crs(
                proj_latlon, proj_dst, always_xy=True
            )
        except Exception as error:
            raise ValueError(
                "Can't locate points: Unable to create a "
                "pyproj.transformer.Transformer object for converting "
                f"latitude_longitude points to {self.grid_mapping} points: "
                f"{error}"
            )

        # Convert the latitudes and longitudes to y and x coordinates
        try:
            x, y = transformer.transform(
                lon, lat, errcheck=True, radians=False
            )
        except Exception as error:
            raise ValueError(
                "Can't locate points: Unable to convert latitude_longitude "
                f"to {self.grid_mapping} points using "
                f"pyproj.transformer.Transformer: {error}"
            )

        # Make sure that y and x have the same units as the node
        # coordinates
        metres = Units("m")
        if self.units_x.equivalent(metres):
            if self.units_x != metres:
                try:
                    Units.conform(x, metres, self.units_x, inplace=True)
                except ValueError:
                    raise ValueError(
                        "Can't locate points: Unable to convert "
                        f"latitude_longitude points to {self.grid_mapping} "
                        f"points in units of metres"
                    )

        if self.units_y.equivalent(metres):
            if self.units_y != metres:
                try:
                    Units.conform(y, metres, self.units_y, inplace=True)
                except ValueError:
                    raise ValueError(
                        "Can't locate points: Unable to convert "
                        f"latitude_longitude points to {self.grid_mapping} "
                        f"points in units of metres"
                    )

        return y, x

    def _ear_clip(self, cell_vertices, atol):
        """Ear clipping algorithm for individual concave polygons.

        Decomposes the concave polygon into sub-triangles.

        The polygon's vertices must be ordered anticlockwise.

        All tolerance tests are equivalent to testing a distance
        against *atol*, by scaling *atol* by the length of an edge.

        This is deliberately a simple fallback for the relatively few
        cells not handled by vectorized fan triangulation. Its
        worst-case cost is O(n**3), where n is the number of vertices
        in one cell, not the number of mesh cells. Small vertex counts
        are expected, so the containment loop uses scalar tests with
        early exit rather than allocating arrays for each candidate
        ear. Candidate edge vectors and tolerances are computed once.
        Vectorization or an additional visibility-based fan test
        should only be introduced after measuring representative
        fallback cells.

        Adjacent duplicate vertices and vertices lying between their
        neighbours on a straight line (within the tolerance) are
        removed before clipping, and again if no ear can be found.
        Returned indices still refer to the original vertices.
        Fully degenerate polygons produce no triangles. If no valid
        ear remains after this cleanup, a `ValueError` is raised
        rather than emitting an unchecked triangle.

        .. versionadded:: NEXTVERSION

        :Parameters:

            cell_vertices: `numpy.ndarray`
                Coordinates of each vertex of a polygon.

            atol: `float`
                The absolute tolerance, expressed as a distance.

        :Returns:

            `numpy.array`
                2-d array of the 0-indexed relative vertex positions
                of the sub-triangles within the polygon.

        """
        n_vertices, dim = cell_vertices.shape
        # Define a cross product scalar helper, separately for 3-d and
        # 2-d cases.
        if dim == 3:
            centroid = np.mean(cell_vertices, axis=0)
            norm_val = np.linalg.norm(centroid)
            if norm_val > 0:
                normal = centroid / norm_val
            else:
                normal = np.array([0.0, 0.0, 1.0])

            def cross_scalar(v1, v2):
                return float(np.dot(np.cross(v1, v2), normal))

        else:

            def cross_scalar(v1, v2):
                # 2-d cross-product (determinant): v1_x * v2_y - v1_y
                # * v2_x (avoids numpy DeprecationWarning for 2-d
                # np.cross)
                return float(v1[0] * v2[1] - v1[1] * v2[0])

        def length(v):
            return float(np.sqrt(np.dot(v, v)))

        # Determine winding order (anticlockwise vs. clockwise) from
        # the total signed area.
        total_area = 0.0
        for i in range(n_vertices):
            v1 = cell_vertices[i]
            v2 = cell_vertices[(i + 1) % n_vertices]
            total_area += cross_scalar(v1, v2)

        if total_area >= 0:
            sign = 1.0
        else:
            sign = -1.0

        indices = list(range(n_vertices))
        triangles = []

        def remove_redundant_vertices():
            changed = True
            while changed and len(indices) >= 3:
                changed = False
                for i in range(len(indices)):
                    pa = cell_vertices[indices[i - 1]]
                    pb = cell_vertices[indices[i]]
                    pc = cell_vertices[indices[(i + 1) % len(indices)]]
                    e1 = pb - pa
                    e2 = pc - pb
                    if (
                        np.array_equal(pa, pb)
                        or np.array_equal(pb, pc)
                        or (
                            np.dot(e1, e2) >= 0
                            and abs(cross_scalar(e1, e2))
                            <= atol * length(pc - pa)
                        )
                    ):
                        indices.pop(i)
                        changed = True
                        break

        def is_convex(a, b, c):
            v1 = cell_vertices[b] - cell_vertices[a]
            v2 = cell_vertices[c] - cell_vertices[a]
            return sign * cross_scalar(v1, v2) > atol * length(v1)

        def contains_no_other_points(a, b, c, idx_list):
            pa, pb, pc = cell_vertices[a], cell_vertices[b], cell_vertices[c]
            e1 = pb - pa
            e2 = pc - pb
            e3 = pa - pc
            tol1 = -atol * length(e1)
            tol2 = -atol * length(e2)
            tol3 = -atol * length(e3)
            for p_idx in idx_list:
                if p_idx in (a, b, c):
                    continue

                pt = cell_vertices[p_idx]
                if (
                    sign * cross_scalar(e1, pt - pa) >= tol1
                    and sign * cross_scalar(e2, pt - pb) >= tol2
                    and sign * cross_scalar(e3, pt - pc) >= tol3
                ):
                    return False

            return True

        remove_redundant_vertices()
        while len(indices) > 3:
            ear_found = False
            num_verts = len(indices)

            for i in range(num_verts):
                prev_i = indices[(i - 1) % num_verts]
                curr_i = indices[i]
                next_i = indices[(i + 1) % num_verts]

                if is_convex(prev_i, curr_i, next_i):
                    if contains_no_other_points(
                        prev_i, curr_i, next_i, indices
                    ):
                        triangles.append((prev_i, curr_i, next_i))
                        indices.pop(i)
                        ear_found = True
                        break

            if not ear_found:
                previous_size = len(indices)
                remove_redundant_vertices()
                if len(indices) == previous_size:
                    raise ValueError(
                        "No valid ear found after removing redundant "
                        "vertices; check the polygon geometry and atol"
                    )

        if len(indices) == 3:
            a, b, c = indices
            v1 = cell_vertices[b] - cell_vertices[a]
            v2 = cell_vertices[c] - cell_vertices[a]
            turn = sign * cross_scalar(v1, v2)
            tolerance = atol * length(v1)
            if turn < -tolerance:
                raise ValueError(
                    "The final triangle has inconsistent winding; "
                    "check the polygon geometry and atol"
                )
            if turn > tolerance:
                triangles.append(indices)

        return np.array(triangles, dtype=np.intp).reshape(-1, 3)

    def _PiT_edge_test(self, V1, V2, P):
        """Signed edge-side test for points against triangle edges.

        The first returned array is positive when a point lies to the
        left of the directed edge from V1 to V2 (i.e. on the inside
        of an anticlockwise triangle), negative when it lies to the
        right, and zero when it lies on the edge's line. Its
        magnitude is the distance of the point from the line,
        multiplied by the second returned array, which is the
        length of the edge. Comparing the first array with ``atol *
        second`` is therefore equivalent to comparing the distance
        of the point from the line with ``atol``, without needing
        to divide by the edge length (which might be zero for a
        degenerate triangle).

        In the 2-d planar case, the value is the cross product ``(V2
        - V1) x (P - V1)``. In the 3-d spherical (unit sphere
        N-vectors) case it is the scalar triple product ``(V1 x V2)
        . P``, and the edge length is the magnitude of ``V1 x V2``.

        .. versionadded:: NEXTVERSION

        :Parameters:

            V1, V2: `numpy.array`, `numpy.array`
                The coordinates of the two vertices of an edge of each
                triangle. Each array must have shape ``(M, N)`` for M
                triangles in N-d coordinates.

            P: `numpy.array`
                The coordinates of a point to test against each
                triangle. Must have shape ``(M, N)``.

        :Returns:

            `numpy.ndarray`, `numpy.ndarray`
                The edge-side values and the edge lengths, each with
                shape ``(M,)``.

        """
        if self.spherical:
            cross = np.cross(V1, V2)
            value = np.einsum("ij,ij->i", cross, P)
            length = np.sqrt(np.einsum("ij,ij->i", cross, cross))
        else:
            edge = V2 - V1
            value = edge[:, 0] * (P[:, 1] - V1[:, 1]) - edge[:, 1] * (
                P[:, 0] - V1[:, 0]
            )
            length = np.hypot(edge[:, 0], edge[:, 1])

        return value, length

    def _points_in_triangles(self, triangles, points, atol, anticlockwise):
        """True for each point inside its corresponding triangle.

        .. versionadded:: NEXTVERSION

        :Parameters:

            triangles: array_like
                The coordinates of the triangles' vertices. Must have
                shape ``(M, 3, N)`` for M triangles in N-d
                coordinates.

            points: array_like
                The coordinates of the points to test for containment
                in the corresponding triangles. Must have shape ``(M,
                N)`` for M points in N-d coordinates.

            atol: `float`
                The non-negative tolerance for edge containment
                tests, expressed as a distance from an edge.

            anticlockwise: `bool`, optional
                If True then triangle vertices are assumed to be
                ordered anticlockwise, otherwise clockwise.

        :Returns:

            `numpy.ndarray`
                A 1-d Boolean array of shape ``(M,)`` that is True
                where a point lies inside or on the boundary of its
                corresponding triangle (within numerical tolerance),
                and False otherwise.

        """
        A = triangles[:, 0]
        B = triangles[:, 1]
        C = triangles[:, 2]
        P = points

        def passes(V1, V2, P):
            value, length = self._PiT_edge_test(V1, V2, P)
            length *= atol
            if anticlockwise:
                return value >= -length

            return value <= length

        inside = passes(A, B, P)
        if not inside.any():
            return inside

        # Only compute edges 2 and 3 for candidates that passed edge 1
        if not inside.all():
            index = np.flatnonzero(inside)
            A = A[index]
            B = B[index]
            C = C[index]
            P = P[index]
        else:
            index = None

        passed = passes(B, C, P) & passes(C, A, P)

        if index is None:
            return passed

        inside[index] = passed
        return inside

    def _points_in_holes(self, part, points):
        """Find points in a part's holes, excluding their boundaries.

        .. versionadded:: NEXTVERSION

        :Parameters:

            part: `int`
                The exterior ring index.

            points: `numpy.ndarray`
                Point coordinates with shape ``(n_points, N)``.

        :Returns:

            `numpy.ndarray`
                Boolean flags identifying points in a hole but not
                within *atol* of its boundary.

        """
        inside_hole = np.zeros(points.shape[0], dtype=bool)
        for triangles, vertices in self.hole_parts.get(part, ()):
            inside = np.zeros(points.shape[0], dtype=bool)
            for triangle in triangles:
                pending = ~inside
                if not pending.any():
                    break

                indices = np.flatnonzero(pending)
                vertices_triangle = np.broadcast_to(
                    self.nodes[triangle], (indices.size, 3, points.shape[1])
                )
                inside[indices] = self._points_in_triangles(
                    vertices_triangle, points[indices], 0.0, True
                )

            if inside.any():
                indices = np.flatnonzero(inside)
                on_boundary = self._points_near_ring(points[indices], vertices)
                inside[indices[on_boundary]] = False

            inside_hole |= inside

        return inside_hole

    def _points_near_ring(self, points, vertices):
        """Find points within *atol* of a ring's boundary edges.

        Spherical edges are minor great-circle arcs. Planar edges are
        line segments. Triangulation diagonals are not ring edges.

        .. versionadded:: NEXTVERSION

        :Parameters:

            points: `numpy.ndarray`
                Point coordinates with shape ``(n_points, N)``.

            vertices: `numpy.ndarray`
                Ring vertex coordinates with shape ``(n_vertices, N)``.

        :Returns:

            `numpy.ndarray`
                Boolean flags identifying points within *atol* of the
                ring boundary.

        """
        near = np.zeros(points.shape[0], dtype=bool)
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            if self.spherical:
                normal = np.cross(a, b)
                norm = np.linalg.norm(normal)
                if norm:
                    normal /= norm
                    signed = points @ normal
                    projected = points - signed[:, None] * normal
                    projected_norm = np.linalg.norm(projected, axis=1)
                    on_arc = (
                        (np.cross(a, projected) @ normal >= 0)
                        & (np.cross(projected, b) @ normal >= 0)
                        & (projected_norm > 0)
                    )
                    distance = np.arctan2(np.abs(signed), projected_norm)
                    near |= on_arc & (distance <= self.atol)

                for endpoint in (a, b):
                    distance = np.arctan2(
                        np.linalg.norm(np.cross(points, endpoint), axis=1),
                        points @ endpoint,
                    )
                    near |= distance <= self.atol
            else:
                edge = b - a
                length_squared = edge @ edge
                if length_squared:
                    t = np.clip((points - a) @ edge / length_squared, 0, 1)
                    distance = np.linalg.norm(
                        points - (a + t[:, None] * edge), axis=1
                    )
                else:
                    distance = np.linalg.norm(points - a, axis=1)

                near |= distance <= self.atol

        return near

    def locate(self, y, x, latlon=True, unique=True, k_initial=12):
        """Locate UGRID cells containing points.

        The cells are defined by a horizontal UGRID discrete axis that
        has 1-d coordinates.

        The points are defined either within the domain's
        latitude_longitude coordinate system (*latlon* is True), or
        else within the coordinate system that defines the UGRID
        discrete axis cell coordinates (*latlon* is False).

        Works for concave, convex, and multipart cells, including
        cells with holes. Hole boundaries are included in the cell.

        :Method:

        Grid cells are internally decomposed into non-overlapping
        sub-triangles. For each target point, the *k_initial*
        sub-triangles whose centroids are closest to the point are
        initially retrieved and tested for containment. If no match is
        found, and the point has not been identified as being
        out-of-domain, then more sub-triangles with farther-away
        centroids are included, until a match is found or the point
        has been identified as not lying in any cell.

        .. versionadded:: NEXTVERSION

        .. seealso:: `cf.locate`

        :Parameters:

            y: array_like or `None`
                The Y coordinates of the points to locate, either in
                units of degrees north within the domain's (implied)
                latitude_longitude coordinate system
                (``latlon=True``), or in the same units and coordinate
                system as the discrete axis Y cell coordinates
                (``latlon=False``).

                A scalar or multi-dimensional array is flattened to
                1-d. If *y* has size 1 and *x* has size greater than 1
                then *y* is automatically broadcast to the shape of
                *x*. `None` is equivalent to an empty list.

            x: array_like or `None`
                The X coordinates of the points to locate, either in
                units of degrees east within the domain's (implied)
                latitude_longitude coordinate system
                (``latlon=True``), or in the same units and coordinate
                system as the discrete axis X cell coordinates
                (``latlon=False``).

                A scalar or multi-dimensional array is flattened to
                1-d. If *x* has size 1 and *y* has size greater than 1
                then *x* is automatically broadcast to the shape of
                *y*. `None` is equivalent to an empty list.

            latlon: `bool`, optional
                If True (the default) then *y* and *x* are points in
                the latitude_longitude coordinate system that is
                explicitly or implicitly defined by the domain. If
                False then *y* and *x* are points in the coordinate
                system of the discrete axis cell coordinates.

                When the discrete axis cell coordinates have a
                latitude_longitude coordinate system, *latlon* must be
                True.

                When the discrete axis cell coordinates have a
                non-latitude_longitude coordinate system, it is still
                allowed to provide *y* and *x* points in latitude and
                longitude by setting *latlon* to True. In this case,
                the latitude and longitude points will be
                automatically converted to equivalent points in the
                coordinate system of the discrete axis cell
                coordinates.

            unique: `bool`, optional
                If True (the default) then return cell indices without
                duplicates, without placeholders for points that are
                out-of-domain (i.e that do not lie inside any cell),
                and sorted into ascending order. If False then an
                index is returned for every point, including
                placeholders for out-of-domain points.

                The out-of-domain placeholder is ``-N-1``, where ``N``
                is the size of the discrete axis, which is always a
                non-valid index.

                A point on a shared cell boundary may lie in more than
                one cell. Only the first matching cell found in the
                nearest-sub-triangle-centroid search is returned; all
                matches are not returned, and no tie-break is
                guaranteed for equally near candidates.

            k_initial: `int`, optional
                The number of nearest sub-triangle centroids to query
                in the initial k-d tree search when locating a point.
                Grid cells are internally decomposed into
                non-overlapping sub-triangles. For each point to
                locate, the *k_initial* sub-triangles whose centroids
                are closest to the point are retrieved and tested for
                containment. If no match is found from those
                sub-triangles, and the point has not been identified as
                being out-of-domain, then sub-triangles with more
                distant centroids are progressively included until a
                match is found or the point is confirmed not to lie in
                any cell.

                By default, *k_initial* is ``12``. This is usually
                sufficient for locating, without needing to widen the
                search radius, any point in a mesh composed of
                low-aspect-ratio triangles, quadrilaterals, pentagons,
                or hexagons (because for such meshes it is likely both
                that the point lies in one of the cells which share
                the mesh node closest to the point, and that there are
                at most twelve sub-triangles which share that same
                mesh node), but smaller or larger numbers may give
                better performance in individual cases.

        :Returns:

            `numpy.ndarray`
                The cell indices for the discrete axis that contain
                the points. See the *unique* parameter.

        """
        # ------------------------------------------------------------
        # Parse k_initial
        # ------------------------------------------------------------
        k_stop = int(k_initial)
        if k_stop < 1:
            raise ValueError(
                f"k_initial must be a positive integer. Got: {k_initial!r}"
            )

        y, x = self._parse_points(y, x, latlon)
        if not y.size:
            return np.array([], dtype=np.int32)

        return self._locate_points(y, x, unique, k_stop)

    def _parse_points(self, y, x, latlon):
        """Validate, broadcast and convert coordinates to the mesh CRS.

        .. versionadded:: NEXTVERSION

        :Parameters:

            y: array_like or `None`
                The Y coordinates of the points to locate. See
                `locate` for details.

            x: array_like or `None`
                The X coordinates of the points to locate. See
                `locate` for details.

            latlon: `bool`
                Whether the *y* and *x* are points in the
                latitude_longitude coordinate system that is
                explicitly or implicitly defined by the domain. See
                `locate` for details.

        :Returns:

            2-`tuple`
                The parsed y and x coordinates in 1-d numpy arrays
                with float64 data type when non-empty. Empty inputs
                are returned as empty arrays without dtype conversion.

        """
        # ------------------------------------------------------------
        # Parse the y and x points into 1-d float64 numpy arrays with
        # the same number of elements
        # ------------------------------------------------------------
        if y is None:
            y = []

        if x is None:
            x = []

        y = np.ravel(y)
        x = np.ravel(x)

        if not y.size or not x.size:
            if y.size != x.size:
                raise ValueError(
                    f"Incompatible y and x sizes: {y.size} != {x.size}"
                )

            return y, x

        if self.spherical and y.size and np.abs(y).max() > 90:
            # Spherical polar latitudes (possibly rotated) must be in
            # the range [-90, 90]
            raise ValueError(
                "Can't find cell locations: Latitudes must be in "
                f"the range [-90, 90]. Got a value of {np.abs(y).max()}"
            )

        if y.size == 1 and x.size > 1:
            y = np.full_like(x, y, dtype=np.float64)
            x = x.astype(np.float64, copy=False)
        elif x.size == 1 and y.size > 1:
            x = np.full_like(y, x, dtype=np.float64)
            y = y.astype(np.float64, copy=False)
        elif y.size != x.size:
            raise ValueError(
                f"Incompatible y and x sizes: {y.size} != {x.size}"
            )
        else:
            y = y.astype(np.float64, copy=False)
            x = x.astype(np.float64, copy=False)

        if self.grid_mapping == "latitude_longitude":
            # Nodes are defined in latitude_longitude ...
            if not latlon:
                # ... but the points are not.
                raise ValueError(
                    "Must set latlon=True when the node coordinates are "
                    "defined by a latitude_longitude coordinate system"
                )

        elif latlon:
            # Points are defined in latitude_longitude, but the nodes
            # are not => convert the points to the CRS of the nodes.
            y, x = self._convert_from_latlon(y, x)

        return y, x

    def _locate_points(self, y, x, unique, k_stop):
        """Prepare mesh-CRS points, search, and format the result.

        .. versionadded:: NEXTVERSION

        :Parameters:

            y: `numpy.ndarray`
                The 1-d Y coordinates of the points in the mesh
                coordinate system, as returned by `_parse_points`.

            x: `numpy.ndarray`
                The 1-d X coordinates of the points in the mesh
                coordinate system, as returned by `_parse_points`.

            unique: `bool`
                Whether to return cell indices without duplicates,
                without placeholders for points that are out-of-domain
                (i.e that do not lie inside any cell), and sorted into
                ascending order. See `locate` for details.

            k_stop: `int`
                The positive initial number of nearest sub-triangle
                centroids to query, corresponding to *k_initial* in
                `locate`.

        :Returns:

            `numpy.ndarray`
                The cell indices for the discrete axis that contain
                the points. See the *unique* parameter.

        """
        # ------------------------------------------------------------
        # Initialise the output array of indices. It is important that
        # it is initialised everywhere to -self.n_cells - 1 (i.e. a
        # negative value that is not a valid cell index).
        # ------------------------------------------------------------
        n_points = y.size
        fill_value = -self.n_cells - 1
        result = np.full(
            n_points, fill_value, dtype=np.min_scalar_type(fill_value)
        )

        n_triangles = len(self.triangle_nodes)
        if not n_triangles:
            # There are only degenerate cells, so no points can lie in
            # them
            if unique:
                return result[:0]
            return result

        # ------------------------------------------------------------
        # Store the points as N-d coordinates
        # ------------------------------------------------------------
        if self.spherical:
            # Spherical polar point coordinates (possibly rotated):
            # Convert to 3-d N-vectors. Array shape is (n_nodes, 3).
            y = np.radians(y)
            x = np.radians(x)
            cos_y = np.cos(y)
            Q = np.column_stack(
                [
                    cos_y * np.cos(x),
                    cos_y * np.sin(x),
                    np.sin(y),
                ]
            )
            del cos_y
        else:
            # 2-d Cartesian point coordinates. Array shape is
            # (n_nodes, 2).
            Q = np.column_stack([x, y])

        del y, x

        out_of_domain = self._query(Q, result, k_stop)

        size = result.size
        if unique and size:
            # Remove duplicates, sort, and drop all negative
            # placeholders
            dtype = result.dtype
            seen = np.zeros((self.n_cells,), dtype=bool)
            if out_of_domain == "yes" or result.min() < 0:
                # There is at least one out-of-domain point
                seen[result[result >= 0]] = True
            else:
                # There are no out-of-domain points
                seen[result] = True

            del result
            result = np.flatnonzero(seen).astype(dtype, copy=False)

        return result

    def _query(self, Q, result, k_stop):
        """Search triangle centroids, updating cell indices in place.

        For each point, search progressively more distant triangle
        centroids until a containing triangle is found or the search
        is exhausted. A matching triangle's parent cell index is
        written into the corresponding element of *result*.

        .. versionadded:: NEXTVERSION

        :Parameters:

            Q: `numpy.ndarray`
                Point coordinates with shape ``(n_points, 2)`` for a
                Cartesian mesh or ``(n_points, 3)`` for unit-sphere
                N-vectors.

            result: `numpy.ndarray`
                Writable 1-d integer array with one element per point,
                initialized to the out-of-domain placeholder
                ``-self.n_cells - 1``. Matched cell indices are written
                into this array in place.

            k_stop: `int`
                The positive initial number of nearest triangle
                centroids to query. This is increased for points
                that remain unresolved.

        :Returns:

            `str`
                ``"yes"`` if a point was found to be out-of-domain
                because no remaining centroids are within the maximum
                radius, otherwise ``"maybe"``. The latter does not
                guarantee that every point was matched: inspect
                *result* for negative placeholders if necessary.

        """
        n_points = Q.shape[0]
        n_triangles = len(self.triangle_nodes)
        k_start = 0

        # Initialise the list of points that have not been resolved,
        # i.e. those points for which it is not yet known whether or
        # not they lie inside a cell.
        unresolved_points = np.arange(
            n_points, dtype=np.min_scalar_type(n_points - 1)
        )

        # Define the M active points (i.e. the M currently unresolved
        # points) as their index positions in the 'unresolved_points'
        # array.
        #
        # Note: The array gets redefined with progressively smaller
        # values of M as we iterate through the following while-loop.
        active = unresolved_points.copy()

        # Get the theoretical maximum distance that a point can be
        # from a sub-triangle centroid and still be inside the parent
        # cell. I.e. if a point is at least this far away from a
        # sub-triangle centroid, then the point cannot lie in the
        # parent cell.
        max_cell_radius = self.max_cell_radius

        # Are there any out-of-domain points? When set to "maybe" it
        # means we don't know if there are any or not (but we could
        # find out by inspection). Set to "yes" if we ever know for
        # sure that there is at least one (so we don't need to bother
        # finding out by inspection).
        out_of_domain = "maybe"

        while len(unresolved_points) > 0:
            Q_unmatched = Q[unresolved_points]

            # --------------------------------------------------------
            # Query the kd-tree to find:
            #
            # distances: For each point, how far it is from its
            #            nearest triangle centroids[*] (ordered by
            #            proximity to the point). Encodes 'inf' for
            #            distances greater than or equal to the
            #            maximum cell radius.
            #
            # triangle_indices: For each point, the indices of the
            #                   sub-triangles with the nearest
            #                   centroids[*] (ordered by proximity to
            #                   the point). Encodes 'n_triangles' for
            #                   distances greater than or equal to the
            #                   maximum cell radius.
            #
            # [*] This definition of "nearest" excludes even closer
            #     centroids that have already been checked and
            #     discounted in a previous iteration.
            #
            # Note: triangle_indices will contain the value
            #       n_triangles for any sub-triangle whose centroid is
            #       farther than the maximum cell radius away from its
            #       corresponding point.
            #
            # --------------------------------------------------------
            k_stop = min(k_stop, n_triangles)
            distances, triangle_indices = self.kdtree.query(
                Q_unmatched,
                k=range(k_start + 1, k_stop + 1),
                eps=0,
                p=2,
                distance_upper_bound=max_cell_radius,
                workers=-1,
            )

            # Boolean array with shape (M,) indicating which of the
            # initial active points are still unresolved. It starts
            # out with values of all True (i.e. all active points are
            # unresolved), but progressively acquires False elements
            # as we iterate through the following for-loop.
            still_unresolved = np.ones(unresolved_points.size, dtype=bool)

            for j in range(triangle_indices.shape[1]):
                # Get the index of the j-th nearest triangle to each
                # of the M active points. An integer array with shape
                # (M,).
                t_indices = triangle_indices[active, j]

                # Mask of sub-triangles whose centroids are within the
                # maximum cell radius of their corresponding active
                # points. A Boolean array with shape (M,).
                max_cell_radius_mask = t_indices < n_triangles

                # Any point for which the distance to the j-th nearest
                # centroid exceeds the maximum cell radius cannot lie
                # in any remaining sub-triangle => that point can be
                # resolved as being out-of-domain without needing to
                # check any more sub-triangles.
                if not np.all(max_cell_radius_mask):
                    # Update the list of active points that are still
                    # unresolved.
                    out_of_domain = "yes"
                    still_unresolved[active[~max_cell_radius_mask]] = False
                    active = active[max_cell_radius_mask]
                    t_indices = t_indices[max_cell_radius_mask]
                    if not active.size:
                        # All of the active points have been resolved
                        break

                # Point-in-triangle checks for all M active points
                inside = self._points_in_triangles(
                    self.nodes[self.triangle_nodes[t_indices]],
                    Q_unmatched[active],
                    self.atol,
                    True,
                )

                if self.hole_parts and inside.any():
                    parts = self.triangle_parts[t_indices]
                    for part in np.unique(parts[inside]):
                        if part not in self.hole_parts:
                            continue

                        selected = inside & (parts == part)
                        inside[selected] &= ~self._points_in_holes(
                            part, Q_unmatched[active[selected]]
                        )

                if inside.any():
                    # At least one active point was found to be inside
                    # its corresponding sub-triangle.
                    hits = active[inside]
                    # Update the result array,
                    result[unresolved_points[hits]] = self.triangle_parents[
                        t_indices[inside]
                    ]
                    # Update the list of active points that are still
                    # unresolved.
                    still_unresolved[hits] = False
                    active = active[~inside]
                    if not active.size:
                        # All of the active points have been resolved
                        break

            if k_stop >= n_triangles:
                break

            # Remove newly-resolved active points from the full list
            # of unresolved points
            unresolved_points = unresolved_points[still_unresolved]

            # Re-define the M active points (i.e. the currently
            # unresolved points)
            active = np.arange(
                unresolved_points.size, dtype=unresolved_points.dtype
            )

            k_start = k_stop
            k_stop = k_stop + k_stop

        return out_of_domain

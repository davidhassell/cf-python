import numpy as np

from .ugrid_utils import PolygonWindow


def _geometry_locate(
    y, x, f, latlon=True, unique=True, atol=None, return_domain_operator=False
):
    """Locate polygon geometry cells containing points.

    The cells must be defined by a polygon geometry discrete axis that
    has 1-d coordinates. The discrete axis indices of the cell
    containing the points are returned.

    The bounds of the geometry coordinates define the polygon rings.
    Interior rings are associated with the preceding exterior ring of
    the same cell.

    The points are defined either within the domain's
    latitude_longitude coordinate system (*latlon* is True), or else
    within the coordinate system that defines the discrete axis cell
    coordinates (*latlon* is False).

    This is a worker function that is called by `cf.locate`.

    .. versionadded:: NEXTVERSION

    .. seealso:: `cf.locate`

    :Parameters:

        y: array_like or `None`
            The Y coordinates of the points to locate. See `cf.locate`
            for details.

        x: array_like or `None`
            The X coordinates of the points to locate. See `cf.locate`
            for details.

        f: `Field` or `Domain`
            The field or domain containing the polygon geometries. See
            `cf.locate` for details.

        latlon: `bool`, optional
            Whether the points are latitude and longitude
            coordinates. See `cf.locate` for details.

        unique: `bool`, optional
            If True (the default) then return cell indices without
            duplicates, without placeholders for points that are
            out-of-domain (i.e that do not lie inside any cell), and
            sorted into ascending order.  If False then an index is
            returned for every point, including placeholders for
            out-of-domain points.

            The out-of-domain placeholder is ``-N-1``, where ``N`` is
            the size of the discrete axis, which is always a non-valid
            index.

            For a point on a shared cell boundary, only the first
            matching cell found in the nearest-sub-triangle-centroid
            search is returned; all matches are not returned.

        atol: `float`, optional
            The absolute tolerance, expressed as a distance, used for
            geometric tests during cell decomposition and point
            location: The tolerance expands each sub-triangle edge by
            *atol* in the perpendicular direction for point-in-cell
            tests. Three consecutive cell vertices are considered to
            be collinear if the third lies within a distance of *atol*
            of the line through the first two. The distance is in the
            units of the node coordinates for a planar coordinate
            system, or in radians (i.e. on the unit sphere) for a
            spherical one. The boundary of a hole, and points within
            *atol* of that boundary, are included in the surrounding
            cell. The default value is set by the `cf.atol`
            function. Note that all internal floating-point
            calculations are carried out at 64-bit precision.

        return_domain_operator: `bool`, optional
            If True, return a callable operator for locating points in
            the UGRID domain defined by *f*, instead of locating
            points immediately. Reusing an operator can improve
            performance by avoiding repeating domain setup. See the
            `help` on the returned operator callable for details. The
            operator is a function that takes the same *y*, *x*,
            *latlon*, and *unique* arguments as this function, and
            also the extra *k_initial* configuration parameter. The
            *y*, *x*, and *unique* arguments to `_geometry_locate` are
            ignored (and so *y* and *x* may be `None`).

    :Returns:

        `numpy.ndarray` or callable
            The cell indices for the discrete axis that contain the
            points. See the *unique* parameter.

            If *f* is `None` then a function is returned that
            calculates cell indices for a given field or domain.

            If *return_domain_operator* is True then a function is
            returned that, for the field or domain defined by *f*,
            calculates cell indices for the given (Y, X) locations.

    """
    coordinates = {
        key: aux
        for key, aux in f.auxiliary_coordinates(
            filter_by_naxes=(1,), todict=True
        ).items()
        if aux.get_geometry(False) == "polygon"
    }
    y_coords = [(key, c) for key, c in coordinates.items() if c.Y]
    x_coords = [(key, c) for key, c in coordinates.items() if c.X]
    if len(y_coords) != 1 or len(x_coords) != 1:
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cells don't have unique X and Y coordinates"
        )

    key_y, coord_y = y_coords[0]
    key_x, coord_x = x_coords[0]
    if f.get_data_axes(key_y) != f.get_data_axes(key_x):
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coordinates have different axes"
        )

    bounds_y = coord_y.get_bounds(None)
    bounds_x = coord_x.get_bounds(None)
    if bounds_y is None or bounds_x is None:
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coordinates must have bounds"
        )

    y_array = np.ma.asarray(bounds_y.array)
    x_array = np.ma.asarray(bounds_x.array)
    if y_array.ndim == 2:
        y_array = y_array[:, None, :]

    if x_array.ndim == 2:
        x_array = x_array[:, None, :]

    if y_array.ndim != 3 or y_array.shape != x_array.shape:
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coorindate bounds have "
            f"incompatible shapes: {y_array.shape} != {x_array.shape}"
        )

    mask = np.ma.getmaskarray(y_array)
    if not np.array_equal(mask, np.ma.getmaskarray(x_array)):
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coordinate bounds have different "
            "masks"
        )

    # n_cells        = number of cells (i.e. size of discrete axis)
    # max_n_parts    = maximum number of polygon parts per cell
    # max_n_vertices = maximum number of vertices  per polygon part
    n_cells, max_n_parts, max_n_vertices = y_array.shape
    if coord_y.shape != (n_cells,) or coord_x.shape != (n_cells,):
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coordinate bounds shape do not "
            "match the coordinate axis"
        )

    ring_y = coord_y.get_interior_ring(None)
    ring_x = coord_x.get_interior_ring(None)
    if (ring_y is None) != (ring_x is None):
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X and Y coordinate interior ring metadata "
            "differ"
        )

    if ring_y is None:
        rings = np.ma.zeros((n_cells, max_n_parts), dtype=bool)
    else:
        rings = np.ma.asarray(ring_y.array)
        other = np.ma.asarray(ring_x.array)
        if (
            rings.shape != (n_cells, max_n_parts)
            or not np.ma.allequal(rings, other)
            or not np.array_equal(
                np.ma.getmaskarray(rings), np.ma.getmaskarray(other)
            )
        ):
            raise ValueError(
                f"Can't find cell locations for {f!r}: "
                "Polygon geometry cell X and Y coordinate interior ring "
                "metadata differ"
            )

    valid_parts = (~mask).any(axis=-1)
    if np.any(np.ma.getmaskarray(rings) & valid_parts):
        raise ValueError(
            f"Can't find cell locations for {f!r}: "
            "Polygon geometry cell X or Y coordinate part has no interior "
            "ring flag"
        )

    cell_indices = np.broadcast_to(
        np.arange(n_cells)[:, None], (n_cells, max_n_parts)
    )[valid_parts]
    flags = np.asarray(rings[valid_parts])
    n_slots = n_cells * max_n_parts * max_n_vertices
    polygon_nodes = np.ma.array(
        np.arange(n_slots).reshape(n_cells, max_n_parts, max_n_vertices),
        mask=mask,
    )[valid_parts]

    # Keep cells with no usable parts in the index sequence as degenerate
    # masked rings, so their cell indices are not lost.
    missing_cells = np.flatnonzero(~valid_parts.any(axis=1))
    if missing_cells.size:
        cell_indices = np.concatenate((cell_indices, missing_cells))
        flags = np.concatenate(
            (flags, np.zeros(missing_cells.size, dtype=bool))
        )
        empty_parts = np.ma.masked_all(
            (missing_cells.size, max_n_vertices), dtype=polygon_nodes.dtype
        )
        polygon_nodes = np.ma.concatenate((polygon_nodes, empty_parts), axis=0)

        order = np.argsort(cell_indices, kind="stable")
        cell_indices = cell_indices[order]
        flags = flags[order]
        polygon_nodes = polygon_nodes[order]

    cr = None
    cr_latlon = None
    for c in f.coordinate_references(todict=True).values():
        if c.coordinates().issuperset((key_y, key_x)):
            if cr is None:
                cr = c
            else:
                raise ValueError(
                    f"Can't find cell locations for {f!r}: "
                    "Polygon geometry cells have two coordinate reference "
                    "constructs for the X and Y coordinates"
                )
        elif c.identity("") == "grid_mapping_name:latitude_longitude":
            cr_latlon = c

    # Initialise a polygon locator instance
    locator = PolygonWindow(
        y_array.filled(0).reshape(-1),
        x_array.filled(0).reshape(-1),
        polygon_nodes,
        cr=cr,
        cr_latlon=cr_latlon,
        atol=atol,
        units_y=coord_y.Units,
        units_x=coord_x.Units,
        cell_indices=cell_indices,
        interior_ring=flags,
    )
    if return_domain_operator:
        return locator.locate

    # Still here? The find the indices for the points
    return locator.locate(y, x, latlon=latlon, unique=unique)

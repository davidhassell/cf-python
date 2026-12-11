"""Location of points in polygon geometry cells."""

import numpy as np

from .ugrid_utils import PolygonWindow


def _geometry_locate(
    y, x, f, latlon=True, unique=True, atol=None, return_domain_operator=False
):
    """Locate points in the polygon geometries of a field or domain.

    The bounds of the geometry coordinates define the polygon rings.
    Interior rings are associated with the preceding exterior ring of
    the same cell.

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
            The field or domain containing the polygon geometries.

        latlon: `bool`, optional
            Whether the points are latitude and longitude coordinates.

        unique: `bool`, optional
            Whether to return sorted unique cell indices without
            out-of-domain placeholders.

        atol: `float`, optional
            The absolute distance tolerance. See `cf.locate`.

        return_domain_operator: `bool`, optional
            If True, return a reusable locating operator instead of
            locating the supplied points.

    :Returns:

        `numpy.ndarray` or callable
            Cell indices, or a reusable domain operator.

    """
    coordinates = f.auxiliary_coordinates(filter_by_naxes=(1,), todict=True)
    geometry = {
        key: coord
        for key, coord in coordinates.items()
        if coord.get_geometry(None) == "polygon" and (coord.X or coord.Y)
    }
    y_coords = [(key, c) for key, c in geometry.items() if c.Y]
    x_coords = [(key, c) for key, c in geometry.items() if c.X]
    if len(y_coords) != 1 or len(x_coords) != 1:
        raise ValueError(
            "Can't locate polygon geometries without unique X and Y "
            "geometry coordinates"
        )

    key_y, coord_y = y_coords[0]
    key_x, coord_x = x_coords[0]
    if f.get_data_axes(key_y) != f.get_data_axes(key_x):
        raise ValueError("Geometry X and Y coordinates have different axes")

    bounds_y = coord_y.get_bounds(None)
    bounds_x = coord_x.get_bounds(None)
    if bounds_y is None or bounds_x is None:
        raise ValueError("Geometry X and Y coordinates must have bounds")

    y_array = np.ma.asarray(bounds_y.array)
    x_array = np.ma.asarray(bounds_x.array)
    if y_array.ndim == 2:
        y_array = y_array[:, None, :]

    if x_array.ndim == 2:
        x_array = x_array[:, None, :]

    if y_array.ndim != 3 or y_array.shape != x_array.shape:
        raise ValueError("Geometry X and Y bounds have incompatible shapes")

    mask = np.ma.getmaskarray(y_array)
    if not np.array_equal(mask, np.ma.getmaskarray(x_array)):
        raise ValueError("Geometry X and Y bounds have different masks")

    n_cells, n_parts, n_vertices = y_array.shape
    if coord_y.shape != (n_cells,) or coord_x.shape != (n_cells,):
        raise ValueError("Geometry bounds do not match the coordinate axis")

    ring_y = coord_y.get_interior_ring(None)
    ring_x = coord_x.get_interior_ring(None)
    if (ring_y is None) != (ring_x is None):
        raise ValueError("Geometry X and Y interior ring metadata differ")

    if ring_y is None:
        rings = np.ma.zeros((n_cells, n_parts), dtype=bool)
    else:
        rings = np.ma.asarray(ring_y.array)
        other = np.ma.asarray(ring_x.array)
        if (
            rings.shape != (n_cells, n_parts)
            or not np.ma.allequal(rings, other)
            or not np.array_equal(
                np.ma.getmaskarray(rings), np.ma.getmaskarray(other)
            )
        ):
            raise ValueError("Geometry X and Y interior ring metadata differ")

    valid_parts = (~mask).any(axis=-1)
    if np.any(np.ma.getmaskarray(rings) & valid_parts):
        raise ValueError("A geometry part has no interior ring flag")

    cell_indices = np.broadcast_to(
        np.arange(n_cells)[:, None], (n_cells, n_parts)
    )[valid_parts]
    flags = np.asarray(rings[valid_parts])
    n_slots = n_cells * n_parts * n_vertices
    face_nodes = np.ma.array(
        np.arange(n_slots).reshape(n_cells, n_parts, n_vertices),
        mask=mask,
    )[valid_parts]
    if not face_nodes.shape[0] and n_vertices < 3:
        face_nodes = np.ma.masked_all((0, 3), dtype=int)

    cr = None
    cr_latlon = None
    for reference in f.coordinate_references(todict=True).values():
        if reference.coordinates().issuperset((key_y, key_x)):
            if cr is not None:
                raise ValueError("Multiple geometry coordinate references")

            cr = reference
        elif reference.identity("") == "grid_mapping_name:latitude_longitude":
            cr_latlon = reference

    locator = PolygonWindow(
        y_array.filled(0).reshape(-1),
        x_array.filled(0).reshape(-1),
        face_nodes,
        cr=cr,
        cr_latlon=cr_latlon,
        atol=atol,
        units_y=coord_y.Units,
        units_x=coord_x.Units,
        cell_indices=cell_indices,
        interior_ring=flags,
        n_cells=n_cells,
    )
    if return_domain_operator:
        return locator.locate

    return locator.locate(y, x, latlon=latlon, unique=unique)

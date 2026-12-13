import atexit
import datetime
import faulthandler
import itertools
import os
import tempfile
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

faulthandler.enable()  # to debug seg faults and timeouts

import cf

warnings = False

# Set up temporary files
n_tmpfiles = 2
tmpfiles = [
    tempfile.mkstemp("_test_ugrid.nc", dir=os.getcwd())[1]
    for i in range(n_tmpfiles)
]
[tmpfile, tmpfile1] = tmpfiles


def _remove_tmpfiles():
    """Remove temporary files created during tests."""
    for f in tmpfiles:
        try:
            os.remove(f)
        except OSError:
            pass


atexit.register(_remove_tmpfiles)


def n_mesh_variables(filename):
    """Return the number of mesh variables in the file."""
    nc = netCDF4.Dataset(filename, "r")
    n = 0
    for v in nc.variables.values():
        try:
            v.getncattr("topology_dimension")
        except AttributeError:
            pass
        else:
            n += 1

    nc.close()
    return n


def combinations(face, edge, point):
    """Return combinations for field/domain indexing."""
    return [
        i
        for n in range(1, 4)
        for i in itertools.permutations([face, edge, point], n)
    ]


class UGRIDTest(unittest.TestCase):
    """Test UGRID field constructs."""

    filename1 = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ugrid_1.nc"
    )

    filename2 = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ugrid_2.nc"
    )

    filename3 = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ugrid_3.nc"
    )

    global_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ugrid_global_1.nc"
    )

    def setUp(self):
        """Preparations called immediately before each test method."""
        # Disable log messages to silence expected warnings
        cf.LOG_LEVEL("DISABLE")
        # Note: to enable all messages for given methods, lines or
        # calls (those without a 'verbose' option to do the same)
        # e.g. to debug them, wrap them (for methods, start-to-end
        # internally) as follows: cf.LOG_LEVEL('DEBUG')
        #
        # < ... test code ... >
        # cf.log_level('DISABLE')

    def test_PolygonWindow_geometry_rings(self):
        """Test holes, multipart cells, islands and hole boundaries."""
        from cf.ugrid_utils import PolygonWindow

        rings = [
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],
            [(3, 3), (3, 8), (8, 8), (8, 3), (3, 3)],
            [(1, 1), (1, 2), (2, 2), (2, 1), (1, 1)],
            [(4, 3.1), (7, 3.1), (7, 7), (4, 7), (4, 3.1)],
            [(20, 20)] * 5,
            [(30, 30)] * 5,
        ]
        points = np.array(rings, dtype=float).reshape(-1, 2)
        faces = np.arange(points.shape[0]).reshape(6, 5)
        for cr in ("Cartesian", None):
            for island_cell in (0, 1):
                with self.subTest(cr=cr, island_cell=island_cell):
                    if cr == "Cartesian":
                        atol = 0.1
                        near = 0.05
                        far = 0.2
                    else:
                        atol = 1e-4
                        near = 0.001
                        far = 0.02

                    locator = PolygonWindow(
                        nodes_y=points[:, 1],
                        nodes_x=points[:, 0],
                        polygon_nodes=faces,
                        cr=cr,
                        atol=atol,
                        cell_indices=[0, 0, 0, island_cell, 1, 2],
                        interior_ring=[0, 1, 1, 0, 0, 0],
                    )
                    with patch.object(
                        locator,
                        "_points_in_holes",
                        wraps=locator._points_in_holes,
                    ) as hole_test:
                        result = locator.locate(
                            [0.5, 5, 5, 5, 1.5, 3.34, 20],
                            [0.5, 3, 3 + near, 3 + far, 1.5, 6.65, 20],
                            latlon=cr is None,
                            unique=False,
                            k_initial=1,
                        )

                    self.assertTrue(hole_test.called)
                    self.assertEqual(
                        result.tolist(), [0, 0, 0, -4, -4, island_cell, -4]
                    )
                    with patch.object(
                        locator,
                        "_points_in_holes",
                        wraps=locator._points_in_holes,
                    ) as hole_test:
                        self.assertEqual(
                            locator.locate(
                                [3.34],
                                [6.65],
                                latlon=cr is None,
                                unique=False,
                                k_initial=1,
                            ).tolist(),
                            [island_cell],
                        )

                    self.assertTrue(hole_test.called)
                    self.assertEqual(
                        locator.locate(
                            [3.34, 20],
                            [6.65, 20],
                            latlon=cr is None,
                            unique=True,
                            k_initial=1,
                        ).tolist(),
                        [island_cell],
                    )

    def test_PolygonWindow_invalid_ring_metadata(self):
        """Reject an interior ring without a preceding exterior."""
        from cf.ugrid_utils import PolygonWindow

        with self.assertRaisesRegex(ValueError, "must follow its exterior"):
            PolygonWindow(
                nodes_y=[0, 0, 1],
                nodes_x=[0, 1, 0],
                polygon_nodes=[[0, 1, 2]],
                cr="Cartesian",
                cell_indices=[0],
                interior_ring=[1],
            )

        with self.assertRaisesRegex(ValueError, "every cell index"):
            PolygonWindow(
                nodes_y=[0, 0, 1],
                nodes_x=[0, 1, 0],
                polygon_nodes=[[0, 1, 2], [0, 1, 2]],
                cr="Cartesian",
                cell_indices=[0, 2],
                interior_ring=[0, 0],
            )

    def test_PolygonWindow_concave_hole(self):
        """Triangulate a concave hole without excluding its notch."""
        from cf.ugrid_utils import PolygonWindow

        points = np.array(
            [
                (0, 0),
                (10, 0),
                (10, 10),
                (0, 10),
                (2, 2),
                (2, 8),
                (4, 8),
                (4, 4),
                (8, 4),
                (8, 2),
            ]
        )
        faces = np.ma.array(
            [[0, 1, 2, 3, 0, 0], [4, 5, 6, 7, 8, 9]],
            mask=[[0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0]],
        )
        for cr in ("Cartesian", None):
            with self.subTest(cr=cr):
                locator = PolygonWindow(
                    points[:, 1],
                    points[:, 0],
                    faces,
                    cr=cr,
                    cell_indices=[0, 0],
                    interior_ring=[0, 1],
                )
                self.assertEqual(
                    locator.locate(
                        [7, 3, 5],
                        [3, 7, 5],
                        latlon=cr is None,
                        unique=False,
                    ).tolist(),
                    [-2, -2, 0],
                )

    def test_UGRID_read(self):
        """Test reading of UGRID files."""
        f1 = cf.read(self.filename1)

        self.assertEqual(len(f1), 3)
        for g in f1:
            self.assertEqual(len(g.domain_topologies()), 1)
            self.assertEqual(len(g.auxiliary_coordinates()), 2)
            self.assertEqual(len(g.dimension_coordinates()), 1)

            for aux in g.auxiliary_coordinates().values():
                self.assertTrue(aux.has_data())

            if g.domain_topology().get_cell() == "face":
                self.assertEqual(len(g.cell_connectivities()), 1)
                self.assertEqual(
                    g.cell_connectivity().get_connectivity(), "edge"
                )

        f2 = cf.read(self.filename2)
        self.assertEqual(len(f2), 3)
        for g in f2:
            self.assertEqual(len(g.domain_topologies()), 1)
            self.assertEqual(len(g.auxiliary_coordinates()), 2)
            self.assertEqual(len(g.dimension_coordinates()), 1)

            cell = g.domain_topology().get_cell()
            if cell in ("edge", "face"):
                for aux in g.auxiliary_coordinates().values():
                    self.assertFalse(aux.has_data())

            if cell == "face":
                self.assertEqual(len(g.cell_connectivities()), 1)
                self.assertEqual(
                    g.cell_connectivity().get_connectivity(), "edge"
                )

    def test_UGRID_data(self):
        """Test reading of UGRID data."""
        node1, face1, edge1 = cf.read(self.filename1)
        node2, face2, edge2 = cf.read(self.filename2)

        # Domain topology arrays
        domain_topology1 = face1.domain_topology()
        self.assertTrue(
            (
                domain_topology1.array
                == np.array([[2, 3, 1, 0], [4, 5, 3, 2], [1, 3, 6, -99]])
            ).all()
        )
        self.assertTrue(domain_topology1.equals(face2.domain_topology()))

        domain_topology1 = edge1.domain_topology()
        self.assertTrue(
            (
                domain_topology1.array
                == np.array(
                    [
                        [1, 6],
                        [3, 6],
                        [3, 1],
                        [0, 1],
                        [2, 0],
                        [2, 3],
                        [2, 4],
                        [5, 4],
                        [3, 5],
                    ]
                )
            ).all()
        )
        self.assertTrue(domain_topology1.equals(edge2.domain_topology()))

        # Cell connectivity arrays
        cell_connectivity1 = face1.cell_connectivity()
        self.assertTrue(
            (
                cell_connectivity1.array
                == np.array(
                    [
                        [0, 1, 2, -99, -99],
                        [1, 0, -99, -99, -99],
                        [2, 0, -99, -99, -99],
                    ]
                )
            ).all()
        )
        self.assertTrue(cell_connectivity1.equals(face2.cell_connectivity()))

    def test_read_UGRID_domain(self):
        """Test reading of UGRID files into domains."""
        d1 = cf.read(self.filename1, domain=True)

        self.assertEqual(len(d1), 3)
        for g in d1:
            self.assertIsInstance(g, cf.Domain)
            self.assertEqual(len(g.domain_topologies()), 1)
            self.assertEqual(len(g.auxiliary_coordinates()), 2)
            self.assertEqual(len(g.dimension_coordinates()), 0)

            for aux in g.auxiliary_coordinates().values():
                self.assertTrue(aux.has_data())

            if g.domain_topology().get_cell() == "face":
                self.assertEqual(len(g.cell_connectivities()), 1)
                self.assertEqual(
                    g.cell_connectivity().get_connectivity(), "edge"
                )

    def test_read_write_UGRID_field(self):
        """Test the cf.read and cf.write with UGRID fields."""
        # Face, edge, and point fields that are all part of the same
        # UGRID mesh
        ugrid = cf.example_fields(8, 9, 10)
        face, edge, point = (0, 1, 2)

        # Test for equality with the fields defined in memory. Only
        # works for face and edge fields.
        for cell in (face, edge):
            f = ugrid[cell]
            cf.write(f, tmpfile)
            g = cf.read(tmpfile)
            self.assertEqual(len(g), 1)
            self.assertTrue(g[0].equals(f))

        # Test round-tripping of field combinations
        for cells in combinations(face, edge, point):
            f = []
            for cell in cells:
                f.append(ugrid[cell])

            cf.write(f, tmpfile)

            # Check that there's only one mesh variable in the file
            self.assertEqual(n_mesh_variables(tmpfile), 1)

            g = cf.read(tmpfile)
            self.assertEqual(len(g), len(f))

            cf.write(g, tmpfile1)

            # Check that there's only one mesh variable in the file
            self.assertEqual(n_mesh_variables(tmpfile1), 1)

            h = cf.read(tmpfile1)
            self.assertEqual(len(h), len(g))
            self.assertTrue(h[0].equals(g[0]))

    def test_read_write_UGRID_domain(self):
        """Test the cf.read and cf.write with UGRID domains."""
        # Face, edge, and point fields/domains that are all part of
        # the same UGRID mesh
        ugrid = [f.domain for f in cf.example_fields(8, 9, 10)]
        face, edge, point = (0, 1, 2)

        # Test for equality with the fields defined in memory. Only
        # works for face and edge domains.
        for cell in (face, edge):
            d = ugrid[cell]
            cf.write(d, tmpfile)
            e = cf.read(tmpfile, domain=True)
            self.assertEqual(len(e), 2)
            self.assertTrue(e[0].equals(d))
            self.assertEqual(e[1].domain_topology().get_cell(), "point")

        # Test round-tripping of domain combinations for the
        # example_field domains, and also the domain read from
        # 'ugrid_3.nc'.
        for iteration in ("memory", "file"):
            for cells in combinations(face, edge, point):
                d = []
                for cell in cells:
                    d.append(ugrid[cell])

                if point not in cells:
                    # When we write a non-point domains, we also get
                    # the point locations.
                    d.append(ugrid[point])
                elif cells == (point,):
                    # When we write a point domain on its own, we also
                    # get the edge location.
                    d.append(ugrid[edge])

                cf.write(d, tmpfile)

                # Check that there's only one mesh variable in the file
                self.assertEqual(n_mesh_variables(tmpfile), 1)

                e = cf.read(tmpfile, domain=True)

                self.assertEqual(len(e), len(d))

                cf.write(e, tmpfile1)

                # Check that there's only one mesh variable in the file
                self.assertEqual(n_mesh_variables(tmpfile1), 1)

                f = cf.read(tmpfile1, domain=True)
                self.assertEqual(len(f), len(e))
                for i, j in zip(f, e):
                    self.assertTrue(i.equals(j))

            # Set up for the 'file' iteration
            ugrid = cf.read(self.filename3, domain=True)
            face, edge, point = (2, 1, 0)

            # Get the new face, edge, point order indices for the
            # domains read from disk (don't hard-wire these, as
            # implementation choices in netcdfread.py might change the
            # order :))
            for i, u in enumerate(ugrid):
                if u.domain_topology().get_cell() == "point":
                    point = i
                elif u.domain_topology().get_cell() == "edge":
                    edge = i
                elif u.domain_topology().get_cell() == "face":
                    face = i

    def test_UGRID_locate_1(self):
        """Test cf.locate with a limited area mesh."""
        f = cf.example_field(8)

        # Get the location for every point in the mesh
        node_lat = f.construct("latitude").array[::-1]
        node_lon = f.construct("longitude").array[::-1]
        self.assertEqual(cf.locate(node_lat, node_lon, f).tolist(), [0, 1, 2])
        self.assertEqual(
            cf.locate(node_lat, node_lon, f, unique=False).tolist(), [2, 1, 0]
        )

        # Get the indices for a subset of points in the mesh
        lat = [34, 32]
        lon = [-44, -44]
        self.assertEqual(cf.locate(lat, lon, f).tolist(), [0, 1])

        # Get the index for a point outside of the mesh
        lat = -89
        lon = 180
        self.assertEqual(cf.locate(lat, lon, f).tolist(), [])
        self.assertEqual(cf.locate(lat, lon, f, unique=False).tolist(), [-4])

        # Get the indices for a subset of points in the mesh and a
        # point outside of the mesh, including duplicates
        lat = [34, 32, -89, 34.1]
        lon = [-44, -44, 180, -44.1]
        self.assertEqual(cf.locate(lat, lon, f).tolist(), [0, 1])
        self.assertEqual(
            cf.locate(lat, lon, f, unique=False).tolist(),
            [0, 1, -4, 0],
        )
        self.assertEqual(
            cf.locate(34, -45.00000001, f, unique=False).tolist(), [-4]
        )
        self.assertEqual(
            cf.locate(34, -45.00000001, f, unique=False, atol=1e-8).tolist(),
            [0],
        )

    def test_UGRID_locate_2(self):
        """Test cf.locate with a real C12 mesh."""
        # Locate global file path within cf-python test directory
        f = cf.read(self.global_file)[0]

        # Get the location for every point in the mesh
        node_lat = f.construct("latitude").array[::-1]
        node_lon = f.construct("longitude").array[::-1]

        self.assertEqual(
            cf.locate(node_lat, node_lon, f).tolist(),
            list(range(node_lat.size)),
        )
        self.assertEqual(
            cf.locate(node_lat, node_lon, f, unique=False).tolist(),
            list(range(node_lat.size - 1, -1, -1)),
        )

        # Now subspace the mesh
        N = 100
        index = slice(0, N)
        g = f.subspace(X=index)
        self.assertEqual(
            cf.locate(node_lat, node_lon, g).tolist(),
            cf.locate(node_lat, node_lon, f).tolist()[index],
        )

        result = cf.locate(node_lat, node_lon, g, unique=False).tolist()
        self.assertEqual(
            result[: node_lat.size - N], [-N - 1] * (node_lat.size - N)
        )
        self.assertEqual(
            result[node_lat.size - N :], list(range(N - 1, -1, -1))
        )

    def test_UGRID_locate_3(self):
        """Test cf.locate with a concave cells."""
        f = cf.example_field(8)

        xbounds = f.coordinate("X").bounds
        xbounds[0, 1] = -44.5
        xbounds[1, 2] = -44.5
        xbounds[2, 2] = -44.5

        ybounds = f.coordinate("Y").bounds
        ybounds[0, 1] = 34.5
        ybounds[1, 2] = 34.5
        ybounds[2, 2] = 34.5

        x = f.coordinate("X")
        x[...] = [-44.9, -44, -43]

        y = f.coordinate("Y")
        y[...] = [34.9, 31.1, 34.5]

        # Get the location for every point in the mesh
        node_lat = f.construct("latitude").array[::-1]
        node_lon = f.construct("longitude").array[::-1]
        self.assertEqual(cf.locate(node_lat, node_lon, f).tolist(), [0, 1, 2])

        # Get the indices for a subset of points in the mesh and a
        # point outside of the mesh, including duplicates
        lat = [34.9, 34.4]
        lon = [-44.9, -44.4]
        self.assertEqual(
            cf.locate(lat, lon, f, unique=False).tolist(), [0, -4]
        )

        from cf.ugrid_utils import PolygonWindow

        # ------------------------------------------------------------
        #
        # An upside down "U" shaped cell interlocking with a "W" a
        # shaped cell. The numbers in bracket at the vertices are the
        # node indices.
        #
        #
        # Y=400           (12)----------------------(13)
        #                  |                          |
        #                  |       Face 1 ("U")       |
        #                  |                          |
        # Y=300  (0)------(11)     (8)------(7)      (4)------(3)
        #         |        |        |        |        |        |
        #         |        |        |        |        |        |
        #         |        |        |        |        |        |
        # Y=200   |       (10)-----(9)      (6)------(5)       |
        #         |                                            |
        #         |                Face 0 ("W")                |
        #         |                                            |
        # Y=100  (1)------------------------------------------(2)
        #
        #      X=100    X=200    X=300    X=400    X=500    X=600
        #
        # Test some left-to-right rows of points that cut through the
        # mesh at various Y values.
        #
        # ------------------------------------------------------------
        locator = PolygonWindow(
            nodes_y=[
                300,
                100,
                100,
                300,
                300,
                200,
                200,
                300,
                300,
                200,
                200,
                300,
                400,
                400,
            ],
            nodes_x=[
                100,
                100,
                600,
                600,
                500,
                500,
                400,
                400,
                300,
                300,
                200,
                200,
                200,
                500,
            ],
            polygon_nodes=np.ma.masked_equal(
                [
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # W
                    [12, 10, 9, 8, 7, 6, 5, 13, -1, -1, -1, -1],  # U
                ],
                -1,
            ),
            cr="Cartesian",  # Dummy, non-latitude_longitude CRS
            atol=cf.atol(),
        )

        x = [99, 101, 199, 201, 299, 301, 399, 401, 499, 501, 599, 601]

        # Points through the W body
        index = locator.locate(y=150, x=x, latlon=False, unique=False)
        self.assertEqual(
            index.tolist(), [-3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3]
        )

        # Points through the U and W arms (a)
        index = locator.locate(y=201, x=x, latlon=False, unique=False)
        self.assertEqual(
            index.tolist(), [-3, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, -3]
        )

        # Points through the U and W arms (b)
        index = locator.locate(y=299, x=x, latlon=False, unique=False)
        self.assertEqual(
            index.tolist(), [-3, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, -3]
        )

        # Points through the U body
        index = locator.locate(y=350, x=x, latlon=False, unique=False)
        self.assertEqual(
            index.tolist(), [-3, -3, -3, 1, 1, 1, 1, 1, 1, -3, -3, -3]
        )

        # Points through neither U nor W (a)
        index = locator.locate(y=99, x=x, latlon=False, unique=False)
        self.assertEqual(index.tolist(), [-3] * len(x))

        # Points through neither U nor W (b)
        index = locator.locate(y=401, x=x, latlon=False, unique=False)
        self.assertEqual(index.tolist(), [-3] * len(x))

        # Points through neither U nor W (c)
        index = locator.locate(y=401, x=x, latlon=False)
        self.assertEqual(index.tolist(), [])

    def test_UGRID_locate_poles(self):
        """Locate points in cells surrounding or touching either pole."""
        for pole in (1, -1):
            for pole_is_vertex in (False, True):
                with self.subTest(pole=pole, pole_is_vertex=pole_is_vertex):
                    f = cf.example_field(8)
                    topology = f.domain_topology(
                        filter_by_cell=("face",)
                    ).array
                    node_ids = topology.filled(0)
                    mask = np.ma.getmaskarray(topology)

                    node_latitudes = pole * np.array(
                        [80, 80, 80, 80, 60, 60, 60]
                    )
                    node_longitudes = pole * np.array(
                        [-90, -180, 0, 90, 0, 90, 135]
                    )
                    if pole_is_vertex:
                        node_latitudes[1] = pole * 90

                    y = f.coordinate("Y")
                    x = f.coordinate("X")
                    y.bounds[...] = np.ma.array(
                        node_latitudes[node_ids], mask=mask
                    )
                    x.bounds[...] = np.ma.array(
                        node_longitudes[node_ids], mask=mask
                    )
                    y[...] = pole * np.array([89, 70, 75])
                    x[...] = pole * np.array([0, 45, 135])

                    self.assertEqual(
                        cf.locate(
                            pole * np.array([89, 70, 75, 0]),
                            pole * np.array([0, 45, 135, 0]),
                            f,
                            unique=False,
                        ).tolist(),
                        [0, 1, 2, -4],
                    )

                    longitudes = [-180, -90, 0, 45, 90, 180]
                    result = cf.locate(pole * 90, longitudes, f, unique=False)
                    if pole_is_vertex:
                        self.assertTrue(np.isin(result, [0, 2]).all())
                    else:
                        self.assertEqual(
                            result.tolist(), [0] * len(longitudes)
                        )
                        self.assertEqual(
                            cf.locate(
                                pole * 89.99, longitudes, f, unique=False
                            ).tolist(),
                            [0] * len(longitudes),
                        )

    def test_UGRID_locate_4(self):
        """Test cf.locate with a non-latitude_longitude mesh."""
        import pyproj

        from cf.mixin.utils.grid_mapping import create_projection_CRS

        f = cf.read("ugrid_global_1.nc")[0]

        # f0: latitude_longitude mesh
        f0 = f.copy()

        # Modify f to have a rotated_latitude_longitude mesh that is
        # geographically identical to f's latitude_longitude mesh.
        cr = cf.CoordinateReference()
        cr.set_coordinates({"auxiliarycoordinate1", "auxiliarycoordinate0"})
        cc = cr.coordinate_conversion
        cc.set_parameters(
            {
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 38.0,
                "grid_north_pole_longitude": 190.0,
            }
        )

        proj_latlon = create_projection_CRS(cr, "latitude_longitude")
        proj_dst = create_projection_CRS(cr, "rotated_latitude_longitude")
        transformer = pyproj.Transformer.from_crs(
            proj_latlon, proj_dst, always_xy=True
        )

        lat = f.coord("Y").array
        lon = f.coord("X").array
        x, y = transformer.transform(lon, lat, errcheck=True, radians=False)
        f.coord("Y")[...] = y
        f.coord("X")[...] = x

        shape = f.coord("Y").bounds.shape
        lat = f.coord("Y").bounds.array.reshape(-1)
        lon = f.coord("X").bounds.array.reshape(-1)
        x, y = transformer.transform(lon, lat, errcheck=True, radians=False)
        f.coord("Y").bounds[...] = y.reshape(shape)
        f.coord("X").bounds[...] = x.reshape(shape)

        cr.clear_coordinates()
        cr.set_coordinates(["auxiliarycoordinate0", "auxiliarycoordinate1"])
        f.set_construct(cr)

        # Test that latlon=True locations give identical results for
        # both fields (latiude_longitude and
        # rotated_latitude_longitude)
        lat = f0.coord("Y").array
        lon = f0.coord("X").array

        i0 = cf.locate(lat, lon, f0)
        i = cf.locate(lat, lon, f)

        self.assertTrue((i0 == i).all())

        # Test that latlon=False locations for the
        # rotated_latitude_longitude gives identical results
        rlat = f.coord("Y").array
        rlon = f.coord("X").array

        j = cf.locate(rlat, rlon, f, latlon=False)

        self.assertTrue((i0 == j).all())

        # Now subspace the mesh
        N = 100
        index = slice(0, N)
        g = f.subspace(X=index)
        self.assertEqual(
            cf.locate(lat, lon, g).tolist(),
            cf.locate(lat, lon, f).tolist()[index],
        )

        result = cf.locate(lat, lon, g, unique=False).tolist()
        self.assertEqual(result.count(-g.size - 1), f.size - N)

        result = cf.locate(rlat, rlon, g, latlon=False, unique=False).tolist()
        self.assertEqual(result.count(-g.size - 1), f.size - N)

        # A non-face latitude_longitude reference may precede the face
        # coordinate reference in construct order.
        f_bug = f.copy()
        cr_key, cr_projected = next(
            iter(f_bug.coordinate_references(todict=True).items())
        )
        f_bug.del_construct(cr_key)

        cr_latlon = cf.CoordinateReference()
        cr_latlon.set_coordinates(["latitude", "longitude"])
        cr_latlon.coordinate_conversion.set_parameters(
            {"grid_mapping_name": "latitude_longitude"}
        )
        f_bug.set_construct(cr_latlon)
        f_bug.set_construct(cr_projected)

        self.assertTrue((cf.locate(lat, lon, f_bug) == i0).all())

    def test_UGRID_locate_5(self):
        """Test cf.locate with a triangles-only mesh."""
        from cf.ugrid_utils import PolygonWindow

        # ------------------------------------------------------------
        #
        # y=300              2-------------------3
        #                   / \                 / \
        #                  /   \               /   \
        #                 /     \     [3]     /     \
        #                /       \           /       \
        # y=200         /         \         /         \
        #              /    [2]    \       /    [4]    \
        #             /             \     /             \
        #            /               \   /               \
        #           /                 \ /                 \
        # y=100    0===================1-------------------4
        #           \___            __/ \                 /
        #        [0]: [0,1,1] (0-area)   \               /
        #        [1]: [0,1,--] (masked)   \     [5]     /
        #                                  \           /
        # y=0                               \         /
        #                                    \       /
        #                                     \     /
        #                                      \   /
        # y=-100                                \ /
        #                                        5
        #         x=100    x=150     x=200     x=250     x=300
        #
        # ------------------------------------------------------------
        locator = PolygonWindow(
            nodes_y=[100, 100, 300, 300, 100, -100],
            nodes_x=[100, 200, 150, 250, 300, 250],
            polygon_nodes=np.ma.masked_equal(
                [
                    [0, 1, 1],  # Degenerate cell
                    [0, 1, -1],  # Degenerate cell
                    [0, 1, 2],
                    [2, 1, 3],
                    [1, 4, 3],
                    [4, 1, 5],
                ],
                -1,
            ),
            cr="Cartesian",  # Dummy, non-latitude_longitude CRS
            atol=cf.atol(),
        )
        index = locator.locate(
            200, [100, 150, 200, 250, 300], latlon=False, unique=False
        )
        self.assertEqual(index.tolist(), [-7, 2, 3, 4, -7])

    def test_UGRID_locate_6(self):
        """Test PolygonWindow's distance-based atol."""
        from cf.ugrid_utils import PolygonWindow

        # atol is a distance, independent of the size of the cell
        for size in (1, 1e6):
            nodes_y = [0, 0, size, size]
            nodes_x = [0, size, size, 0]
            faces = [[0, 1, 2, 3]]
            for atol, results in (
                (0, [-2, -2]),
                (0.1 * size, [0, -2]),
            ):
                locator = PolygonWindow(
                    nodes_y, nodes_x, faces, cr="Cartesian", atol=atol
                )
                index = locator.locate(
                    0.5 * size,
                    [1.05 * size, 1.2 * size],
                    latlon=False,
                    unique=False,
                )
                self.assertEqual(index.tolist(), results)

        # The same on the sphere, for a tiny cell
        size = np.degrees(1e-6)
        locator = PolygonWindow([0, 0, size, size], [0, size, size, 0], faces)
        self.assertEqual(locator.locate(0.5 * size, 1.05 * size).size, 0)
        locator = PolygonWindow(
            [0, 0, size, size], [0, size, size, 0], faces, atol=1e-7
        )
        self.assertEqual(locator.locate(0.5 * size, 1.05 * size).tolist(), [0])
        self.assertEqual(locator.locate(0.5 * size, 1.5 * size).size, 0)

        # Vertices lying exactly on the cell's farthest corner are found
        self.assertEqual(
            PolygonWindow(
                [0, 0, size, size], [0, size, size, 0], faces, atol=0
            ).locate(size, size, unique=False)[0],
            0,
        )

    def test_PolygonWindow_debug_timings(self):
        """Log initialization timings only at debug level."""
        from unittest.mock import patch

        from cf.ugrid_utils import PolygonWindow

        with cf.log_level("WARNING"):
            with patch("cf.ugrid_utils.perf_counter") as clock:
                PolygonWindow(
                    [0, 0, 1, 1],
                    [0, 1, 1, 0],
                    [[0, 1, 2, 3]],
                    cr="Cartesian",
                )
                clock.assert_not_called()

        with cf.log_level("DEBUG"):
            with self.assertLogs("cf.ugrid_utils", level="DEBUG") as captured:
                PolygonWindow(
                    [0, 0, 1, 1],
                    [0, 1, 1, 0],
                    [[0, 1, 2, 3]],
                    cr="Cartesian",
                )

            messages = "\n".join(captured.output)
            for stage in (
                "create node vectors",
                "check convexity",
                "fan triangulation",
                "ear clipping",
                "centroids calculation",
                "max_cell_radius calculation",
                "kd-tree creation",
                "total initialization",
            ):
                with self.subTest(stage=stage):
                    self.assertIn(stage, messages)

            with self.assertLogs("cf.ugrid_utils", level="DEBUG") as captured:
                PolygonWindow([], [], np.empty((0, 3), dtype=int))

            self.assertTrue(
                any("total initialization" in line for line in captured.output)
            )

            f = cf.example_field(8)
            with self.assertLogs("cf.ugrid_utils", level="DEBUG") as captured:
                self.assertEqual(cf.locate(34, -44, f).tolist(), [0])

            self.assertTrue(
                any("total initialization" in line for line in captured.output)
            )

    def test_PolygonWindow_out_of_domain_placeholder(self):
        """Out-of-domain indices must be invalid even for empty meshes."""
        from cf.ugrid_utils import PolygonWindow

        for n_cells in (0, 1, 127, 128):
            with self.subTest(n_cells=n_cells):
                faces = np.tile([[0, 1, 2]], (n_cells, 1))
                locator = PolygonWindow(
                    [0, 0, 1], [0, 1, 0], faces, cr="Cartesian"
                )
                result = locator.locate(
                    [2, 3], [2, 3], latlon=False, unique=False
                )
                self.assertEqual(result.tolist(), [-n_cells - 1] * 2)
                self.assertEqual(locator.locate(2, 2, latlon=False).size, 0)
                with self.assertRaises(IndexError):
                    np.arange(n_cells)[result]

        faces = np.ma.masked_equal([[0, 1, -1]], -1)
        locator = PolygonWindow([0, 0], [0, 1], faces, cr="Cartesian")
        self.assertEqual(
            locator.locate(
                [0, 1], [0, 1], latlon=False, unique=False
            ).tolist(),
            [-2, -2],
        )
        self.assertEqual(locator.locate(0, 0, latlon=False).size, 0)

    def test_PolygonWindow_search_widening(self):
        """Find points after widening the nearest-centroid search."""
        from cf.ugrid_utils import PolygonWindow

        locator = PolygonWindow(
            [0, 0, 100, -0.2, -0.2, -0.1],
            [0, 100, 0, -0.2, -0.1, -0.2],
            [[0, 1, 2], [3, 4, 5]],
            cr="Cartesian",
        )
        y = [0.1, -0.18, 300, 0.1]
        x = [0.1, -0.18, 300, 0.1]
        for k_initial in (1, 12):
            with self.subTest(k_initial=k_initial):
                self.assertEqual(
                    locator.locate(
                        y, x, latlon=False, unique=False, k_initial=k_initial
                    ).tolist(),
                    [0, 1, -3, 0],
                )
                self.assertEqual(
                    locator.locate(
                        y, x, latlon=False, k_initial=k_initial
                    ).tolist(),
                    [0, 1],
                )

    def test_PolygonWindow_conversion_units(self):
        """Test missing node units only raise when conversion is needed."""
        from cf.ugrid_utils import PolygonWindow

        cr = cf.CoordinateReference()
        cr.coordinate_conversion.set_parameters(
            {
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 38.0,
                "grid_north_pole_longitude": 190.0,
            }
        )
        degrees = cf.Units("degrees")
        for units_y, units_x, missing in (
            (None, None, "units_y"),
            (None, degrees, "units_y"),
            (degrees, None, "units_x"),
        ):
            with self.subTest(units_y=units_y, units_x=units_x):
                locator = PolygonWindow(
                    [0, 0, 1],
                    [0, 1, 0],
                    [[0, 1, 2]],
                    cr=cr,
                    units_y=units_y,
                    units_x=units_x,
                )
                self.assertEqual(
                    locator.locate(0.25, 0.25, latlon=False).tolist(), [0]
                )
                with self.assertRaisesRegex(ValueError, missing):
                    locator.locate(0.25, 0.25)

    def test_PolygonWindow_ear_clip(self):
        """Test redundant vertices and failures during ear clipping."""
        from cf.ugrid_utils import PolygonWindow

        vertices = np.array(
            [[1, 3], [0, 3], [0, 0], [3, 0], [3, 1], [1, 1], [1, 1]],
            dtype=float,
        )
        variants = (
            vertices,
            np.vstack([vertices, vertices[0]]),
            np.insert(vertices, 3, [1.5, 0], axis=0),
        )
        for cr in ("Cartesian", None):
            for points in variants:
                with self.subTest(cr=cr, points=points):
                    locator = PolygonWindow(
                        nodes_y=points[:, 1],
                        nodes_x=points[:, 0],
                        polygon_nodes=[np.arange(len(points))],
                        cr=cr,
                    )
                    # Check an interior point and a point outside the
                    # cell.
                    self.assertEqual(
                        locator.locate(
                            [0.5, 2],
                            [0.5, 2],
                            latlon=cr is None,
                            unique=False,
                        ).tolist(),
                        [0, -2],
                    )
                    if cr == "Cartesian":
                        triangles = points[locator.triangle_nodes]
                        e1 = triangles[:, 1] - triangles[:, 0]
                        e2 = triangles[:, 2] - triangles[:, 0]
                        areas = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
                        # Every triangle should retain the polygon's
                        # CCW winding.
                        self.assertTrue((areas > 0).all())
                        # Triangles should cover the polygon exactly
                        # once.
                        self.assertAlmostEqual(areas.sum(), 5)

        locator = PolygonWindow(
            [0, 0, 1], [0, 1, 0], [[0, 1, 2]], cr="Cartesian"
        )
        for points, atol in (
            ([[0, 0], [1, 0], [2, 0], [3, 0]], 0),
            ([[0, 0], [1, 0], [1, 1e-8]], 1e-6),
        ):
            result = locator._ear_clip(np.array(points, dtype=float), atol)
            self.assertEqual(result.shape, (0, 3))

        with self.assertRaisesRegex(ValueError, "No valid ear"):
            locator._ear_clip(
                np.array(
                    [[0, 0], [2, 0], [1, 1], [2, 2], [0, 2], [1, 1]],
                    dtype=float,
                ),
                locator.atol,
            )
        with self.assertRaisesRegex(ValueError, "cell 0.*winding"):
            PolygonWindow(
                [0, 2, 2, 0],
                [0, 2, 0, 2],
                [[0, 1, 2, 3]],
                cr="Cartesian",
            )

    def test_PolygonWindow_convexity_blocks(self):
        """Test convexity blocks with uniform and mixed vertex counts."""
        from cf.ugrid_utils import PolygonWindow

        faces = np.array(
            [
                [0, 1, 2, 3],
                [0, 1, 4, 3],
                [0, 1, 1, 3],
                [0, 1, 2, -1],
                [0, 1, -1, -1],
                [-1, -1, -1, -1],
                [0, 1, 2, 3],
            ]
        )
        mask = faces == -1
        expected = [True, False, False, True, False, False, True]
        for cr in ("Cartesian", None):
            locator = PolygonWindow(
                nodes_y=[0, 0, 2, 2, 0.5],
                nodes_x=[0, 2, 2, 0, 0.5],
                polygon_nodes=faces[:1],
                cr=cr,
            )
            for block_size in (1, 3, 100_000):
                for rows in (slice(None), slice(0, 3), slice(0, 0)):
                    with self.subTest(cr=cr, block_size=block_size, rows=rows):
                        result = locator._check_convexity(
                            faces[rows],
                            mask[rows],
                            locator.atol,
                            block_size=block_size,
                        )
                        self.assertEqual(result.tolist(), expected[rows])


if __name__ == "__main__":
    print("Run date:", datetime.datetime.now())
    cf.environment()
    print("")
    unittest.main(verbosity=2)

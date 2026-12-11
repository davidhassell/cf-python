import datetime
import faulthandler
import os
import tempfile
import unittest

import numpy as np

faulthandler.enable()  # to debug seg faults and timeouts

import cf

VN = cf.CF()


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.geometry_1_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "geometry_1.nc"
        )
        self.geometry_2_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "geometry_2.nc"
        )
        self.geometry_3_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "geometry_3.nc"
        )
        self.geometry_4_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "geometry_4.nc"
        )
        self.geometry_interior_ring_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "geometry_interior_ring.nc",
        )
        self.geometry_interior_ring_file_2 = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "geometry_interior_ring_2.nc",
        )

        fd, self.tempfilename = tempfile.mkstemp(
            suffix=".nc", prefix="cf_", dir="."
        )
        os.close(fd)

    def tearDown(self):
        os.remove(self.tempfilename)

    def test_node_count(self):
        f = cf.read(self.geometry_1_file, verbose=0)

        self.assertEqual(len(f), 2, "f = " + repr(f))
        for g in f:
            self.assertTrue(g.equals(g.copy(), verbose=2))
            self.assertEqual(len(g.auxiliary_coordinates()), 2)

        g = f[0]
        for axis in ("X", "Y"):
            coord = g.construct("axis=" + axis)
            self.assertTrue(coord.has_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_part_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_interior_ring(), "axis=" + axis)

        cf.write(f, self.tempfilename, Conventions="CF-" + VN, verbose=0)

        f2 = cf.read(self.tempfilename, verbose=0)
        self.assertEqual(len(f2), 2, "f2 = " + repr(f2))
        for a, b in zip(f, f2):
            self.assertTrue(a.equals(b, verbose=2))

        # Setting of node count properties
        coord = f[0].construct("axis=X")
        nc = coord.get_node_count()
        cf.write(f, self.tempfilename)
        nc.set_property("long_name", "Node counts")
        cf.write(f, self.tempfilename)
        nc.nc_set_variable("new_var_name_X")
        cf.write(f, self.tempfilename)

        # Node count access
        c = g.construct("longitude").copy()
        self.assertTrue(c.has_node_count())
        n = c.del_node_count()
        self.assertFalse(c.has_node_count())
        self.assertIsNone(c.get_node_count(None))
        self.assertIsNone(c.del_node_count(None))
        c.set_node_count(n)
        self.assertTrue(c.has_node_count())
        self.assertTrue(c.get_node_count(None).equals(n, verbose=2))
        self.assertTrue(c.del_node_count(None).equals(n, verbose=2))
        self.assertFalse(c.has_node_count())

    def test_geometry_2(self):
        f = cf.read(self.geometry_2_file, verbose=0)

        self.assertEqual(len(f), 2, "f = " + repr(f))

        for g in f:
            self.assertTrue(g.equals(g.copy(), verbose=2))
            self.assertEqual(len(g.auxiliary_coordinates()), 3)

        g = f[0]
        for axis in ("X", "Y", "Z"):
            coord = g.construct("axis=" + axis)
            self.assertTrue(coord.has_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_part_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_interior_ring(), "axis=" + axis)

        cf.write(f, self.tempfilename, Conventions="CF-" + VN, verbose=0)

        f2 = cf.read(self.tempfilename, verbose=0)

        self.assertEqual(len(f2), 2, "f2 = " + repr(f2))

        for a, b in zip(f, f2):
            self.assertTrue(a.equals(b, verbose=2))

        # Setting of node count properties
        coord = f[0].construct("axis=X")
        nc = coord.get_node_count()
        cf.write(f, self.tempfilename)
        nc.set_property("long_name", "Node counts")
        cf.write(f, self.tempfilename, verbose=0)
        nc.nc_set_variable("new_var_name")
        cf.write(f, self.tempfilename, verbose=0)

    def test_geometry_3(self):
        f = cf.read(self.geometry_3_file, verbose=0)

        self.assertEqual(len(f), 2, "f = " + repr(f))

        for g in f:
            self.assertTrue(g.equals(g.copy(), verbose=2))
            self.assertEqual(len(g.auxiliary_coordinates()), 3)

        g = f[0]
        for axis in ("X", "Y", "Z"):
            coord = g.construct("axis=" + axis)
            self.assertFalse(coord.has_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_part_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_interior_ring(), "axis=" + axis)

        cf.write(f, self.tempfilename, Conventions="CF-" + VN, verbose=0)

        f2 = cf.read(self.tempfilename, verbose=0)

        self.assertEqual(len(f2), 2, "f2 = " + repr(f2))

        for a, b in zip(f, f2):
            self.assertTrue(a.equals(b, verbose=2))

    def test_geometry_4(self):
        f = cf.read(self.geometry_4_file, verbose=0)

        self.assertEqual(len(f), 2, "f = " + repr(f))

        for g in f:
            self.assertTrue(g.equals(g.copy(), verbose=2))
            self.assertEqual(len(g.auxiliary_coordinates()), 3)

        for axis in ("X", "Y"):
            coord = g.construct("axis=" + axis)
            self.assertTrue(coord.has_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_part_node_count(), "axis=" + axis)
            self.assertFalse(coord.has_interior_ring(), "axis=" + axis)

        cf.write(f, self.tempfilename, Conventions="CF-" + VN, verbose=0)

        f2 = cf.read(self.tempfilename, verbose=0)

        self.assertEqual(len(f2), 2, "f2 = " + repr(f2))

        for a, b in zip(f, f2):
            self.assertTrue(a.equals(b, verbose=2))

        # Setting of node count properties
        coord = f[0].construct("axis=X")
        nc = coord.get_node_count()
        cf.write(f, self.tempfilename)
        nc.set_property("long_name", "Node counts")
        cf.write(f, self.tempfilename, verbose=0)
        nc.nc_set_variable("new_var_name")
        cf.write(f, self.tempfilename, verbose=0)

    def test_geometry_interior_ring(self):
        for geometry_file in (
            self.geometry_interior_ring_file,
            self.geometry_interior_ring_file_2,
        ):
            f = cf.read(geometry_file, verbose=0)

            self.assertEqual(len(f), 2, "f = " + repr(f))

            for g in f:
                self.assertTrue(g.equals(g.copy(), verbose=2))
                self.assertEqual(len(g.auxiliary_coordinates()), 4)

            g = f[0]
            for axis in ("X", "Y"):
                coord = g.construct("axis=" + axis)
                self.assertTrue(coord.has_node_count(), "axis=" + axis)
                self.assertTrue(coord.has_part_node_count(), "axis=" + axis)
                self.assertTrue(coord.has_interior_ring(), "axis=" + axis)

            cf.write(f, self.tempfilename, Conventions="CF-" + VN, verbose=0)

            f2 = cf.read(self.tempfilename, verbose=0)

            self.assertEqual(len(f2), 2, "f2 = " + repr(f2))

            for a, b in zip(f, f2):
                self.assertTrue(a.equals(b, verbose=2))

            # Interior ring component
            c = g.construct("longitude")

            self.assertTrue(
                c.interior_ring.equals(
                    g.construct("longitude").get_interior_ring()
                )
            )
            self.assertEqual(c.interior_ring.data.ndim, c.data.ndim + 1)
            self.assertEqual(c.interior_ring.data.shape[0], c.data.shape[0])

            g.dump(display=False)

            d = c.insert_dimension(0)
            self.assertEqual(d.data.shape, (1,) + c.data.shape)
            self.assertEqual(
                d.interior_ring.data.shape, (1,) + c.interior_ring.data.shape
            )

            e = d.squeeze(0)
            self.assertEqual(e.data.shape, c.data.shape)
            self.assertEqual(
                e.interior_ring.data.shape, c.interior_ring.data.shape
            )

            t = d.transpose()
            self.assertEqual(
                t.data.shape,
                d.data.shape[::-1],
                (t.data.shape, c.data.shape[::-1]),
            )
            self.assertEqual(
                t.interior_ring.data.shape,
                d.interior_ring.data.shape[-2::-1]
                + (d.interior_ring.data.shape[-1],),
            )

            # Subspacing
            g = g[1, ...]
            c = g.construct("longitude")

            self.assertEqual(
                c.interior_ring.data.shape[0], 1, c.interior_ring.data.shape
            )
            self.assertEqual(c.interior_ring.data.ndim, c.data.ndim + 1)
            self.assertEqual(c.interior_ring.data.shape[0], c.data.shape[0])

            # Setting of node count properties
            coord = f[0].construct("axis=Y")
            nc = coord.get_node_count()
            nc.set_property("long_name", "Node counts")
            cf.write(f, self.tempfilename)

            nc.nc_set_variable("new_var_name")
            cf.write(f, self.tempfilename)

            # Setting of part node count properties
            coord = f[0].construct("axis=X")
            pnc = coord.get_part_node_count()
            pnc.set_property("long_name", "Part node counts")
            cf.write(f, self.tempfilename)

            pnc.nc_set_variable("new_var_name")
            cf.write(f, self.tempfilename)

            pnc.nc_set_dimension("new_dim_name")
            cf.write(f, self.tempfilename)

    def test_geometry_interior_ring_roll(self):
        f = cf.read(self.geometry_interior_ring_file, verbose=0)[0]

        g = f.roll(0, 1)
        self.assertFalse(f.equals(g))
        h = g.roll(0, 1)
        self.assertTrue(f.equals(h))

        for r in (-4, -2, 0, 2, 4):
            h = f.roll(0, r)
            self.assertTrue(f.equals(h))

        for r in (-3, -1, 1, 3):
            h = f.roll(0, r)
            self.assertFalse(f.equals(h))

    def test_geometry_interior_ring_flip(self):
        f = cf.read(self.geometry_interior_ring_file, verbose=0)[0]

        g = f.flip(0)
        self.assertFalse(f.equals(g))
        h = g.flip(0)
        self.assertTrue(f.equals(h))

    def test_geometry_interior_ring_flatten(self):
        f = cf.read(self.geometry_interior_ring_file, verbose=0)[0]

        for i in (0, 1):
            self.assertTrue(f.equals(f.flatten(i), verbose=1))

    def test_geometry_interior_ring_files(self):
        f = cf.read(self.geometry_interior_ring_file, verbose=0)[0]

        self.assertTrue(isinstance(f.get_filenames(), set))

    def test_locate_polygon_geometry(self):
        """Locate points in polygon parts and an interior ring."""
        f = cf.read(self.geometry_interior_ring_file)[0]
        y = [2, 7, 25, 5, 2, 60]
        x = [10, 10, 10, 5, 40, 60]
        expected = [0, -3, 0, 0, 1, -3]

        self.assertEqual(cf.locate(y, x, f, unique=False).tolist(), expected)
        self.assertEqual(cf.locate(y, x, f).tolist(), [0, 1])
        self.assertEqual(
            cf.locate(y, x, f.domain, unique=False).tolist(), expected
        )
        operator = cf.locate(None, None, f, return_domain_operator=True)
        self.assertEqual(
            operator(y, x, unique=False, k_initial=1).tolist(), expected
        )
        self.assertEqual(cf.locate(y, x, unique=False)(f).tolist(), expected)

        line = cf.read(self.geometry_1_file)[0]
        with self.assertRaises(NotImplementedError):
            cf.locate(0, 0, line)

    def test_locate_polygon_geometry_empty_cell(self):
        """Retain the geometry axis size when a cell has no rings."""
        f = cf.read(self.geometry_interior_ring_file)[0]
        for axis in ("X", "Y"):
            coordinate = f.construct("axis=" + axis)
            bounds = coordinate.bounds.array
            bounds[1, ...] = np.ma.masked
            coordinate.bounds.set_data(cf.Data(bounds, units=coordinate.Units))

        self.assertEqual(
            cf.locate([2, 2], [10, 40], f, unique=False).tolist(), [0, -3]
        )
        for axis in ("X", "Y"):
            coordinate = f.construct("axis=" + axis)
            bounds = coordinate.bounds.array
            bounds[:] = np.ma.masked
            coordinate.bounds.set_data(cf.Data(bounds, units=coordinate.Units))

        self.assertEqual(cf.locate(2, 10, f, unique=False).tolist(), [-3])
        self.assertEqual(cf.locate(2, 10, f).tolist(), [])

    def test_locate_polygon_geometry_no_holes(self):
        """Locate multipart polygons without interior-ring metadata."""
        f = cf.read(self.geometry_interior_ring_file)[0]
        for axis in ("X", "Y"):
            f.construct("axis=" + axis).del_interior_ring()

        self.assertEqual(
            cf.locate([2, 25, 60], [10, 10, 60], f, unique=False).tolist(),
            [0, 0, -3],
        )

    def test_locate_polygon_geometry_island(self):
        """Find an island inside a hole in the same or another cell."""
        # ------------------------------------------------------------
        # Schematic (x horizontal, y vertical; not to scale):
        #
        # 10  +-------------------------+      d
        #     |        exterior         |
        #  8  |      +-----------+      |
        #  7  |      | +-------+ |      |
        #  5  |      |b| island| |      |
        #     |      | |     c | |      |
        # 3.1 |      | +-------+ |      |
        #  3  |      +---hole----+      |
        #     | a                       |
        #  0  +-------------------------+
        #     0      3 4       7 8     10  x
        #
        # Points (x, y): a=(0.5, 0.5), b=(3.2, 5),
        #                c=(6.65, 3.34), d=(20, 10) outside.
        # ------------------------------------------------------------
        rings = [
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],
            [(3, 3), (3, 8), (8, 8), (8, 3), (3, 3)],
            [(4, 3.1), (7, 3.1), (7, 7), (4, 7), (4, 3.1)],
        ]
        for island_cell in (0, 1):
            with self.subTest(island_cell=island_cell):
                f = cf.read(self.geometry_interior_ring_file)[0]
                for axis, column in (("X", 0), ("Y", 1)):
                    coordinate = f.construct("axis=" + axis)
                    bounds = np.ma.masked_all((2, 3, 5))
                    flags = np.ma.masked_all((2, 3), dtype=int)
                    island_part = 0
                    if island_cell == 0:
                        island_part = 2

                    for cell, part, ring, flag in (
                        (0, 0, 0, 0),
                        (0, 1, 1, 1),
                        (island_cell, island_part, 2, 0),
                    ):
                        bounds[cell, part] = np.array(rings[ring])[:, column]
                        flags[cell, part] = flag

                    coordinate.bounds.set_data(
                        cf.Data(bounds, units=coordinate.Units)
                    )
                    coordinate.interior_ring.set_data(cf.Data(flags))

                # Check points a, b, c, and d from the diagram
                operator = cf.locate(
                    None, None, f, return_domain_operator=True
                )
                self.assertEqual(
                    operator(
                        [0.5, 5, 3.34, 10],
                        [0.5, 3.2, 6.65, 20],
                        unique=False,
                        k_initial=1,
                    ).tolist(),
                    [0, -3, island_cell, -3],
                )

    def test_locate_polygon_geometry_rotated(self):
        """Locate points using geometry coordinate reference conversion."""
        import pyproj

        from cf.mixin.utils.grid_mapping import create_projection_CRS

        f = cf.read(self.geometry_interior_ring_file)[0]
        cr = cf.CoordinateReference()
        cr.set_coordinates(["auxiliarycoordinate0", "auxiliarycoordinate1"])
        cr.coordinate_conversion.set_parameters(
            {
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 38.0,
                "grid_north_pole_longitude": 190.0,
            }
        )
        transformer = pyproj.Transformer.from_crs(
            create_projection_CRS(cr, "latitude_longitude"),
            create_projection_CRS(cr, "rotated_latitude_longitude"),
            always_xy=True,
        )
        y_bounds = f.coord("Y").bounds.array
        x_bounds = f.coord("X").bounds.array
        mask = np.ma.getmaskarray(x_bounds)
        x_rotated, y_rotated = transformer.transform(
            x_bounds.filled(0), y_bounds.filled(0)
        )
        for axis, bounds in (("X", x_rotated), ("Y", y_rotated)):
            coordinate = f.coord(axis)
            coordinate.bounds.set_data(
                cf.Data(np.ma.array(bounds, mask=mask), units=coordinate.Units)
            )

        f.del_construct("coordinatereference0")
        f.set_construct(cr)
        y = [2, 7, 25]
        x = [10, 10, 10]
        self.assertEqual(cf.locate(y, x, f, unique=False).tolist(), [0, -3, 0])
        x_rotated, y_rotated = transformer.transform(x, y)
        self.assertEqual(
            cf.locate(
                y_rotated, x_rotated, f, latlon=False, unique=False
            ).tolist(),
            [0, -3, 0],
        )


if __name__ == "__main__":
    print("Run date:", datetime.datetime.now())
    cf.environment()
    print()
    unittest.main(verbosity=2)

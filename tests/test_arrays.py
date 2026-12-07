"""配置の生成・向き・チャネル順を検証。"""
import unittest

import numpy as np

from utils.geometry import ArrayGeometry, arrays


class TestArrayFactories(unittest.TestCase):
    def test_linear_axes_and_center(self):
        for i in range(3):
            expected = np.tile([1., 2., 3.], (4, 1))
            expected[:, i] += [-0.75, -0.25, 0.25, 0.75]
            array = arrays.linear(4, 0.5, endfire=np.eye(3)[i], broadside=np.eye(3)[(i + 1) % 3], center=[1, 2, 3])
            np.testing.assert_allclose(array, expected)
        np.testing.assert_array_equal(arrays.linear(1, 2), [[0, 0, 0]])

    def test_planar_order(self):
        array = arrays.planar(3, 2, 2, 4, center=[10, 20, 30], broadside=[0, 0, 1], endfire=[1, 0, 0])
        np.testing.assert_array_equal(array,
            [[8, 18, 30], [10, 18, 30], [12, 18, 30],
             [8, 22, 30], [10, 22, 30], [12, 22, 30]])
        np.testing.assert_array_equal(arrays.planar(1, 1, 2, 3), [[0, 0, 0]])

    def test_arc_endpoints_and_single(self):
        array = arrays.arc(3, 2, np.pi, center=[1, 2, 3])
        np.testing.assert_allclose(array, [[1, 0, 3], [3, 2, 3], [1, 4, 3]], atol=1e-14)
        single = arrays.arc(1, 2, np.pi, angle_center=np.pi / 2)
        np.testing.assert_allclose(single, [[0, 2, 0]], atol=1e-14)

    def test_circle_and_cylinder(self):
        ring = arrays.circular(4, 2, start_angle=np.pi / 2)
        expected = [[0, 2, 0], [-2, 0, 0], [0, -2, 0], [2, 0, 0]]
        np.testing.assert_allclose(ring, expected, atol=1e-14)
        cylinder = arrays.cylindrical(4, 3, 2, 5, start_angle=np.pi / 2, center=[1, 2, 3])
        for layer, z in enumerate([-2, 3, 8]):
            np.testing.assert_allclose(cylinder[layer * 4:(layer + 1) * 4],
                                       ring + [1, 2, z], atol=1e-14)
        self.assertEqual(np.unique(cylinder, axis=0).shape[0], 12)
        np.testing.assert_allclose(arrays.cylindrical(1, 1, 2, 5), [[2, 0, 0]])

    def test_sparse_order_ownership_and_delays(self):
        base = arrays.linear(8, 0.5)
        indices = [7, 0, 3]
        sparse = arrays.sparse(base, indices)
        np.testing.assert_array_equal(sparse, base[indices])
        np.testing.assert_array_equal(ArrayGeometry(sparse).delays(np.pi / 2, 0, 340),
                                      ArrayGeometry(base).delays(np.pi / 2, 0, 340)[indices])
        sparse[:] = 0
        self.assertTrue(np.any(base[indices] != 0))

    def test_invalid_parameters(self):
        for count in (0, -1, True, 2.5):
            for factory in (lambda: arrays.linear(count, 1),
                            lambda: arrays.planar(1, count, 1, 1),
                            lambda: arrays.arc(count, 1, 1),
                            lambda: arrays.circular(count, 1),
                            lambda: arrays.cylindrical(1, count, 1, 1)):
                with self.assertRaises((TypeError, ValueError)):
                    factory()
        for value in (0, -1, np.inf, np.nan, [1], 1j, True):
            for factory in (lambda: arrays.linear(2, value),
                            lambda: arrays.planar(2, 2, 1, value),
                            lambda: arrays.arc(2, value, 1),
                            lambda: arrays.circular(2, value),
                            lambda: arrays.cylindrical(2, 2, 1, value)):
                with self.assertRaises((TypeError, ValueError)):
                    factory()
        for span in (0, -1, 2 * np.pi, 7, np.nan):
            with self.assertRaises(ValueError):
                arrays.arc(3, 1, span)
        for center in ([0, 0], [[0, 0, 0]], [0, 0, np.inf]):
            with self.assertRaises(ValueError):
                arrays.circular(3, 1, center=center)
        with self.assertRaises(ValueError):
            arrays.linear(2, 1, endfire=[1, 0, 0])
        for indices in ([], [[0]], [0, 0], [-1], [3], [True], [0.5]):
            with self.assertRaises((TypeError, ValueError)):
                arrays.sparse(arrays.linear(3, 1), indices)

    def test_all_shapes_in_arbitrary_frame(self):
        b = np.array([1., 2., 3.])
        e = np.array([2., -1., 0.])
        b /= np.linalg.norm(b)
        e /= np.linalg.norm(e)
        frame = np.stack((b, e, np.cross(b, e)))
        center = np.array([4., 5., 6.])
        for factory, args in [(arrays.linear, (5, 0.2)),
                              (arrays.planar, (3, 2, 0.2, 0.3)),
                              (arrays.arc, (5, 2, 1)),
                              (arrays.circular, (5, 2)),
                              (arrays.cylindrical, (5, 3, 2, 0.3))]:
            with self.subTest(shape=factory.__name__):
                local = factory(*args)
                actual = factory(*args, broadside=b * 7, endfire=e * 3, center=center)
                np.testing.assert_allclose(actual, local @ frame + center, atol=1e-14)
                self.assertEqual(actual.dtype, np.dtype('float64'))
                np.testing.assert_allclose(np.linalg.norm(actual[0] - actual[-1]),
                                           np.linalg.norm(local[0] - local[-1]))

    def test_broadside_and_endfire_delays(self):
        line = ArrayGeometry(arrays.linear(5, 0.5, broadside=[0, 0, 1], endfire=[-1, 0, 0]))
        np.testing.assert_allclose(line.delays(0, np.pi / 2, 1), 0, atol=1e-15)
        np.testing.assert_allclose(line.delays(np.pi, 0, 1), [1, 0.5, 0, -0.5, -1])
        plane = ArrayGeometry(arrays.planar(3, 4, 0.5, 0.2, broadside=[0, 0, 1], endfire=[1, 0, 0]))
        np.testing.assert_allclose(plane.delays(0, np.pi / 2, 1), 0, atol=1e-15)

    def test_invalid_frames(self):
        for direction in ([0, 0, 0], [1, 2], [[1, 0, 0]], [np.nan, 0, 0], [np.inf, 0, 0]):
            for name in ('broadside', 'endfire'):
                with self.assertRaises(ValueError):
                    arrays.linear(3, 1, **{name: direction})
        for direction in ([1, 1, 0], [1, 0, 0], [-1, 0, 0]):
            with self.assertRaises(ValueError):
                arrays.circular(4, 1, endfire=direction)

    def test_sparse_invalid_positions(self):
        for positions in ([], [1, 2, 3], [[1, 2]], [[np.inf, 0, 0]]):
            with self.assertRaises(ValueError):
                arrays.sparse(positions, [0])


if __name__ == '__main__':
    unittest.main()

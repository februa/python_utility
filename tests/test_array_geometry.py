"""平面波の到達時間の符号・座標系と、座標の所有権を検証。"""
import unittest

import numpy as np

from utils.geometry import ArrayGeometry


class TestArrayGeometry(unittest.TestCase):
    def test_cardinal_directions_and_sign(self):
        array = ArrayGeometry(np.eye(3) * 1500)
        for az, el, expected in [(0, 0, [-1, 0, 0]),
                                 (np.pi / 2, 0, [0, -1, 0]),
                                 (0, np.pi / 2, [0, 0, -1]),
                                 (np.pi, 0, [1, 0, 0])]:
            np.testing.assert_allclose(array.delays(az, el, 1500), expected, atol=1e-15)

    def test_reference_translation_and_oblique_direction(self):
        positions = np.array([[1., 2., 3.], [-2., 4., 1.]])
        reference = np.array([2., 3., 4.])
        array = ArrayGeometry(positions)
        np.testing.assert_array_equal(array.relative_to(reference), positions - reference)
        az, el = np.pi / 4, np.arctan(1 / np.sqrt(2))
        expected = -(positions - reference).sum(axis=1) / np.sqrt(3) / 340
        np.testing.assert_allclose(array.delays(az, el, 340, reference=reference), expected)
        shift = np.array([10., -3., 7.])
        translated = ArrayGeometry(positions + shift)
        np.testing.assert_allclose(translated.delays(az, el, 340, reference=reference + shift), expected)

    def test_ownership_and_single_channel(self):
        positions = np.array([[1., 2., 3.]])
        array = ArrayGeometry(positions)
        positions[:] = 99
        array.positions[:] = 88
        array.relative_to([0, 0, 0])[:] = 77
        self.assertEqual(array.n_channels, 1)
        np.testing.assert_array_equal(array.positions, [[1, 2, 3]])
        np.testing.assert_array_equal(array.delays(0, 0, 1, reference=[1, 2, 3]), [0])

    def test_validation(self):
        for value in ([], [1, 2, 3], [[1, 2]], np.empty((0, 3)),
                      [[np.nan, 0, 0]], [[0, np.inf, 0]]):
            with self.assertRaises(ValueError):
                ArrayGeometry(value)
        for value in ([[1j, 0, 0]], [['1', '2', '3']], [[True, False, True]]):
            with self.assertRaises(TypeError):
                ArrayGeometry(value)
        array = ArrayGeometry([[0, 0, 0]])
        for reference in ([0, 0], [[0, 0, 0]], [0, 0, np.inf]):
            with self.assertRaises(ValueError):
                array.relative_to(reference)
        for az, el, speed in [(np.nan, 0, 1), (0, np.inf, 1), (0, 0, 0),
                               (0, 0, -1), (0, 0, np.inf), ([0], 0, 1)]:
            with self.assertRaises(ValueError):
                array.delays(az, el, speed)


if __name__ == '__main__':
    unittest.main()

import unittest

import numpy as np
from numpy.testing import assert_allclose

from utils import beam_directions
from utils.beam_grid import BeamGrid, GridScale


class BeamDirectionsTests(unittest.TestCase):
    def test_axes_and_layout(self):
        az = BeamGrid.from_array([0, np.pi / 2, np.pi])
        el = BeamGrid.from_array([0, np.pi / 2])
        result = beam_directions(az, el)
        self.assertEqual(result.shape, (2, 3, 3))
        assert_allclose(result[0], [[1, 0, 0], [0, 1, 0], [-1, 0, 0]], atol=1e-15)
        assert_allclose(result[1], [[0, 0, 1]] * 3, atol=1e-15)

    def test_padding_across_scale_turns(self):
        # 各スケールの既知の外挿角度。COSでは両端の折り返しをまたぐ。
        cases = [
            (GridScale.ANGLE, [0, 90, 180], [-90, 0, 90, 180, 270]),
            (GridScale.SIN, [-90, 0, 90], [-180, -90, 0, 90, 180]),
            (GridScale.COS, [0, 90, 180], [-90, 0, 90, 180, 270]),
        ]
        el = BeamGrid.from_array(np.deg2rad([-30, 0, 20]))
        for scale, physical, padded in cases:
            with self.subTest(scale=scale):
                az = BeamGrid.from_range(*np.deg2rad([physical[0], physical[-1]]), 3, scale)
                result = beam_directions(az, el, np.int64(1))
                self.assertEqual(result.shape, (3, 5, 3))
                angles = np.deg2rad(padded)
                assert_allclose(result[1, :, 0], np.cos(angles), atol=1e-15)
                assert_allclose(result[1, :, 1], np.sin(angles), atol=1e-15)
                assert_allclose(np.linalg.norm(result, axis=-1), 1)
                assert_allclose(result[:, 1:4], beam_directions(az, el))
                assert_allclose(az.angles, np.deg2rad(physical))

    def test_single_beam_and_multiple_padding(self):
        az = BeamGrid(0, np.pi / 4, 1)
        el = BeamGrid.from_array([0])
        result = beam_directions(az, el, 2)
        assert_allclose(result[0, :, 0], [0, 2**-0.5, 1, 2**-0.5, 0], atol=1e-15)
        assert_allclose(result[0, :, 1], [-1, -2**-0.5, 0, 2**-0.5, 1], atol=1e-15)

    def test_validation(self):
        grid = BeamGrid.from_array([0])
        for padding in [-1, 1.5, True, np.bool_(False), "1"]:
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                beam_directions(grid, grid, padding)
        with self.assertRaises(ValueError):
            beam_directions(grid, grid, 1)
        with self.assertRaises(TypeError):
            beam_directions([0], grid)
        with self.assertRaises(TypeError):
            beam_directions(grid, [0])

    def test_monotonic_az_ranges(self):
        el = BeamGrid.from_array([0])
        for scale, offset in [(GridScale.COS, 0), (GridScale.SIN, -0.5)]:
            for k in [-2, -1, 0, 1, 2]:
                start = (k + offset) * np.pi
                for left, right in [(0, 1), (0.1, 0.9), (0, 0.5)]:
                    with self.subTest(scale=scale, k=k, bounds=(left, right)):
                        az = BeamGrid.from_range(start + left*np.pi, start + right*np.pi, 5, scale)
                        result = beam_directions(az, el, 2)
                        self.assertEqual(result.shape, (1, 9, 3))
                for left, right in [(-0.1, 0.1), (0.9, 1.1), (0, 2)]:
                    az = BeamGrid.from_range(start + left*np.pi, start + right*np.pi, 5, scale)
                    for padding in [0, 2]:
                        with self.subTest(scale=scale, k=k, padding=padding, bounds=(left, right)):
                            with self.assertRaisesRegex(ValueError, "monotonic half-period"):
                                beam_directions(az, el, padding)

    def test_port_and_starboard(self):
        el = BeamGrid.from_array([0])
        right = BeamGrid.from_range(0, np.pi, 5, GridScale.COS)
        left = BeamGrid.from_range(np.pi, 2*np.pi, 5, GridScale.COS)
        r = beam_directions(right, el, 1)[0, 1:-1]
        l = beam_directions(left, el, 1)[0, 1:-1][::-1]
        assert_allclose(r[:, 0], l[:, 0], atol=1e-15)
        assert_allclose(r[:, 1], -l[:, 1], atol=1e-15)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from utils.grid import BeamDirections, BeamGrid, BeamInterpolationGrid


class BeamDirectionsTests(unittest.TestCase):
    def test_axes_and_layout(self):
        az = BeamGrid.from_array([0, np.pi / 2, np.pi])
        el = BeamGrid.from_array([0, np.pi / 2])
        beams = BeamDirections(az_grid=az, el_grid=el)
        result = beams.directions
        self.assertEqual(result.shape, (2, 3, 3))
        self.assertEqual(result.dtype, np.float64)
        assert_allclose(result[0], [[1, 0, 0], [0, 1, 0], [-1, 0, 0]], atol=1e-15)
        assert_allclose(result[1], [[0, 0, 1]] * 3, atol=1e-15)
        assert_allclose(beams.cosaz, [1, 0, -1], atol=1e-15)
        assert_allclose(beams.sinaz, [0, 1, 0], atol=1e-15)
        assert_allclose(beams.cosel, [1, 0], atol=1e-15)
        assert_allclose(beams.sinel, [0, 1], atol=1e-15)

    def test_mixed_grid_types(self):
        az = BeamGrid.from_range(0, np.pi, 5, scale="cos")
        el = BeamGrid.from_range(-np.pi / 2, np.pi / 2, 5, scale="sin")
        for az_pad in [False, True]:
            for el_pad in [False, True]:
                with self.subTest(az_pad=az_pad, el_pad=el_pad):
                    az_input = BeamInterpolationGrid(az, npad=2) if az_pad else az
                    el_input = BeamInterpolationGrid(el, npad=1) if el_pad else el
                    beams = BeamDirections(az_input, el_input)
                    result = beams.directions
                    self.assertEqual(result.shape, (7 if el_pad else 5, 9 if az_pad else 5, 3))
                    self.assertEqual(beams.cosaz.shape, (len(az_input),))
                    self.assertEqual(beams.cosel.shape, (len(el_input),))
                    assert_allclose(np.linalg.norm(result, axis=-1), 1, atol=1e-15)
                    az_slice = az_input.physical_slice if az_pad else slice(None)
                    el_slice = el_input.physical_slice if el_pad else slice(None)
                    assert_allclose(result[el_slice, az_slice], BeamDirections(az, el).directions)
                    if az_pad:
                        assert_allclose(beams.cosaz, [1, 1, 1, 0.5, 0, -0.5, -1, -1, -1], atol=1e-15)
                        self.assertGreater(az_input.coordinates[0], 1)
                        self.assertLess(az_input.coordinates[-1], -1)
                    if el_pad:
                        assert_allclose(result[0], result[1])
                        assert_allclose(result[-1], result[-2])

    def test_full_circle_and_single_beam(self):
        el = BeamGrid.from_array([0])
        for scale in ["angle", "sin", "cos"]:
            az = BeamGrid.from_range(0, 2 * np.pi, 9, scale=scale)
            result = BeamDirections(az, el).directions
            assert_allclose(result[0, 0], result[0, -1], atol=1e-15)
            assert_allclose(np.linalg.norm(result, axis=-1), 1)
        single = BeamDirections(BeamGrid.from_array([0]), el)
        assert_array_equal(single.directions, [[[1, 0, 0]]])

    def test_port_and_starboard(self):
        el = BeamGrid.from_array([0])
        right = BeamInterpolationGrid(BeamGrid.from_range(0, np.pi, 5, scale="cos"), npad=1)
        left = BeamInterpolationGrid(BeamGrid.from_range(np.pi, 2 * np.pi, 5, scale="cos"), npad=1)
        r = BeamDirections(right, el).directions[0]
        l = BeamDirections(left, el).directions[0, ::-1]
        assert_allclose(r[:, 0], l[:, 0], atol=1e-15)
        assert_allclose(r[:, 1], -l[:, 1], atol=1e-15)

    def test_independent_arrays(self):
        grid = BeamGrid.from_array([0])
        beams = BeamDirections(grid, grid)
        for name in ["cosaz", "sinaz", "cosel", "sinel", "directions"]:
            values = getattr(beams, name)
            expected = values.copy()
            values[:] = 100
            assert_array_equal(getattr(beams, name), expected)
        assert_array_equal(grid.angles, [0])

    def test_validation(self):
        grid = BeamGrid.from_array([0])
        for invalid in [[0], None, 0]:
            with self.assertRaises(TypeError):
                BeamDirections(invalid, grid)
            with self.assertRaises(TypeError):
                BeamDirections(grid, invalid)


if __name__ == "__main__":
    unittest.main()

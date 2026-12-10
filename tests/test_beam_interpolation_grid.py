import unittest

import numpy as np
from numpy.testing import assert_allclose

from utils.grid import BeamGrid, BeamInterpolationGrid


class BeamInterpolationGridTests(unittest.TestCase):
    def test_clipped_angles_and_valid_slice(self):
        for scale, offset in [("cos", 0), ("sin", -0.5)]:
            for branch in range(-2, 3):
                with self.subTest(scale=scale, branch=branch):
                    lo = (branch + offset) * np.pi
                    hi = lo + np.pi
                    grid = BeamGrid.from_range(lo, hi, 5, scale=scale)
                    interp = BeamInterpolationGrid(grid, npad=2)
                    expected = np.concatenate(([lo, lo], grid.angles, [hi, hi]))
                    assert_allclose(interp.angles, expected, atol=1e-14)
                    self.assertEqual(interp.angles_valid_slice, interp.physical_slice)
                    assert_allclose(interp.angles_valid, grid.angles)
                    assert_allclose(interp.cos, np.cos(expected), atol=1e-14)
                    assert_allclose(interp.sin, np.sin(expected), atol=1e-14)
                    interp.angles[:] = 100
                    assert_allclose(interp.angles, expected, atol=1e-14)

    def test_valid_angles_include_outer_points(self):
        grid = BeamGrid.from_range(np.pi / 3, 2 * np.pi / 3, 3, scale="cos")
        interp = BeamInterpolationGrid(grid, npad=2)
        self.assertEqual(interp.physical_slice, slice(2, 5))
        self.assertEqual(interp.angles_valid_slice, slice(1, 6))
        assert_allclose(interp.angles_valid, interp.angles[interp.angles_valid_slice])
        assert_allclose(interp.angles_valid[1:-1], grid.angles)
        self.assertAlmostEqual(interp.angles[0], 0)
        self.assertAlmostEqual(interp.angles[-1], np.pi)
        angle = BeamInterpolationGrid(BeamGrid(0, 0.5, 3), npad=2)
        self.assertEqual(angle.angles_valid_slice, slice(0, len(angle)))
        assert_allclose(angle.angles_valid, angle.coordinates)

    def test_reference_and_index_conversion(self):
        for scale in ("angle", "cos", "sin"):
            grid = BeamGrid.from_range(0, np.pi / 2, 5, scale=scale)
            interp = BeamInterpolationGrid(grid, npad=2)
            self.assertEqual(interp.nbeam, 9)
            self.assertEqual(len(interp), 9)
            assert_allclose(interp.indices, np.arange(9))
            assert_allclose(interp[:], interp.coordinates)
            self.assertEqual(interp[-1], interp.coordinates[-1])
            self.assertNotEqual(interp.coordinate_at(-1), interp[-1])
            indices = np.array([-1, 0, 2.5, 8, 10])
            assert_allclose(interp.index_at(interp.coordinate_at(indices)), indices)
            assert_allclose(interp.coordinate_at(interp.indices), interp[:])
            assert_allclose(interp[interp.physical_slice], interp.to_coordinate(grid[:]), atol=1e-14)
            selected = interp.beam_indices(slice(None, None, -1))
            self.assertEqual(list(selected), list(range(8, -1, -1)))
            self.assertEqual(list(selected), list(range(8, -1, -1)))
            source = np.array([-1, 0, 0])
            result = interp.beam_indices(source)
            assert_allclose(result, [8, 0, 0])
            result[:] = 1
            assert_allclose(source, [-1, 0, 0])
            with self.assertRaises(IndexError):
                interp.beam_indices([9])
            with self.assertRaises(IndexError):
                _ = interp[9]

    def test_cos_padding_does_not_fold(self):
        grid = BeamGrid.from_range(0, np.pi, 5, scale="cos")
        interp = BeamInterpolationGrid(grid, npad=1)
        assert_allclose(interp.coordinates, [1.5, 1, 0.5, 0, -0.5, -1, -1.5])
        assert_allclose(interp.coordinates[interp.physical_slice], grid.cos, atol=1e-15)
        assert_allclose(interp.to_coordinate([0, np.pi / 2, np.pi]), [1, 0, -1], atol=1e-15)
        interp.coordinates[:] = 0
        self.assertEqual(interp.coordinates[0], 1.5)

    def test_all_branches_and_scales(self):
        for scale, offset, transform in [("cos", 0, np.cos), ("sin", -0.5, np.sin)]:
            for k in range(-2, 3):
                for left, right in [(0, 1), (0.1, 0.9)]:
                    with self.subTest(scale=scale, k=k, left=left):
                        lo, hi = (k + offset + left) * np.pi, (k + offset + right) * np.pi
                        grid = BeamGrid.from_range(lo, hi, 9, scale=scale)
                        interp = BeamInterpolationGrid(grid, npad=np.int64(2))
                        coords = interp.coordinates
                        self.assertEqual(coords.shape, (13,))
                        assert_allclose(coords[interp.physical_slice], transform(grid.angles), atol=1e-14)
                        assert_allclose(np.abs(np.diff(coords)), grid.step, atol=1e-14)
                        self.assertTrue(np.all(np.diff(coords) > 0) or np.all(np.diff(coords) < 0))
                        with self.assertRaises(ValueError):
                            interp.to_coordinate((k + offset + 1.1) * np.pi)

    def test_angle_single_and_no_padding(self):
        grid = BeamGrid(0, 0.5, 3)
        interp = BeamInterpolationGrid(grid, npad=2)
        assert_allclose(interp.coordinates, [-1, -0.5, 0, 0.5, 1, 1.5, 2])
        self.assertEqual(float(interp.to_coordinate(-10)), -10)
        assert_allclose(BeamInterpolationGrid(grid).coordinates, grid.angles)
        single = BeamInterpolationGrid(BeamGrid(0, 0.5, 1, scale="cos"), npad=1)
        assert_allclose(single.coordinates, [1.5, 1, 0.5])

    def test_validation(self):
        grid = BeamGrid(0, 0.5, 3)
        for padding in [-1, True, 1.5]:
            with self.assertRaises(ValueError):
                BeamInterpolationGrid(grid, npad=padding)
        with self.assertRaises(TypeError):
            BeamInterpolationGrid([0])
        with self.assertRaises(ValueError):
            BeamInterpolationGrid(BeamGrid.from_array([0, 1]))
        for scale, lo, hi in [("cos", -0.1, 0.1), ("sin", 0, np.pi)]:
            with self.assertRaises(ValueError):
                BeamInterpolationGrid(BeamGrid.from_range(lo, hi, 5, scale=scale))
        with self.assertRaises(ValueError):
            BeamInterpolationGrid(grid).to_coordinate(np.nan)

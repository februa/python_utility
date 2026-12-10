"""角度格子の回帰テスト（unittestの自動検出で実行）。"""
import unittest
from dataclasses import FrozenInstanceError, replace

import numpy as np
from numpy.testing import assert_allclose

from utils.grid import BeamGrid, GridScale


class BeamGridTests(unittest.TestCase):
    def test_dataclass_initialization_and_replace(self):
        grid = BeamGrid(0, 0.5, 5, scale="cos")
        self.assertEqual(replace(grid), grid)
        resized = replace(grid, nbeam=3)
        self.assertIs(resized.scale, GridScale.COS)
        assert_allclose(resized.angles, grid.angles[:3])
        explicit = BeamGrid.from_array([0, 0.2, 1])
        self.assertEqual(replace(explicit), explicit)
        assert_allclose(replace(explicit).angles, explicit.angles)
        self.assertIn("GridScale.COS", repr(grid))
        self.assertFalse(hasattr(grid, "__dict__"))
        with self.assertRaises(FrozenInstanceError):
            setattr(grid, "scale", GridScale.SIN)

    def test_string_scale(self):
        for scale in GridScale:
            direct = BeamGrid(0, 0.5, 5, scale=scale.value)
            expected = BeamGrid(0, 0.5, 5, scale=scale)
            self.assertIs(direct.scale, scale)
            assert_allclose(direct.angles, expected.angles)
            ranged = BeamGrid.from_range(0, np.pi, 5, scale=scale.value)
            self.assertIs(ranged.scale, scale)
            assert_allclose(ranged.angles, BeamGrid.from_range(0, np.pi, 5, scale).angles)
        self.assertIs(BeamGrid(0, 1, 3).scale, GridScale.ANGLE)
        self.assertIs(BeamGrid.from_range(0, 1, 3).scale, GridScale.ANGLE)
        self.assertIs(BeamGrid.from_array([0, 1]).scale, GridScale.ANGLE)
        for scale in ["invalid", "COS", "", None, 1]:
            with self.assertRaises(ValueError):
                BeamGrid(0, 1, 3, scale=scale)
            with self.assertRaises(ValueError):
                BeamGrid.from_range(0, 1, 3, scale=scale)

    def test_array_access_and_selection(self):
        for grid in [BeamGrid(0, 1, 5), BeamGrid.from_array([0, 1, 2, 3, 4])]:
            self.assertEqual(len(grid), 5)
            assert_allclose(grid.indices, [0, 1, 2, 3, 4])
            self.assertEqual(grid[-1], 4)
            assert_allclose(grid[::-2], [4, 2, 0])
            assert_allclose(grid[[3, 1]], [3, 1])
            with self.assertRaises(IndexError):
                _ = grid[5]
            for angle, expected in [(-10, 0), (0.5, 1), (1.4, 1), (10, 4)]:
                self.assertEqual(grid.nearest_index(angle), expected)
            self.assertEqual(grid.get_slice(1.4), slice(1, 2))
            self.assertEqual(grid.get_slice(-10, n=1), slice(0, 2))
            self.assertEqual(grid.get_slice(10, n=1), slice(3, 5))
            assert_allclose(grid.get_slice([3, 1, 1], n=1), [0, 1, 2, 3, 4])
            self.assertEqual(grid.get_slice([]).dtype, np.int64)
            self.assertEqual(grid.get_slice([]).size, 0)
            self.assertEqual(grid.get_slice(1.1, 1.9), slice(2, 2))
            self.assertEqual(grid.get_slice(1, 3), slice(1, 4))

    def test_angular_nearest_and_extrapolation(self):
        grid = BeamGrid.from_range(0, np.pi, 5, GridScale.COS)
        # 35度は角度差では60度に近いが、COS座標の丸めでは0度になる。
        angle = np.deg2rad(35)
        self.assertEqual(grid.nearest_index(angle), 1)
        self.assertLess(grid.index_at(angle), 0.5)
        self.assertEqual(grid[-1], grid.stop)
        self.assertLess(grid.angle_at(-1), grid.start)
        single = BeamGrid.from_array([2])
        self.assertEqual(single.nearest_index(100), 0)
        self.assertEqual(single.get_slice(100, n=3), slice(0, 1))

    def test_reusable_beam_indices(self):
        grid = BeamGrid(0, 1, 5)
        selected = grid.beam_indices(slice(None, None, -2))
        self.assertIsInstance(selected, range)
        self.assertEqual(list(selected), [4, 2, 0])
        self.assertEqual(list(selected), [4, 2, 0])
        source = np.array([-1, 2, 2])
        selected = grid.beam_indices(source)
        assert_allclose(selected, [4, 2, 2])
        selected[0] = 0
        self.assertEqual(source[0], -1)
        self.assertEqual(grid.beam_indices([]).dtype, np.int64)
        for values in [[5], [-6], np.array([2**64 - 1], dtype=np.uint64)]:
            with self.assertRaises(IndexError):
                grid.beam_indices(values)
        for values in [[1.5], [True]]:
            with self.assertRaises(TypeError):
                grid.beam_indices(values)
        with self.assertRaises(ValueError):
            grid.beam_indices([[1]])

    def test_selection_validation(self):
        grid = BeamGrid(0, 1, 5)
        for value in [np.nan, np.inf, [1, 2]]:
            with self.assertRaises(ValueError):
                grid.nearest_index(value)
        for value in [np.nan, [0, np.inf], [[1]]]:
            with self.assertRaises(ValueError):
                grid.get_slice(value)
        for n in [-1, True, 1.5]:
            with self.assertRaises(ValueError):
                grid.get_slice(1, n=n)
        with self.assertRaises(ValueError):
            grid.get_slice(0, 2, n=0)
        with self.assertRaises(ValueError):
            grid.get_slice([0], 2)

    def test_ranges_and_round_trips(self):
        # 半周、全周、SIN/COSの折り返し点、角度の周期境界を検証する。
        for scale in GridScale:
            for bounds in [(-90, 90), (0, 180), (0, 360), (-180, 180),
                           (60, 120), (150, 210), (170, 190), (350, 370)]:
                with self.subTest(scale=scale, bounds=bounds):
                    start, stop = np.deg2rad(bounds)
                    grid = BeamGrid.from_range(start, stop, 17, scale)
                    self.assertGreater(grid.step, 0)
                    self.assertTrue(np.all(np.diff(grid.angles) > 0))
                    assert_allclose(grid.angles[[0, -1]], [start, stop], atol=1e-12)
                    assert_allclose(grid.index_at(grid.angles), np.arange(17), atol=1e-12)
                    indices = np.array([-0.5, 0, 2.25, 8, 16, 16.5])
                    assert_allclose(grid.index_at(grid.angle_at(indices)), indices, atol=1e-12)
                    assert_allclose(grid.cos, np.cos(grid.angles), atol=1e-12)
                    assert_allclose(grid.sin, np.sin(grid.angles), atol=1e-12)
                    self.assertEqual(grid.get_slice(start, stop), slice(0, 17))
                    self.assertEqual(grid.get_slice(grid.angles[3], grid.angles[12]), slice(3, 13))
                    self.assertEqual(grid.get_slice(start - 1, stop + 1), slice(0, 17))

    def test_known_full_circle(self):
        grid = BeamGrid.from_range(0, 2 * np.pi, 9, GridScale.COS)
        assert_allclose(np.rad2deg(grid.angles), [0, 60, 90, 120, 180, 240, 270, 300, 360])
        self.assertEqual(grid.step, 0.5)
        grid = BeamGrid.from_range(-np.pi / 2, np.pi / 2, 5, GridScale.SIN)
        assert_allclose(np.rad2deg(grid.angles), [-90, -30, 0, 30, 90], atol=1e-12)

    def test_explicit(self):
        values = np.deg2rad([-15, -5, 0, 5, 15])
        grid = BeamGrid.from_array(values)
        self.assertIsNone(grid.step)
        self.assertEqual(grid.scale, GridScale.ANGLE)
        assert_allclose(grid.angles, values)
        assert_allclose(grid.angle_at([0, 2, 4]), values[[0, 2, 4]])
        self.assertEqual(grid.get_slice(values[1], values[3]), slice(1, 4))
        with self.assertRaises(ValueError):
            grid.index_at(0)
        for index in [-1, 5, 1.5]:
            with self.assertRaises(ValueError):
                grid.angle_at(index)
        values[0] = -10
        self.assertAlmostEqual(grid.start, np.deg2rad(-15))
        self.assertEqual(BeamGrid.from_array([0]).angle_at(0), 0)

    def test_public_api(self):
        grid = BeamGrid.from_range(0, np.pi, 5, GridScale.COS)
        for name in ['coordinates', 'to_coordinate', 'to_angle', 'to_index', 'from_index', 'u0', 'du']:
            self.assertFalse(hasattr(grid, name), name)
        for scale in GridScale:
            for name in ['to_coordinate', 'to_angle', 'offset']:
                self.assertFalse(hasattr(scale, name), name)
        # 直接生成する場合も、COSスケールを含めて開始点を角度で指定する。
        direct = BeamGrid(start=0, step=0.5, nbeam=5, scale=GridScale.COS)
        assert_allclose(direct.angles, grid.angles)

    def test_validation(self):
        for step in [0, -1, np.inf, np.nan, None]:
            with self.assertRaises(ValueError):
                BeamGrid(0, step, 3)
        for values in [[], [1, 0], [0, 0], [np.nan], [[0, 1]]]:
            with self.assertRaises(ValueError):
                BeamGrid.from_array(values)
        for start, stop in [(1, 0), (0, 0), (0, np.inf)]:
            with self.assertRaises(ValueError):
                BeamGrid.from_range(start, stop, 5)


if __name__ == '__main__':
    unittest.main()

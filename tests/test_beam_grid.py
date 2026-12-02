"""角度格子の回帰テスト（unittestの自動検出で実行）。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from utils.beam_grid import BeamGrid, GridScale


class BeamGridTests(unittest.TestCase):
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

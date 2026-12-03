"""周波数格子の端点、FFT 対応、選択規則を検証。"""
import unittest
from dataclasses import FrozenInstanceError

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from utils import FrequencyGrid


class FrequencyGridTests(unittest.TestCase):
    def test_fft_axes_even_odd_and_single(self):
        for n in (1, 7, 8, 800):
            g = FrequencyGrid(8000, 8000 / n)
            self.assertEqual((g.nfft, g.nbin), (n, n + 1))
            assert_array_equal(g.indices, np.arange(n + 1))
            assert_allclose(g.frequencies[g.half_slice], np.fft.rfftfreq(n, 1 / g.fs))
            assert_allclose(g.frequencies[g.fft_slice], np.arange(n) * g.dF)
            assert_allclose(g.full, np.arange(n) * g.dF)
            self.assertEqual(len(g.full), g.nfft)
            self.assertLess(g.full[-1], g.fs)
            assert_array_equal(g.full, g[g.full_slice])
            assert_allclose(g.half, np.fft.rfftfreq(n, 1 / g.fs))
            self.assertFalse(hasattr(g, "fft"))
            self.assertEqual(g.get_slice(0, g.fs), slice(0, g.nbin))
            self.assertEqual(g.get_slice(0, g.fs / 2), g.half_slice)

    def test_nearest_and_neighborhood(self):
        g = FrequencyGrid(100, 10)
        for f, i in [(-100, 0), (0, 0), (14.9, 1), (15, 2), (100, 10), (200, 10)]:
            self.assertEqual(g.nearest_index(f), i)
            self.assertEqual(g.nearest_slice(f), slice(i, i + 1))
            self.assertEqual(g.around_slice(f, 0), g.nearest_slice(f))
        self.assertEqual(g.around_slice(50, 2), slice(3, 8))
        self.assertEqual(g.around_slice(0, 2), slice(0, 3))
        self.assertEqual(g.around_slice(100, 2), slice(8, 11))
        self.assertEqual(g.around_slice(50, 100), slice(0, g.nbin))

    def test_ranges_and_float_endpoints(self):
        g = FrequencyGrid(1, 0.1)
        for bounds, expected in [((0.3, 0.6), [3, 4, 5, 6]),
                                 ((0.31, 0.59), [4, 5]),
                                 ((0.31, 0.39), []), ((0.3, 0.3), [3]),
                                 ((-2, -1), []), ((2, 3), []),
                                 ((-1, 2), list(range(11)))]:
            assert_array_equal(g.indices[g.get_slice(*bounds)], expected)

    def test_invalid_inputs(self):
        for fs, df in [(0, 1), (-1, 1), (1, 0), (1, -1),
                       (np.inf, 1), (1, np.nan), (10, 3), (1, 2)]:
            with self.assertRaises(ValueError):
                FrequencyGrid(fs, df)
        g = FrequencyGrid(100, 10)
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                g.nearest_slice(value)
            with self.assertRaises(ValueError):
                g.get_slice(0, value)
        for n in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                g.around_slice(50, n)
        with self.assertRaises(ValueError):
            g.get_slice(20, 10)

    def test_readonly_settings_and_independent_arrays(self):
        g = FrequencyGrid(100, 10)
        with self.assertRaises(FrozenInstanceError):
            g.fs = 200
        g.frequencies[:] = -1
        g.indices[:] = -1
        self.assertEqual(g.frequencies[-1], 100)
        self.assertEqual(g.indices[-1], 10)

    def test_unified_scalar_selection(self):
        g = FrequencyGrid(8000, 10)
        self.assertEqual(g.get_slice(1003), slice(100, 101))
        self.assertEqual(g.get_slice(1003, n=0), slice(100, 101))
        self.assertEqual(g.get_slice(1003, n=2), slice(98, 103))
        self.assertEqual(g.get_slice(np.array(1003), n=2), slice(98, 103))

    def test_array_union_and_numpy_selection(self):
        g = FrequencyGrid(8000, 10)
        selected = g.get_slice([2000, 1020, 1003, 1003], n=1)
        expected = [99, 100, 101, 102, 103, 199, 200, 201]
        assert_array_equal(selected, expected)
        spectrum = np.stack([g.indices, g.indices * 2])
        assert_array_equal(spectrum[..., selected], np.array([expected, np.array(expected) * 2]))
        assert_array_equal(g.get_slice([1020, 1003, 1003]), [100, 102])
        assert_array_equal(g.get_slice([-10, 9000], n=1), [0, 1, 799, 800])
        assert_array_equal(g.get_slice([1003], n=1000), g.indices)
        empty = g.get_slice([])
        self.assertEqual(empty.dtype, np.int64)
        self.assertEqual(empty.shape, (0,))

    def test_invalid_unified_selection(self):
        g = FrequencyGrid(100, 10)
        for start, kwargs in [([[10, 20]], {}), ([10, np.nan], {}),
                              ([10, np.inf], {}), ([10], {"stop": 20}),
                              (10, {"stop": 20, "n": 0}),
                              ([], {"n": -1}), (10, {"n": True}),
                              ([10], {"n": 1.5})]:
            with self.subTest(start=start, kwargs=kwargs), self.assertRaises(ValueError):
                g.get_slice(start, **kwargs)

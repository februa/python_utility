"""周波数格子の端点、FFT 対応、選択規則を検証。"""
import unittest
from dataclasses import FrozenInstanceError

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from utils.grid import FrequencyGrid


class FrequencyGridTests(unittest.TestCase):
    def test_fft_axes_even_odd_and_single(self):
        for n in (1, 7, 8, 800):
            g = FrequencyGrid(8000, 8000 / n)
            self.assertEqual((g.nfft, g.nbin), (n, n + 1))
            assert_array_equal(g.indices, np.arange(n + 1))
            assert_allclose(g.frequencies[g.frequencies_half_slice], np.fft.rfftfreq(n, 1 / g.fs))
            assert_allclose(g.frequencies[g.frequencies_full_slice], np.arange(n) * g.dF)
            assert_allclose(g.frequencies_full, np.arange(n) * g.dF)
            self.assertEqual(len(g.frequencies_full), g.nfft)
            self.assertLess(g.frequencies_full[-1], g.fs)
            assert_array_equal(g.frequencies_full, g[g.frequencies_full_slice])
            assert_allclose(g.frequencies_half, np.fft.rfftfreq(n, 1 / g.fs))
            self.assertFalse(hasattr(g, "fft"))
            self.assertEqual(g.get_slice(0, g.fs), slice(0, g.nbin))
            self.assertEqual(g.get_slice(0, g.fs / 2), g.frequencies_half_slice)

    def test_nearest_and_neighborhood(self):
        g = FrequencyGrid(100, 10)
        for f, i in [(-100, 0), (0, 0), (14.9, 1), (15, 2), (100, 10), (200, 10)]:
            self.assertEqual(g.nearest_index(f), i)
            self.assertEqual(g.get_slice(f), slice(i, i + 1))
            self.assertEqual(g.get_slice(f, n=0), g.get_slice(f))
        self.assertEqual(g.get_slice(50, n=2), slice(3, 8))
        self.assertEqual(g.get_slice(0, n=2), slice(0, 3))
        self.assertEqual(g.get_slice(100, n=2), slice(8, 11))
        self.assertEqual(g.get_slice(50, n=100), slice(0, g.nbin))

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
                g.get_slice(value)
            with self.assertRaises(ValueError):
                g.get_slice(0, value)
        for n in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                g.get_slice(50, n=n)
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

    def test_signal_bins_mixed_time_varying_and_processing(self):
        from utils.signal import InputSignals, narrowband, broadband, linear, isotropic_noise
        g = FrequencyGrid(100, 10)
        inputs = InputSignals(
            [narrowband(linear(10, 10), SL=0), broadband(29, 41, SL=0)],
            [isotropic_noise(0, 50, NL=0)])
        assert_array_equal(g.signal_bins(inputs, t=0), [1, 3, 4])
        assert_array_equal(g.signal_bins(inputs, t=1, n=1), [1, 2, 3, 4, 5])
        x = np.arange(20).reshape(2, 10)
        spectrum = np.fft.rfft(x)
        bins = g.signal_bins(inputs, t=1)
        selected = spectrum[..., bins]
        self.assertEqual(selected.shape, (2, 3))
        output = np.zeros_like(spectrum)
        output[..., bins] = selected
        assert_allclose(output[..., bins], spectrum[..., bins])

    def test_signal_bins_domains_and_empty_bands(self):
        from utils.signal import narrowband, broadband
        g = FrequencyGrid(100, 10)
        signals = [narrowband(f, SL=0) for f in (0, 50, 60, 100, 110)]
        assert_array_equal(g.signal_bins(signals, n=1), [0, 1, 4, 5])
        assert_array_equal(g.signal_bins(signals, domain='full'), [0, 5, 6])
        assert_array_equal(g.signal_bins(broadband(11, 19, SL=0), n=2), [])
        assert_array_equal(g.signal_bins(broadband(40, 80, SL=0), n=1), [3, 4, 5])
        assert_array_equal(g.signal_bins([], n=1), [])
        odd = FrequencyGrid(90, 10)
        assert_array_equal(odd.signal_bins(narrowband(45, SL=0)), [4])
        assert_array_equal(g.signal_bins(narrowband(99, SL=0), domain='full'), [9])
        for kwargs in ({'n': True}, {'n': -1}, {'domain': 'bad'}, {'t': np.nan}):
            with self.assertRaises(ValueError):
                g.signal_bins([], **kwargs)
        with self.assertRaises(TypeError):
            g.signal_bins([object()])

    def test_bin_indices_slices(self):
        g = FrequencyGrid(100, 10)
        for selection in (slice(None), slice(3, 20), slice(None, None, -1),
                          slice(-4, -1, 2), slice(4, 2)):
            indices = g.bin_indices(selection)
            self.assertIsInstance(indices, range)
            self.assertEqual(list(indices), list(range(g.nbin))[selection])
            self.assertEqual(list(indices), list(range(g.nbin))[selection])
        self.assertEqual(list(g.bin_indices(g.frequencies_full_slice)), list(range(g.nfft)))
        self.assertEqual(list(g.bin_indices(g.frequencies_half_slice)), list(range(g.nbin_half)))
        self.assertEqual(list(g.bin_indices(g.get_slice(30, n=1))), [2, 3, 4])
        self.assertEqual(list(g.bin_indices(g.get_slice(80, 100))), [8, 9, 10])
        self.assertEqual(list(g.bin_indices(g.get_slice([80, 100]))), [8, 10])
        assert_array_equal(g[list(g.bin_indices(slice(None)))], g.frequencies)

    def test_bin_indices_arrays_and_validation(self):
        from utils.signal import narrowband
        g = FrequencyGrid(100, 10)
        bins = g.signal_bins([narrowband(20, SL=0), narrowband(40, SL=0)])
        self.assertEqual(list(g.bin_indices(bins)), [2, 4])
        values = np.array([4, -1, 2, 2])
        indices = g.bin_indices(values)
        values[:] = 0
        self.assertIsInstance(indices, np.ndarray)
        self.assertEqual(indices.dtype, np.int64)
        self.assertEqual(list(indices), [4, 10, 2, 2])
        self.assertEqual(list(indices), [4, 10, 2, 2])
        self.assertEqual(list(g.bin_indices([])), [])
        self.assertEqual(list(g.bin_indices(np.array([5], dtype=np.uint64))), [5])
        for values in ([11], [-12], np.array([2**64-1], dtype=np.uint64)):
            with self.assertRaises(IndexError):
                g.bin_indices(values)
        for values in ([1.0], [True]):
            with self.assertRaises(TypeError):
                g.bin_indices(values)
        for values in (1, [[1]]):
            with self.assertRaises(ValueError):
                g.bin_indices(values)
        with self.assertRaises(ValueError):
            g.bin_indices(slice(None, None, 0))


class FrequencyGridOverlapTests(unittest.TestCase):
    def test_hop_size(self):
        for overlap, expected in [(0, 800), (0.25, 600), (0.5, 400), (0.75, 200)]:
            grid = FrequencyGrid(8000, 10, overlap=overlap)
            self.assertEqual(grid.hop_size, expected)
            self.assertEqual(grid.overlap, overlap)
            assert_array_equal(grid.frequencies_full, FrequencyGrid(8000, 10).frequencies_full)
        self.assertEqual(FrequencyGrid(8000, 10).hop_size, 800)
        self.assertEqual(FrequencyGrid(7, 1, overlap=0.5).hop_size, 4)
        self.assertEqual(FrequencyGrid(8, 1, overlap=0.99).hop_size, 1)
        self.assertEqual(FrequencyGrid(1, 1, overlap=0.5).hop_size, 1)

    def test_invalid_overlap_and_readonly_hop(self):
        for overlap in (-0.1, 1, 1.1, np.nan, np.inf, -np.inf, True, [0.5]):
            with self.subTest(overlap=overlap), self.assertRaises(ValueError):
                FrequencyGrid(8000, 10, overlap=overlap)
        grid = FrequencyGrid(8000, 10, overlap=0.5)
        with self.assertRaises((FrozenInstanceError, AttributeError, TypeError)):
            grid.hop_size = 200

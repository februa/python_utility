"""FFT の巡回畳み込み除去と、分割位置に依存しない FIR 出力を検証。"""
import unittest

import numpy as np

from utils.filter import OverlapSaveFilter


class TestOverlapSaveFilter(unittest.TestCase):
    def test_matches_full_convolution(self):
        rng = np.random.default_rng(12)
        for complex_input, complex_filter in [(False, False), (True, False),
                                               (False, True), (True, True)]:
            x = rng.normal(size=53)
            h = rng.normal(size=9)
            if complex_input:
                x = x + 1j * rng.normal(size=x.shape)
            if complex_filter:
                h = h + 1j * rng.normal(size=h.shape)
            for fft_size in (9, 15, 32, None):
                for lengths in ([53], [1] * 53, [2, 7, 1, 19, 24]):
                    f = OverlapSaveFilter(h, fft_size=fft_size)
                    outputs = []
                    start = 0
                    for size in lengths:
                        outputs.append(f.process(x[start:start + size]))
                        start += size
                    outputs.append(f.process(np.zeros(len(h) - 1, dtype=x.dtype)))
                    np.testing.assert_allclose(np.concatenate(outputs), np.convolve(x, h),
                                               atol=1e-12)

    def test_channels_axes_and_reset(self):
        x = np.arange(42.).reshape(2, 7, 3)
        h = [0.25, 0.5, 0.25]
        for axis in (0, 1, 2, -1):
            f = OverlapSaveFilter(h, axis=axis, fft_size=4)
            expected = np.apply_along_axis(lambda v: np.convolve(v, h)[:len(v)], axis, x)
            np.testing.assert_allclose(f.process(x), expected, atol=1e-12)
            f.reset()
            np.testing.assert_allclose(f.process(x), expected, atol=1e-12)

    def test_empty_invalid_and_ownership(self):
        h = np.array([1., 2., 3.])
        f = OverlapSaveFilter(h)
        h[:] = 99
        f.coefficients[:] = 88
        self.assertEqual(f.process([]).size, 0)
        x = np.array([1., 2.])
        y = f.process(x)
        x[:] = 99
        y[:] = 88
        for bad in ([[3.]], [3j], [np.nan], [np.inf], 3):
            with self.assertRaises(ValueError):
                f.process(bad)
        with self.assertRaises(TypeError):
            f.process(['3'])
        self.assertEqual(f.process([]).size, 0)
        np.testing.assert_allclose(f.process([3]), [10], atol=1e-12)
        f.reset()
        np.testing.assert_allclose(f.process([1j]), [1j], atol=1e-12)

    def test_single_tap_and_validation(self):
        f = OverlapSaveFilter([2])
        np.testing.assert_allclose(f.process([1, 2, 3]), [2, 4, 6])
        self.assertEqual(f.block_size, 1)
        for h in ([], [[1]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                OverlapSaveFilter(h)
        with self.assertRaises(TypeError):
            OverlapSaveFilter(['1'])
        for size in (0, 2):
            with self.assertRaises(ValueError):
                OverlapSaveFilter([1, 2, 3], fft_size=size)
        for size in (True, 4.5):
            with self.assertRaises(TypeError):
                OverlapSaveFilter([1], fft_size=size)


if __name__ == '__main__':
    unittest.main()

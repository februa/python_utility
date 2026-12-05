"""履歴の所有権と、分割畳み込みの連続性を検証する。"""
import unittest

import numpy as np

from utils.buffer import HistoryBuffer


class TestHistoryBuffer(unittest.TestCase):
    def test_convolution_independent_of_partition(self):
        x = np.arange(17) + 1j * np.arange(17)[::-1]
        h = np.array([1, -2j, 3, 4, -5, 6])
        expected = np.convolve(x, h)[:len(x)]
        for lengths in ([[i, len(x) - i] for i in range(1, len(x))]
                        + [[1] * len(x)]):
            history = HistoryBuffer(len(h) - 1)
            outputs = []
            offset = 0
            for length in lengths:
                outputs.append(np.convolve(history.process(x[offset:offset + length]), h, 'valid'))
                offset += length
            np.testing.assert_allclose(np.concatenate(outputs), expected)

    def test_axes_and_ownership(self):
        for axis in (0, 1, -1):
            b = HistoryBuffer(3, axis=axis)
            x = np.arange(4).reshape(2, 2)
            original = x.copy()
            first = b.process(x)
            x[:] = 99
            first[:] = 88
            actual = b.process(original)
            expected = np.concatenate((np.zeros((1, 2), dtype=int), original, original), axis=0) if axis == 0 else np.concatenate((np.zeros((2, 1), dtype=int), original, original), axis=1)
            np.testing.assert_array_equal(actual, expected)

    def test_empty_reset_and_zero_history(self):
        b = HistoryBuffer(2)
        np.testing.assert_array_equal(b.process([]), [0, 0])
        np.testing.assert_array_equal(b.process([1]), [0, 0, 1])
        empty = b.process(np.array([], dtype=int))
        np.testing.assert_array_equal(empty, [0, 1])
        empty[:] = 99
        np.testing.assert_array_equal(b.process([2]), [0, 1, 2])
        b.reset()
        np.testing.assert_array_equal(b.process([3.0]), [0, 0, 3])
        b = HistoryBuffer(0)
        for x in ([1, 2], [3]):
            np.testing.assert_array_equal(b.process(x), x)

    def test_invalid_input_preserves_history(self):
        b = HistoryBuffer(2)
        b.process([1, 2])
        for x in ([3.0], [[3]], np.array(3)):
            with self.assertRaises(ValueError):
                b.process(x)
        with self.assertRaises(TypeError):
            b.process(np.array([object()], dtype=object))
        np.testing.assert_array_equal(b.process([3]), [1, 2, 3])
        with self.assertRaises(ValueError):
            HistoryBuffer(-1)
        for value in (True, 1.5):
            with self.assertRaises(TypeError):
                HistoryBuffer(value)
        with self.assertRaises(ValueError):
            HistoryBuffer(2, axis=2).process([1])


if __name__ == '__main__':
    unittest.main()

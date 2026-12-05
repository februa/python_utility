"""分割位置・所有権・系列境界に対する Buffer の契約を検証する。"""
import unittest

import numpy as np

from utils.buffer import Buffer


class TestBuffer(unittest.TestCase):
    def test_chunk_independence(self):
        # overlap / 非重複 / 隙間を、全ての二分割位置と一要素入力で比較する。
        x = np.arange(42).reshape(3, 14)
        for axis in (0, 1, -1):
            data = x.T if axis == 0 else x
            for hop in (1, 4, 7, 20):
                expected = [x[:, i:i + 4] for i in range(0, 11, hop)]
                partitions = [[i, 14 - i] for i in range(15)] + [[1] * 14]
                for parts in partitions:
                    b = Buffer(4, hop, axis)
                    outputs = []
                    offset = 0
                    for length in parts:
                        chunk = data[offset:offset + length] if axis == 0 else data[:, offset:offset + length]
                        outputs.extend(b.push(chunk))
                        offset += length
                    self.assertEqual(len(outputs), len(expected))
                    for actual, want in zip(outputs, expected):
                        np.testing.assert_array_equal(actual, want.T if axis == 0 else want)

    def test_ownership(self):
        b = Buffer(4, 2)
        x = np.arange(3)
        b.push(x)
        x[:] = 99
        outputs = b.push(np.arange(3, 6))
        outputs[0][:] = 88
        np.testing.assert_array_equal(outputs[1], [2, 3, 4, 5])
        np.testing.assert_array_equal(b.flush()[0], [4, 5, 0, 0])

    def test_flush_reset(self):
        b = Buffer(4)
        self.assertEqual(b.push([]), [])
        b.push([1, 2])
        self.assertEqual(b.pending, 2)
        np.testing.assert_array_equal(b.flush(fill_value=-1)[0], [1, 2, -1, -1])
        self.assertEqual(b.flush(), [])
        b.push(np.ones((2, 3), dtype=complex))
        self.assertEqual(b.flush(pad=False), [])
        b.push([1])
        b.reset()
        self.assertEqual(b.pending, 0)

    def test_failed_input_preserves_state(self):
        b = Buffer(4)
        b.push(np.ones((2, 2), dtype=np.int64))
        for invalid in (np.ones((3, 2), dtype=np.int64), np.ones((2, 2)), np.array(1)):
            with self.assertRaises(ValueError):
                b.push(invalid)
            self.assertEqual(b.pending, 2)
        result = b.process(np.full((2, 2), 2, dtype=np.int64))
        np.testing.assert_array_equal(result[0], [[1, 1, 2, 2]] * 2)

    def test_validation(self):
        for size in (0, -1):
            with self.assertRaises(ValueError):
                Buffer(size)
        for size in (True, 2.5):
            with self.assertRaises(TypeError):
                Buffer(size)
        with self.assertRaises(TypeError):
            Buffer(2).push(np.array([object()], dtype=object))
        with self.assertRaises(ValueError):
            Buffer(2, axis=2).push([1, 2])

    def test_gap_flush_and_reset(self):
        b = Buffer(2, 7)
        np.testing.assert_array_equal(b.push([0, 1])[0], [0, 1])
        self.assertEqual(b.push([2, 3]), [])
        self.assertEqual(b.flush(), [])
        np.testing.assert_array_equal(b.push([8, 9])[0], [8, 9])


if __name__ == "__main__":
    unittest.main()

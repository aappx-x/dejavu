import unittest

import numpy as np

from dejavu.dtw import dtw, position_distance


class DTWTests(unittest.TestCase):
    def test_identical(self):
        values = [[1, 2], [3, 4], [5, 6]]
        self.assertEqual(dtw(values, values, return_path=True),
                         (0.0, [(0, 0), (1, 1), (2, 2)]))

    def test_shifted(self):
        left = np.array([[0], [1], [2], [2]])
        right = np.array([[0], [0], [1], [2]])
        self.assertEqual(dtw(left, right), 0)
        self.assertGreater(position_distance(left, right), 0)
        self.assertGreater(dtw(left, right, radius=0), 0)

    def test_unequal_length_and_band(self):
        left, right = [[1], [2]], [[1], [1], [2], [2]]
        distance, path = dtw(left, right, radius=0, return_path=True)
        self.assertEqual(distance, 0)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (1, 3))
        self.assertTrue(all(abs(i - j) <= 2 for i, j in path))
        self.assertEqual(dtw(right, left, radius=0), distance)

    def test_invalid_inputs(self):
        for invalid in ([], [1, 2], [[1, 2]], [[float("nan")]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                dtw(invalid, [[1]])
        with self.assertRaises(ValueError):
            dtw([[1]], [[2]], radius=-1)

    def test_normalization(self):
        self.assertEqual(dtw([[0], [0]], [[2], [2], [2]]), 2)

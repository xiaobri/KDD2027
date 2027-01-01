import unittest

import numpy as np

from round7.data import compress
from round19.prepare import index, lookup
from round20.val_tgb import restore, verify


class TGBValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([
            [1, 0, 1], [2, 1, 2], [0, 2, 2], [2, 0, 2], [2, 1, 2], [1, 2, 3], [1, 0, 4],
        ], np.int32)
        self.rows, self.mult = compress(self.events, 1, 6)
        self.ids = np.array([[2, 0], [0, 2], [1, 2], [2, 1]], np.int32)

    def test_recover_original_order_and_repeats(self) -> None:
        actual = restore(self.events, 1, 6, self.rows, self.mult, self.ids)
        np.testing.assert_array_equal(actual, [[1, 2], [2, 0], [0, 2], [1, 2], [2, 1]])
        self.assertEqual(actual.dtype, np.int32)
        self.assertTrue(actual.flags.c_contiguous)

    def test_reject_reordered_or_misaligned_cache(self) -> None:
        for row, count, ids in ((self.rows[::-1], self.mult, self.ids),
                                (self.rows, self.mult[::-1], self.ids),
                                (self.rows, self.mult, self.ids[:, ::-1])):
            with self.assertRaises(ValueError):
                restore(self.events, 1, 6, row, count, ids)

    def test_strict_cursors_for_all_candidates(self) -> None:
        data = index(self.events)
        rows = np.arange(1, 6, dtype=np.int64)
        ids = restore(self.events, 1, 6, self.rows, self.mult, self.ids)
        end = lookup(data, rows, ids)
        verify(data, rows, ids, end)
        np.testing.assert_array_equal(end[0], end[3])
        for i, row in enumerate(rows):
            for j, node in enumerate([self.events[row, 0], *ids[i]]):
                earlier = self.events[self.events[:, 2] < self.events[row, 2], :2]
                self.assertEqual(end[i, j], data[2][node] + np.count_nonzero(earlier == node))
        for i, j, delta in ((0, 0, 1), (4, 2, -1)):
            wrong = end.copy()
            wrong[i, j] += delta
            with self.assertRaises(ValueError):
                verify(data, rows, ids, wrong)


if __name__ == "__main__":
    unittest.main()

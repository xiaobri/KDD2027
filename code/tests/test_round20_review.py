"""The two eligibility groups must exactly recover paired reciprocal-rank changes."""
import unittest

import numpy as np

from round20.review import decomposition


class ReviewTests(unittest.TestCase):
    def test_ties_and_event_weights(self) -> None:
        new = np.array([3.5, 2., 1.])
        old = np.array([2., 3., 1.])
        h, n = decomposition(new, old, np.array([.5, 1., 0.]), np.array([1., 1., 0.]),
                             np.array([2, 1, 5]))
        self.assertAlmostEqual(h, 1/7/8)
        self.assertAlmostEqual(n, (-4/7+1/6)/8)
        self.assertAlmostEqual(h+n, (2*(1/3.5-1/2)+1/2-1/3)/8)

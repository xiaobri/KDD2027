from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round19.data import Data
from round20.config import settings
from round20.dygformer import DyGFormer
from round20.pairs import slate
from round20.replay import OUT, compare, export, plans, predict


class Round20ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hist = Data.__new__(Data)
        self.hist.offset = torch.arange(0, 49, 8, dtype=torch.int32)
        self.hist.neighbor = torch.arange(48, dtype=torch.int32) % 6
        self.hist.when = torch.arange(48) % 8
        self.hist.scale = 1
        src = torch.tensor([0, 1, 1, 2, 1, 0, 1], dtype=torch.int32)
        dst = torch.tensor([[3, 4, 5]] * 7, dtype=torch.int32)
        # The maxima for the first two logical batches are both on unsampled rows.
        sizes = torch.tensor([[1, 1, 1, 1], [5, 1, 8, 1], [1, 2, 0, 2],
                              [4, 1, 2, 2], [0, 1, 0, 1], [1, 0, 0, 0],
                              [0, 1, 0, 1]], dtype=torch.int32)
        end = self.hist.offset[torch.column_stack((src, dst))] + sizes
        self.panel = src, torch.full((7,), 9), dst, end
        self.ix = np.array([0, 2, 5, 6])

    @torch.inference_mode()
    def test_sampled_scores_preserve_full_batch_padding(self) -> None:
        torch.manual_seed(518)
        for name, shapes in (("UCI", [(6, 9), (5, 3), (1, 2)]),
                             ("GoogleLocal", [(10, 10), (6, 6), (2, 2)])):
            with self.subTest(graph=name):
                net = DyGFormer(name).eval()
                cfg = dict(settings(name, "dygformer"), batch=3)
                groups = plans(self.hist, self.panel, self.ix, cfg)
                self.assertEqual(groups, dict(zip(shapes, ([0, 1], [2], [3]), strict=True)))
                expected = slate(net, self.hist, self.panel, cfg, joint=True)[self.ix]
                part = tuple(x[self.ix] for x in self.panel)
                actual = predict(net, self.hist, part, groups)
                np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6, rtol=1e-5)

    def test_compare_handles_ties_and_preserves_sign(self) -> None:
        values = compare(np.array([[2., 2., 1.], [0., 1., 1.]]), np.array([2, 6], np.uint8))
        self.assertEqual(values["lists"], 2)
        self.assertEqual(values["positions"], 8)
        self.assertEqual(values["mismatched"], 1)
        self.assertEqual(values["max_rank_diff"], .5)
        self.assertAlmostEqual(values["mean_delta"], 1 / 6)
        self.assertAlmostEqual(values["mean_abs_delta"], 1 / 6)
        with self.assertRaises(ValueError):
            compare(np.array([[1., np.inf]]), np.array([2], np.uint8))

    def test_partial_uses_only_completion_markers(self) -> None:
        done = OUT / "UCI" / "dygformer" / "done_2.json"
        with (patch.object(Path, "is_file", lambda path: path == done),
              patch.object(Path, "mkdir"), patch("round20.replay.check", return_value=[{}]) as check,
              patch("round20.replay.write_csv") as write):
            with self.assertRaises(ValueError):
                export()
            path = export(partial=True)
            self.assertEqual(path, OUT / "partial" / "replay.csv")
            check.assert_called_once_with("UCI", [("dygformer", 2)])
            write.assert_called_once_with(path, [{}])


if __name__ == "__main__":
    unittest.main()

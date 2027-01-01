from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round20.metrics import binary


class BinaryTests(unittest.TestCase):
    def check_reference(self, scores: torch.Tensor, batch: int) -> None:
        expected = []
        for part in scores.split(batch):
            pairs = part.cpu().double().numpy()
            pos, neg = pairs.T
            tp = (pos[None, :] >= pos[:, None]).sum(1)
            fp = (neg[None, :] >= pos[:, None]).sum(1)
            wins = (pos[:, None] > neg[None, :]).mean()
            ties = (pos[:, None] == neg[None, :]).mean()
            expected.append([(tp / (tp + fp)).mean(), wins + .5 * ties])
            if find_spec("sklearn"):
                from sklearn.metrics import average_precision_score, roc_auc_score

                labels = np.tile([1, 0], len(pairs))
                reference = [fn(labels, pairs.ravel()) for fn in
                             (average_precision_score, roc_auc_score)]
                np.testing.assert_allclose(expected[-1], reference, atol=1e-12, rtol=0)
        values = binary(scores, batch)
        np.testing.assert_allclose([values["ap"], values["auc"]], np.mean(expected, axis=0),
                                   atol=1e-12, rtol=0)

    def test_ties_multichunk_short_last_batch(self) -> None:
        scores = torch.randint(0, 4, (53, 2), generator=torch.Generator().manual_seed(42))
        with patch("round20.metrics.CHUNK", 14):
            for batch in (1, 7, 13, 26, 53, 200):
                self.check_reference(scores.float(), batch)
        self.assertEqual(binary(torch.zeros((9, 2)), 4), dict(ap=.5, auc=.5))

    def test_large_half_precision_scores(self) -> None:
        scores = torch.tensor([[1., 0.]], dtype=torch.float16).repeat(100_000, 1)
        self.assertEqual(binary(scores, 100_000), dict(ap=1., auc=1.))

    def test_invalid_inputs(self) -> None:
        for scores, batch in ((torch.empty(0, 2), 1), (torch.ones(2, 3), 2),
                              (torch.zeros(2, 2), 0), (torch.tensor([[float("nan"), 1.]]), 1)):
            with self.assertRaises(ValueError):
                binary(scores, batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_author_batch_sizes(self) -> None:
        values = torch.randint(0, 21, (1603, 2), generator=torch.Generator().manual_seed(16))
        for dtype in (torch.float32, torch.float16):
            for batch in (200, 400):
                self.check_reference(values.to("cuda", dtype), batch)


if __name__ == "__main__":
    unittest.main()

"""Test the ablation contracts, rank statistics, thresholds and native cache layout."""
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata
import torch

from round15 import correction
from round18 import METHODS, fit, rank, report, sensitivity


class Round18Tests(unittest.TestCase):
    def test_masks_match_declared_ablations(self) -> None:
        self.assertEqual(tuple(fit.FIELDS), METHODS[3:])
        self.assertEqual([len(fields) for fields in fit.FIELDS.values()],
                         [13, 15, 19, 19, 21, 23, 25, 25])
        for name, removed in (("no_flow", fit.F), ("no_margin", fit.M),
                              ("flow", fit.C), ("counts", fit.M + fit.F)):
            self.assertEqual(set(fit.FIELDS[name]), set(fit.FIELDS["full"]) - set(removed))
        self.assertEqual(set(fit.FIELDS["matched"]), set(fit.B + fit.C + fit.S))
        self.assertFalse(set(fit.S) & set(fit.M + fit.F))

    def test_percentile_is_invariant_to_order_and_counts_other_ties(self) -> None:
        a = torch.tensor([[2., 1., 2., 3.], [0., 0., 0., 0.]], dtype=torch.float64)
        expected = torch.tensor([[.5, 0., .5, 1.], [.5, .5, .5, .5]], dtype=a.dtype)
        torch.testing.assert_close(fit.percentile(a), expected)
        order = [3, 2, 0, 1]
        torch.testing.assert_close(fit.percentile(a[:, order]), expected[:, order])

    def test_thresholds_exclude_no_mass_and_use_calibration_only(self) -> None:
        a = np.array([[1., 1.], [2., 1.], [2., 0.], [0., 0.]])
        limits = fit.thresholds(a)
        self.assertEqual(limits, dict(q25=.25, q75=.75, cal_zero=1))
        np.testing.assert_array_equal(fit.bins(fit.gaps(a), limits), [0, 1, 2, 3])
        np.testing.assert_array_equal(fit.bins(np.array([.25, .75]), limits), [0, 2])
        with self.assertRaises(ValueError):
            fit.thresholds(np.ones((5, 2)))
        with self.assertRaises(ValueError):
            fit.gaps(np.array([[-1, 1]]))

    def test_matched_does_not_read_the_last_hop(self) -> None:
        p = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
        z = p.flip(-1)
        a = torch.zeros_like(p)
        history = torch.ones(1, 3, 3)

        def matrix(k: float) -> torch.Tensor:
            flow = torch.stack([p, k * p, k * p.square()], dim=-1)
            return fit.design(correction.panel(flow, z, a), history)

        x, y = matrix(.5), matrix(1.)
        for method in ("base", "counts", "matched"):
            torch.testing.assert_close(fit.features(x, method), fit.features(y, method))
        self.assertFalse(torch.equal(fit.features(x, "full"), fit.features(y, "full")))
        t = fit.features(x, "matched")[0, :, -6:]
        torch.testing.assert_close(t[:, 0], torch.tensor([0., .5, 1.], dtype=p.dtype))
        torch.testing.assert_close(t[:, 2], (p / p.sum() * z.softmax(1))[0])

    def check_rank(self, device: str) -> None:
        rng = np.random.default_rng(18)
        for width in (21, 101):
            shape = (15, width)
            p = rng.random(shape)
            p[:2] = 0
            p[2, :4] = 1
            flow = np.stack((p, p * .55, p**2 * .4), axis=2)
            age = rng.random(shape).astype(np.float32)
            history = rng.random((*shape, 3)).astype(np.float32)
            logits = rng.normal(size=shape).astype(np.float32)
            for x in (age, history, logits):
                x[0] = 1
            models = {k: dict(coef=dict(zip(names, rng.normal(size=len(names)))))
                      for k, names in fit.FIELDS.items()}
            rec = dict(fixed=.52, models=models)
            args = [torch.from_numpy(x).to(device) for x in (flow, logits, age, history)]
            out = rank.rank2(*args, rec["fixed"], rank.coefficients(rec, device)).cpu().numpy()
            rank.check_sample(flow, age, history, logits, rec, out)
            np.testing.assert_array_equal(out[0], np.full(len(METHODS), width+1))
            np.testing.assert_array_equal(out[:, 0], 2 * rankdata(-p, axis=1)[:, 0])
            rec["models"]["matched"]["coef"].pop("product")
            with self.assertRaises(ValueError):
                rank.coefficients(rec, device)

    @patch.object(sensitivity, "DRAWS", 100)
    def test_interaction_uses_identical_draws_for_both_bands(self) -> None:
        weights = np.array([1, 3, 5, 1, 3, 5])
        bands = np.array([0, 0, 0, 2, 2, 2], np.uint8)
        dates = np.array([0, 1, 2, 0, 1, 2])
        order = dates.argsort()
        panel = np.full((6, 5, 11), 4, np.uint8)
        panel[:3, :, -1] = 2
        panel[:, :, -2] = np.tile(np.arange(2, 17).reshape(3, 5), (2, 1))
        totals = report.totals(panel[order], weights[order], dates[order],
                               np.zeros(6, bool), bands[order], 21)
        point, draws, blocks = sensitivity.contrast("UCI", totals)
        self.assertEqual(blocks, 3)
        np.testing.assert_allclose(point, .5, atol=1e-14)
        np.testing.assert_allclose(draws, .5, atol=1e-14)

    def test_all_branches_match_independent_cpu_ranks(self) -> None:
        self.check_rank("cpu")

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1", "requires CUDA")
    def test_all_branches_match_gpu_ranks(self) -> None:
        self.check_rank("cuda")

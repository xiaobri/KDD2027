import unittest

import numpy as np
import torch
from torch import Tensor

from round10.model import EvidenceRanker
from round14.choices import choice_errors
from round14.count import CountRanker, count_code, metadata
from round14.evaluate import APPROX, ARMS, chunk
from round14.model import aggregate, pack, projected_pack, score
from round14.report import summary


class ReportTests(unittest.TestCase):
    def test_count_strict_improvements_in_the_metric_direction(self) -> None:
        data = {"a": np.array([[0.1], [0.4], [0.5], [0.7], [0.5]]),
                "b": np.full((5, 1), 0.5)}
        args = (data, np.ones(1), np.zeros(1), "Yelp", (("a", "b"),))
        error = summary(*args)["contrasts"]["a-b"]
        mrr = summary(*args, lower_is_better=False)["contrasts"]["a-b"]
        self.assertEqual(error["wins"], 2)
        self.assertEqual(mrr["wins"], 1)
        self.assertEqual(error["mean"], mrr["mean"])
        self.assertEqual(error["interval"], mrr["interval"])


def leave_one_out(points: Tensor) -> Tensor:
    """Directly recenter each remaining group, independently of the packing rule."""
    costs = []
    for j in range(len(points)):
        rest = torch.cat((points[:j], points[j+1:]))
        costs.append((rest - rest.mean(0)).square().sum())
    return torch.stack(costs)


class SplitTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(14)
        self.wide = EvidenceRanker("fixed").eval()
        torch.manual_seed(14)
        self.count = CountRanker().eval()
        self.x = torch.randn(2, 9, 128)
        self.x[..., 112:] = self.x[:, :1, 112:].clone()
        self.raw = torch.randint(256, (2, 9, 8, 16), dtype=torch.uint8)
        self.raw[..., 0] = 255
        self.raw[..., 1] = torch.tensor([8, 13, 17, 19, 22, 23, 25, 26])
        for m in range(9):
            self.raw[:, m, m:] = 0

    def test_exact_sum_and_48_byte_cache(self) -> None:
        self.raw[0, 8] = 255
        for cache in (pack(self.raw), pack(self.raw, recent=True),
                      projected_pack(self.raw, self.wide)):
            self.assertEqual(cache.kept.dtype, torch.uint8)
            self.assertEqual(cache.sums.dtype, torch.float16)
            self.assertEqual(cache.kept.nbytes + cache.sums.nbytes, 2 * 9 * 48)
            torch.testing.assert_close(cache.kept.float() + cache.sums.float(),
                                       self.raw.float().sum(-2), atol=0, rtol=0)

    def test_zero_singleton_and_pair_match_wide(self) -> None:
        p, x = self.raw[:, :3], self.x[:, :3]
        for cache in (pack(p), pack(p, recent=True), projected_pack(p, self.wide)):
            torch.testing.assert_close(cache.kept, p[..., 0, :])
            torch.testing.assert_close(aggregate(self.wide, cache), self.wide.aggregate(p))
            torch.testing.assert_close(score(self.wide, x, cache), self.wide(x, p))

    def test_uniform_and_minimum_exclude_padding(self) -> None:
        net = self.wide
        result = choice_errors(net, net.mix(self.x), self.raw)
        torch.testing.assert_close(result[:, 0], torch.zeros_like(result[:, 0]))
        wide = net(self.x, self.raw)
        for m in range(1, 9):
            errors = []
            for j in range(m):
                reordered = self.raw.clone()
                reordered[:, m, [0, j]] = self.raw[:, m, [j, 0]]
                trial = score(net, self.x, pack(reordered, recent=True))
                errors.append((trial - wide).abs()[:, m])
            values = torch.stack(errors, 1)
            expected = torch.stack((values[:, 0], values.mean(1), values.amin(1)), 1)
            torch.testing.assert_close(result[:, m], expected)

    def test_minimum_dispersion_in_both_spaces(self) -> None:
        net = self.wide
        projected = projected_pack(self.raw, net)
        split = pack(self.raw)
        for m in range(2, 9):
            for b in range(2):
                raw = self.raw[b, m, :m]
                z = raw.double() * net.units.double()
                hidden = z @ net.encoder[0].weight.detach().double().T
                for points, cache in ((z, split), (hidden, projected)):
                    costs = leave_one_out(points)
                    torch.testing.assert_close(cache.kept[b, m], raw[costs.argmin()])
                    full = (points - points.mean(0)).square().sum()
                    self.assertLessEqual(costs.min(), full * (m - 2) / (m - 1) + 1e-12)

    def test_projection_can_change_the_choice_and_ties_keep_newest(self) -> None:
        p = self.raw[0, 3].clone()
        p[:3, 1:] = 0
        p[:3, 1] = torch.tensor([10, 12, 14])
        torch.testing.assert_close(pack(p).kept, p[0])
        p[2, 2], p[0, 6] = 255, 60
        torch.testing.assert_close(pack(p).kept, p[2])
        with torch.no_grad():
            weight = self.wide.encoder[0].weight
            weight.zero_()
            torch.testing.assert_close(projected_pack(p, self.wide).kept, p[0])
            weight[0, 6] = 1
            torch.testing.assert_close(projected_pack(p, self.wide).kept, p[0])

    def test_extreme_distance_requires_wide_accumulation(self) -> None:
        p = torch.zeros(8, 16, dtype=torch.uint8)
        p[:, 0] = 255
        p[-1, 1:] = 255
        torch.testing.assert_close(pack(p).kept, p[-1])

    def test_quadratic_attains_bound_and_projection_tightens_it(self) -> None:
        raw = self.raw[0, 7, :7]
        z = raw.double() * self.wide.units.double()
        w1 = self.wide.encoder[0].weight.detach().double()
        w2 = self.wide.encoder[2].weight.detach().double()
        h = z @ w1.T
        costs = leave_one_out(h)
        j = costs.argmin()
        rest = torch.cat((h[:j], h[j+1:]))
        # The map z -> ||W1 z||^2 / 2 attains the bound for L=1.
        gap = (rest.square().sum() - len(rest)*rest.mean(0).square().sum()) / 2
        torch.testing.assert_close(gap, costs[j] / 2)
        isotropic = leave_one_out(z).min() * torch.linalg.matrix_norm(w1, 2).square()
        self.assertLessEqual(costs[j], isotropic)
        error = torch.nn.functional.silu(rest).sum(0) - len(rest)*torch.nn.functional.silu(rest.mean(0))
        self.assertLessEqual((w2 @ error).norm(), torch.linalg.matrix_norm(w2, 2)*costs[j]/4)

    def test_count_only_code_and_initialization(self) -> None:
        torch.testing.assert_close(self.count.state_dict(), self.wide.state_dict(), atol=0, rtol=0)
        code = count_code(self.raw)
        self.assertEqual(code.dtype, torch.uint8)
        for m in range(9):
            expected = [int(i <= m) for i in range(1, 9)] + [int(i == m) for i in range(1, 9)]
            self.assertEqual(code[0, m].tolist(), expected)
        torch.testing.assert_close(code[0], code[1])
        self.assertFalse(self.count.aggregate(code)[:, 0].any())
        meta = metadata("Yelp", 3, False)
        self.assertEqual((meta["updates"], meta["decay_after"]), (3072, 2304))

    def test_candidate_permutation_and_diagnostic_sums(self) -> None:
        p, x = self.raw, self.x
        order = torch.tensor([7, 4, 3, 0, 1, 8, 6, 2, 5])
        nets = [(self.wide, self.count)]
        logits, errors, info = chunk(x, p, nets, fused=False, audit=False)
        other, sums, reordered = chunk(x[:, order], p[:, order], nets, fused=False, audit=False)
        torch.testing.assert_close(other, logits[..., order])
        torch.testing.assert_close(sums, errors)
        torch.testing.assert_close(reordered[:, 3], torch.full_like(info[:, 3], 7))
        torch.testing.assert_close(info[:, [0, 2, 3, 4]], info.new_tensor([[6, 8, 0, 8]] * 2))
        for k, arm in enumerate(APPROX):
            gap = (logits[0, ARMS.index(arm)] - logits[0, ARMS.index("wide")]).abs()
            torch.testing.assert_close(errors[0, :, k, 0], gap.sum(1))
            torch.testing.assert_close(errors[0, :, k, 2], gap[:, 3:].sum(1))
        projected = score(self.wide, x, projected_pack(p, self.wide))
        permuted = score(self.wide, x[:, order], projected_pack(p[:, order], self.wide))
        torch.testing.assert_close(permuted, projected[:, order])

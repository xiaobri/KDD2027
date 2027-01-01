import unittest

import torch

from round19 import OUT
from round19.craft import Craft, config


class CraftConfigTests(unittest.TestCase):
    def test_paper_settings_distinguish_flights_and_tgbl_flight(self) -> None:
        self.assertEqual(config("Flights"), dict(length=90, hidden_dropout=.2, attn_dropout=.2,
                                                emb_dropout=.2, layers=1, batch=200, dim=64))
        self.assertEqual(config("flight")["dim"], 128)
        self.assertEqual(config("YouTube")["layers"], 2)
        self.assertEqual(config("Flickr")["batch"], 400)
        with self.assertRaises(ValueError):
            config("unknown")


@unittest.skipUnless((OUT / "sources/CRAFT/models/CRAFT.py").is_file(), "Requires pinned CRAFT")
class CraftTests(unittest.TestCase):
    def test_matches_official_predict_on_ties_empty_histories_and_missing_times(self) -> None:
        torch.manual_seed(19)
        now = torch.tensor([1000, 2_000_000_000, 0], dtype=torch.float64)
        last = torch.tensor([[999.999, 900, -100000, 999.999],
                             [0, 1_999_999_999, -100000, 50],
                             [-100000] * 4], dtype=torch.float64)
        elapsed = (now[:, None] - last).float().masked_fill(last < 0, -100000)
        dst = torch.tensor([[4, 2, 3, 4], [1, 2, 3, 4], [3, 2, 1, 4]], dtype=torch.int32)
        for repeat in (False, True):
            with self.subTest(repeat=repeat):
                net = Craft("YouTube", repeat, 4, "cpu").eval()
                history = torch.zeros(3, net.length, dtype=torch.int32)
                history[0, :3] = torch.tensor([4, 2, 4])
                history[1, :] = 1
                self.assertEqual(net.model.output_cat_repeat_times, repeat)
                pos, neg = net.model.predict(history.long(), history.count_nonzero(1),
                                             torch.zeros_like(history), now, dst.long(), last)
                scores = net(history, dst, elapsed)
                reference = torch.cat((pos[:, None], neg.reshape(3, -1)), dim=1)
                torch.testing.assert_close(scores, reference, rtol=0, atol=0)
                self.assertEqual(scores[0, 0], scores[0, 3])
                self.assertTrue(torch.isfinite(scores).all())

    def test_repeat_counts_and_gradients(self) -> None:
        torch.manual_seed(7)
        net = Craft("UCI", True, 5, "cpu")
        history = torch.zeros(1, net.length, dtype=torch.int32)
        history[0, :4] = torch.tensor([3, 1, 3, 3])
        dst = torch.tensor([[3, 2]], dtype=torch.int32)
        observed = []
        net.model.repeat_times_projection.register_forward_pre_hook(
            lambda _, args: observed.append(args[0]))
        logits = net(history, dst, torch.tensor([[2., -100000.]]))
        self.assertEqual(logits.shape, (1, 2))
        torch.testing.assert_close(observed[0], torch.tensor([[[3.], [0.]]]))
        net.model.loss_fct(logits[:, 0], logits[:, 1]).backward()
        grad = net.model.node_embedding.weight.grad
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(grad).all())
        torch.testing.assert_close(grad[0], torch.zeros_like(grad[0]))
        with self.assertRaises(ValueError):
            net(history[:, :-1], dst, torch.ones_like(dst, dtype=torch.float32))

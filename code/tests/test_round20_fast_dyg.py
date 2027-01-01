"""Numerical and CUDA graph parity of the optional Round 20 training path."""

import os
import unittest

import torch
from torch import Tensor
from torch.nn import functional as F

from round20.dygformer import DyGFormer as Reference, batch_widths
from round20.fast_dyg import DyGFormer


CUDA = os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()


def histories(n: int, rows: int = 13) -> tuple[Tensor, Tensor]:
    ids = torch.randint(1, 41, (rows, 2, n), dtype=torch.int32)
    widths = torch.randint(1, n + 1, (rows, 2))
    widths[:, 1].clamp_max_(n // 2 + 1)
    widths[0, :] = 1
    widths[1, :] = torch.tensor([n, n // 2 + 1])
    ids[1] = 7  # Includes the largest possible count and repeated cross-side IDs.
    ids.masked_fill_(torch.arange(n) >= widths[..., None], 0)
    ages = (torch.rand(*ids.shape) * 1.e8).sort(descending=True).values
    ages[..., 0] = 0.
    return ids, ages.masked_fill_(ids == 0, 0.)


def backward(model: torch.nn.Module, ids: Tensor, ages: Tensor, widths: tuple) -> Tensor:
    model.zero_grad(set_to_none=True)
    z = model(ids, ages, widths)
    y = (torch.arange(len(z), device=z.device) % 2).float()
    F.binary_cross_entropy_with_logits(z, y).backward()
    return z.detach()


class FastDyGFormerTests(unittest.TestCase):
    def compare_gradients(self, model: DyGFormer, ref: Reference) -> None:
        for key, value in model.named_parameters():
            expected = ref.get_parameter(key).grad
            self.assertIsNotNone(value.grad, key)
            diff = (value.grad - expected).norm()
            self.assertLessEqual(diff.item(), expected.norm().item() * 2e-5 + 1e-9, key)

    def test_compatible_state_and_cpu_fallback(self) -> None:
        torch.manual_seed(8)
        model = DyGFormer("Reddit").eval()
        torch.manual_seed(8)
        ref = Reference("Reddit").eval()
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
        self.assertEqual(list(model.state_dict()), list(ref.state_dict()))
        self.assertEqual((model.length, model.patch), (ref.length, ref.patch))
        ids, ages = histories(ref.length, 3)
        with torch.no_grad():
            torch.testing.assert_close(model(ids, ages), ref(ids, ages), atol=0, rtol=0)

    @unittest.skipUnless(CUDA, "Set LP_TEST_CUDA=1 on a CUDA host")
    def test_cuda_forward_dropout_and_all_parameter_gradients(self) -> None:
        for name in ("UCI", "Reddit", "Flights", "LastFM"):
            with self.subTest(name=name):
                torch.manual_seed(22)
                model = DyGFormer(name).cuda()
                with torch.no_grad():
                    model[0].time_encoder.w.bias.uniform_(-.2, .2)
                ref = Reference(name).cuda()
                ref.load_state_dict(model.state_dict())
                ids, ages = (t.cuda() for t in histories(ref.length))
                widths = batch_widths(ids, model.patch)
                with torch.inference_mode():
                    expected = ref.eval()(ids, ages)
                    actual = model.eval()(ids, ages)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                for train in (False, True):
                    torch.manual_seed(10)
                    expected = backward(ref.train(train), ids, ages, widths)
                    state = torch.cuda.get_rng_state()
                    torch.manual_seed(10)
                    actual = backward(model.train(train), ids, ages, widths)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))
                    self.compare_gradients(model, ref)

    @unittest.skipUnless(CUDA, "Set LP_TEST_CUDA=1 on a CUDA host")
    def test_cuda_graph_replay_uses_new_rows_and_rng(self) -> None:
        torch.manual_seed(14)
        with torch.cuda.stream(torch.cuda.Stream()):
            model = DyGFormer("UCI").cuda().train()
            ref = Reference("UCI").cuda().train()
            ref.load_state_dict(model.state_dict())
            ids, ages = (t.cuda() for t in histories(32, 96))
            widths = (32, 32)
            for _ in range(3):
                backward(model, ids, ages, widths)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.device("cuda"):
                out = backward(model, ids, ages, widths)
            for seed in (42, 43):
                ids.copy_(ids.flip(0))
                ages.copy_(ages.flip(0))
                torch.manual_seed(seed)
                expected = backward(ref, ids, ages, widths)
                torch.manual_seed(seed)
                graph.replay()
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                self.compare_gradients(model, ref)

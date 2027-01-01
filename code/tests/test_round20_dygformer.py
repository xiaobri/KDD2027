"""Test variable patch widths and parity with the original DyGLib code."""
import os
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from round20.dygformer import DyGFormer, batch_widths, config, occurrences

if __package__:
    from .test_round19_dygformer import Histories, UPSTREAM, load
else:
    from test_round19_dygformer import Histories, UPSTREAM, load


def sample(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = config(name)
    n, patch_size = cfg["length"], cfg["patch"]
    ids = torch.randint(1, 18, (4, 2, n), dtype=torch.int32)
    lengths = torch.tensor([[1, 1], [n - 1, 3], [1, n // 2 - 1], [2, 2]])
    ids.masked_fill_(torch.arange(n) >= lengths[..., None], 0)
    ids[1, 0, :-1] = 4
    ids[1, 1, :3] = torch.tensor([1, 4, 1])
    ages = torch.arange(n, 0, -1).float().expand_as(ids).clone()
    ages[..., 0] = 0.
    ages[ids == 0] = 0.
    return ids, ages


def reference(name: str, ids: torch.Tensor, ages: torch.Tensor) -> tuple[nn.Module, torch.Tensor]:
    modules = load("modules")
    sampler = ModuleType("utils.utils")
    sampler.NeighborSampler = Histories
    with patch.dict(sys.modules, {"models.modules": modules, "utils.utils": sampler}):
        upstream = load("DyGFormer")
    cfg = config(name)
    backbone = upstream.DyGFormer(
        np.zeros((18, 172)), np.zeros((2, 172)), Histories(ids, ages),
        time_feat_dim=100, channel_embedding_dim=50, patch_size=cfg["patch"], num_layers=2,
        num_heads=2, dropout=cfg["dropout"], max_input_sequence_length=cfg["length"], device="cpu")
    model = nn.Sequential(backbone, modules.MergeLayer(172, 172, 172, 1)).eval()
    src, dst = ids[:, :, 0].long().numpy().T
    x = backbone.compute_src_dst_node_temporal_embeddings(
        src, dst, np.full(len(ids), 2048., dtype=np.float64))
    return model, model[1](*x).squeeze(-1)


class AuthorDyGFormerTests(unittest.TestCase):
    def test_settings_and_patch_lengths(self) -> None:
        for name, length, patch_size, rate in (
            ("UCI", 32, 1, .1), ("GoogleLocal", 64, 2, .1), ("Reddit", 64, 2, .2),
            ("Flights", 256, 8, .1), ("LastFM", 512, 16, .1), ("flight", 32, 1, .1),
        ):
            cfg = config(name)
            self.assertEqual((cfg["length"], cfg["patch"], cfg["dropout"]),
                             (length, patch_size, rate))
            ids, _ = sample(name)
            trim = int(patch_size == 1)
            self.assertEqual(batch_widths(ids, patch_size), (length - trim, length // 2 - trim))
        with self.assertRaises(ValueError):
            config("test")

    def test_unequal_widths_and_empty_histories(self) -> None:
        ids, ages = sample("Reddit")
        model = DyGFormer("Reddit").eval()
        with torch.no_grad():
            auto = model(ids, ages)
            explicit = model(ids, ages, widths=(64, 32))
            torch.testing.assert_close(auto, explicit)
            self.assertEqual(auto.shape, (4,))
            # A single self token still occupies one whole patch per endpoint.
            empty = model(ids[:1, :, :1], ages[:1, :, :1])
            torch.testing.assert_close(empty, model(ids[:1], ages[:1], (2, 2)))
        with self.assertRaises(ValueError):
            model(ids, ages, (63, 32))

    @unittest.skipUnless((UPSTREAM / "DyGFormer.py").is_file(), "Requires pinned DyGLib")
    def test_official_variable_padding_forward_and_backward(self) -> None:
        for name in ("UCI", "Reddit", "Flights", "LastFM"):
            with self.subTest(name=name):
                torch.manual_seed(42)
                ids, ages = sample(name)
                torch.manual_seed(20)
                original, truth = reference(name, ids, ages)
                torch.manual_seed(20)
                model = DyGFormer(name).eval()
                torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
                logits = model(ids, ages)
                torch.testing.assert_close(logits, truth, rtol=1e-5, atol=2e-6)
                logits.sum().backward()
                truth.sum().backward()
                for key, param in model.named_parameters():
                    ref = original.get_parameter(key)
                    torch.testing.assert_close(param.grad, ref.grad, rtol=3e-4, atol=3e-5, msg=key)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(),
                         "Set LP_TEST_CUDA=1 on a CUDA host")
    def test_cuda_integer_counts_and_graph_capture(self) -> None:
        torch.manual_seed(20)
        with torch.cuda.stream(torch.cuda.Stream()):
            for name in ("UCI", "LastFM"):
                ids, ages = sample(name)
                length = ids.size(-1)
                tested = ids.flatten(1)
                torch.testing.assert_close(occurrences(tested.cuda(), length).cpu(),
                                           occurrences(tested, length))
                model = DyGFormer(name).cuda().eval()
                widths = batch_widths(ids, model.patch)
                ids, ages = ids.cuda(), ages.cuda()
                with torch.inference_mode():
                    y = model(ids, ages, widths)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        replayed = model(ids, ages, widths)
                    ids.copy_(ids.flip(0))
                    ages.copy_(ages.flip(0))
                    g.replay()
                    torch.testing.assert_close(replayed, y.flip(0))
                model.train()
                model(ids, ages, widths).sum().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

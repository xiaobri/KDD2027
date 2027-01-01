"""Compare the tensor implementation with the pinned DyGLib forward and backward."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from round19 import OUT
from round19.dygformer import DyGFormer, occurrences


UPSTREAM = OUT / "sources/DyGLib/models"
HASHES = {
    "DyGFormer": "0e1598f1f059500a1521e40f457c0e8c11724efb593bb2112aebc28c325e0b32",
    "modules": "647da1e52595a33279a9f8018d0651112b94cbbe7e4da853996304997fa41b82",
}


def load(name: str) -> ModuleType:
    path = UPSTREAM / f"{name}.py"
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected DyGLib file {path}")
    spec = spec_from_file_location(f"_round19_dyglib_{name}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs() -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.randint(1, 18, (3, 5, 32), dtype=torch.int32)
    lengths = torch.tensor([[32, 32, 1, 31, 5], [1, 1, 3, 7, 17], [17, 2, 15, 16, 17]])
    ids[torch.arange(32) >= lengths.unsqueeze(-1)] = 0
    ids[0, 0, :] = 3
    ids[0, 1, ::3] = 3
    ages = torch.arange(32, 0, -1).float().expand_as(ids).clone()
    ages[..., 0] = 0
    ages[ids == 0] = 0
    return ids, ages


class Histories:
    """Supply source then destination histories to the original sampler interface."""

    def __init__(self, ids: torch.Tensor, ages: torch.Tensor) -> None:
        self.ids = ids.numpy()
        self.ages = ages.numpy()
        self.calls = 0

    def get_all_first_hop_neighbors(self, node_ids, node_interact_times):
        column = self.calls
        self.calls += 1
        tokens = self.ids[:, column]
        np.testing.assert_array_equal(node_ids, tokens[:, 0])
        neighbors = [row[1:np.count_nonzero(row)].astype(np.int64) for row in tokens]
        edges = [np.ones_like(row) for row in neighbors]
        times = [node_interact_times[i] - self.ages[i, column, 1:1+len(row)]
                 for i, row in enumerate(neighbors)]
        return neighbors, edges, times


def reference(ids: torch.Tensor, ages: torch.Tensor) -> tuple[nn.Module, torch.Tensor]:
    modules = load("modules")
    # Only the sampler type annotation is imported from utils. The histories
    # below already contain exactly the ordered neighbors consumed by DyGLib.
    sampler = ModuleType("utils.utils")
    sampler.NeighborSampler = Histories
    with patch.dict(sys.modules, {"models.modules": modules, "utils.utils": sampler}):
        upstream = load("DyGFormer")
    k = ids.size(1) - 1

    def flatten(x):
        return torch.stack((x[:, :1].expand(-1, k, -1), x[:, 1:]), 2).reshape(-1, 2, 32)

    pairs = flatten(ids)
    history = Histories(pairs, flatten(ages))
    backbone = upstream.DyGFormer(
        np.zeros((18, 172)), np.zeros((2, 172)), history,
        time_feat_dim=100, channel_embedding_dim=32, patch_size=16, num_layers=2,
        num_heads=2, dropout=.1, max_input_sequence_length=32, device="cpu")
    model = nn.Sequential(backbone, modules.MergeLayer(172, 172, 172, 1)).eval()
    src, dst = pairs[:, :, 0].long().numpy().T
    embeddings = backbone.compute_src_dst_node_temporal_embeddings(
        src, dst, np.full(len(pairs), 100., dtype=np.float64))
    return model, model[1](*embeddings).reshape(len(ids), k)


class DyGFormerTests(unittest.TestCase):
    def test_counts_include_self_and_exclude_padding(self) -> None:
        ids = torch.zeros(1, 3, 32, dtype=torch.int32)
        ids[0, 0, :4] = torch.tensor([1, 4, 4, 2])
        ids[0, 1, :3] = torch.tensor([4, 1, 1])
        ids[0, 2, 0] = 2
        got = occurrences(ids).reshape(2, 2, 32, 2)
        self.assertEqual(got[0, 0, :4].tolist(), [[1, 2], [2, 1], [2, 1], [1, 0]])
        self.assertEqual(got[0, 1, :3].tolist(), [[1, 2], [2, 1], [2, 1]])
        self.assertEqual(got[1, 1, 0].tolist(), [1, 1])
        self.assertEqual(got[:, :, 4:].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            occurrences(ids[..., :31])

    def test_preserves_duplicates_and_candidate_order(self) -> None:
        torch.manual_seed(22)
        ids, ages = inputs()
        model = DyGFormer().eval()
        y = model(ids, ages)
        idx = [0, 3, 1, 3]
        new = model(ids[:, idx], ages[:, idx])
        torch.testing.assert_close(new, y[:, [2, 0, 2]])
        with self.assertRaises(ValueError):
            model(ids, ages[..., :-1])

    @unittest.skipUnless((UPSTREAM / "DyGFormer.py").is_file(), "Requires pinned DyGLib")
    def test_official_parameter_order_logits_and_gradients(self) -> None:
        torch.manual_seed(23)
        ids, ages = inputs()
        torch.manual_seed(19)
        original, truth = reference(ids, ages)
        torch.manual_seed(19)
        model = DyGFormer().eval()
        torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
        logits = model(ids, ages)
        torch.testing.assert_close(logits, truth, rtol=1e-5, atol=5e-7)
        logits.sum().backward()
        truth.sum().backward()
        for name, param in model.named_parameters():
            ref = original.get_parameter(name)
            torch.testing.assert_close(param.grad, ref.grad, rtol=1e-4, atol=5e-6, msg=name)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(),
                         "Set LP_TEST_CUDA=1 on a CUDA host")
    def test_cuda_fused_forward_and_training(self) -> None:
        torch.manual_seed(21)
        ids, ages = inputs()
        model = DyGFormer().cuda().eval()
        torch.testing.assert_close(occurrences(ids.cuda()).cpu(), occurrences(ids))
        ids, ages = ids.cuda(), ages.cuda()
        with torch.inference_mode():
            model[0].time_encoder.w.bias.normal_()
            for elapsed in (ages, ages * 1234567.):
                model.fast_eval = True
                direct = model(ids, elapsed)
                model.fast_eval = False
                reference_logits = model(ids, elapsed)
                torch.testing.assert_close(direct, reference_logits, rtol=1e-5, atol=5e-7)
            model.fast_eval = True
            with torch.autocast("cuda", dtype=torch.float16):
                self.assertTrue(torch.isfinite(model(ids, ages * 1234567.)).all())
        model.train()
        model(ids, ages).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

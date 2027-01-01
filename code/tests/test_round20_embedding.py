from copy import deepcopy
import unittest

import torch
from torch import Tensor, nn

from round20.embedding import EmbeddingAdam


@unittest.skipUnless(torch.cuda.is_available(), "EmbeddingAdam uses CUDA")
class EmbeddingAdamTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(309)
        self.ref = nn.Embedding(47, 37, padding_idx=0, device="cuda")
        with torch.no_grad():
            self.ref.weight.mul_(.02)
        self.model = deepcopy(self.ref)
        self.adam = torch.optim.Adam(self.ref.parameters(), lr=1e-4, fused=True, capturable=True)
        self.opt = EmbeddingAdam(self.model)
        self.a = torch.randn(4, 8, 37, device="cuda") * .001
        self.b = torch.randn(4, 2, 37, device="cuda") * .001

    def inputs(self, start: int) -> tuple[Tensor, Tensor]:
        seq = torch.randint(start, start + 7, (4, 8), dtype=torch.int32, device="cuda")
        seq[:, -1] = 0
        return seq, seq[:, :2].clone()

    def update(self, seq: Tensor, dst: Tensor, lazy: bool) -> Tensor:
        model, opt = (self.model, self.opt) if lazy else (self.ref, self.adam)
        opt.zero_grad(set_to_none=True)
        if lazy:
            opt.prepare(seq, dst)
        loss = (model(seq) * self.a).sum() + (model(dst) * self.b).sum()
        loss.backward()
        opt.step()
        return loss.detach()

    def compare(self) -> None:
        self.opt.flush()
        self.opt.flush()
        state = self.adam.state[self.ref.weight]
        torch.testing.assert_close(self.model.weight, self.ref.weight, atol=5e-8, rtol=1e-5)
        torch.testing.assert_close(self.opt.avg, state["exp_avg"], atol=2e-9, rtol=1e-5)
        torch.testing.assert_close(self.opt.sq, state["exp_avg_sq"], atol=1e-12, rtol=1e-5)
        self.assertEqual(self.opt.steps.item(), state["step"].item())
        self.assertEqual(self.model.weight[0].count_nonzero().item(), 0)
        self.assertIsNone(self.model.weight.grad)

    def test_long_gap_and_resume_before_flush(self) -> None:
        for i in range(167):
            seq, dst = self.inputs(1 if i in (0, 165) else 15)
            expect = self.update(seq, dst, False)
            actual = self.update(seq, dst, True)
            torch.testing.assert_close(actual, expect, atol=1e-8, rtol=1e-5)
            if i == 90:
                self.assertEqual(self.opt.last[1:8].max().item(), 1)
                saved = deepcopy((self.model.state_dict(), self.opt.state_dict()))
                self.model = deepcopy(self.ref)
                self.model.load_state_dict(saved[0])
                self.opt = EmbeddingAdam(self.model)
                self.opt.load_state_dict(saved[1])
        self.compare()

    def test_cuda_graph_changing_ids_and_padding(self) -> None:
        seq, dst = self.inputs(2)
        for _ in range(3):
            self.update(seq, dst, False)
            self.update(seq, dst, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.device("cuda"):
            loss = self.update(seq, dst, True)
        for i in range(30):
            s, d = self.inputs((i * 13) % 33)
            seq.copy_(s)
            dst.copy_(d)
            if i == 9:
                seq.zero_()
            graph.replay()
            expect = self.update(seq, dst, False)
            torch.testing.assert_close(loss, expect, atol=1e-8, rtol=1e-5)
            if i == 13:
                self.compare()
        self.compare()
        self.model.eval()
        torch.testing.assert_close(self.model(seq), self.ref(seq), atol=5e-8, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

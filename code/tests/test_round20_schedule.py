"""Coverage, sampling, strict history, padding, selection and recovery."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from round19.data import Data as History
from round20.config import settings, improved
from round20.data import Data, lookup, negatives, forbidden
from round20.pairs import widths, inputs
from round20.sweep import tasks


def tiny() -> History:
    hist = History.__new__(History)
    hist.offset = torch.tensor([0, 4, 4, 6, 9], dtype=torch.int32)
    hist.neighbor = torch.tensor([3, 2, 2, 3, 0, 0, 0, 0, 3], dtype=torch.int32)
    hist.when = torch.tensor([4, 4, 9, 12, 4, 9, 4, 12, 16])
    hist.search_steps = 3
    hist.scale = 1
    return hist


class Round20ScheduleTests(unittest.TestCase):
    def test_coverage_and_training_schedules(self) -> None:
        self.assertEqual(len(set(tasks())), 210)
        for name, method, seed in tasks():
            cfg = settings(name, method)
            self.assertLess(seed, 5)
            self.assertEqual(cfg["lr"], 1e-4)
            self.assertEqual(cfg["batch"], 400 if name in {
                "WikiLink", "Flickr", "YouTube", "Yelp", "Taobao"} else 200)
            if method.startswith("craft"):
                self.assertEqual((cfg["epochs"], cfg["patience"]), (200, 15))
                self.assertTrue(cfg['shuffle'])
                self.assertFalse(cfg['filtered'])
            else:
                self.assertFalse(cfg['shuffle'])
                self.assertEqual((cfg["epochs"], cfg["patience"]),
                                 (50, 5) if cfg["shared_width"] else (100, 20))

    def test_native_ties_and_simultaneous_improvement(self) -> None:
        best = dict(ap=.7, auc=.9, mrr=.6)
        self.assertFalse(improved('ap', best, best))
        self.assertTrue(improved('ap_auc', best, best))
        self.assertTrue(improved('mrr', best, best))
        new = dict(best, ap=.8, auc=.88)
        self.assertFalse(improved("ap_auc", new, best))
        self.assertTrue(improved("ap", new, best))

    def test_history_and_same_time_collision(self) -> None:
        hist = tiny()
        rng = torch.Generator().manual_seed(123)
        dst = torch.randint(4, (1200,), generator=rng, dtype=torch.int32)
        ts = torch.randint(25, (1200,), generator=rng)
        actual = lookup(hist, dst, ts)
        for node in range(4):
            start, end = hist.offset[node:node+2]
            expected = start + torch.searchsorted(hist.when[start:end], ts[dst == node])
            torch.testing.assert_close(actual[dst == node].long(), expected)
        pool = torch.arange(1, 4, dtype=torch.int32)
        cursor = torch.tensor([0]*500 + [2]*500)
        sample = negatives(pool, cursor, rng, forbidden(hist), len(hist.offset))
        self.assertEqual(set(sample[:500].tolist()), {1})
        self.assertEqual(set(sample[500:].tolist()), {1, 3})

    def test_width_is_logical_batch_dependent(self) -> None:
        hist = tiny()
        panel = (torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([10, 8, 13]),
                 torch.tensor([[1, 2], [2, 1], [0, 1]], dtype=torch.int32),
                 torch.tensor([[3, 4, 6], [4, 5, 4], [6, 4, 4]], dtype=torch.int32))
        cfg = dict(model={'patch': 1, 'length': 4}, shared_width=False, batch=2)
        self.assertEqual(widths(hist, panel, cfg, False).tolist(), [[4, 2, 4, 3], [3, 4, 3, 1]])
        self.assertEqual(widths(hist, panel, cfg, True).tolist(), [[4, 3, 4, 3], [3, 4, 3, 4]])
        cfg['shared_width'] = True
        self.assertEqual(widths(hist, panel, cfg, False).tolist(), [[4, 4, 4, 4], [4, 4, 3, 3]])
        src, t, ids, end = panel
        features, ages = inputs(hist, src, t, ids[:, 0], end[:, 0], end[:, 1], 3)
        self.assertEqual(features[0].tolist(), [[1, 3, 3], [2, 0, 0]])
        self.assertEqual(ages[0].tolist(), [[0, 6, 1], [0, 0, 0]])

    @unittest.skipUnless(os.getenv('LP_TEST_CUDA') == '1' and torch.cuda.is_available(),
                         "Opt-in CUDA test")
    def test_resumed_model_optimizer_and_sampling(self) -> None:
        from round20 import OUT
        from round20.experiment import Job, save
        if not (OUT/'UCI/inputs/index.json').is_file():
            self.skipTest('UCI inputs unavailable')
        cfg = settings("UCI", "craft")
        with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
            data = Data('UCI', cfg)
            job = Job(Path(tmp), data, 'craft', 0, False)
            job.setup()
            data.epoch()
            block = tuple(x[:200] for x in data.epoch())
            for _ in range(6):
                job.step(block, (), True)
            save(job.resume, dict(**job.status(), state=job.model.state_dict(),
                                  opt=job.optimizer.state_dict(), rng=torch.cuda.get_rng_state(),
                                  data=data.state()))
            sample = data.epoch()
            other = Job(Path(tmp), data, 'craft', 0, False)
            other.setup()
            self.assertEqual(other.restarts, 1)
            for x, y in zip(job.model.parameters(), other.model.parameters()):
                torch.testing.assert_close(x, y)
            for x, y in zip(sample, data.epoch()):
                torch.testing.assert_close(x, y)
            for state, restored in zip(job.optimizer.state.values(), other.optimizer.state.values()):
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(state[key], restored[key])
                self.assertEqual(int(state['step']), 6)

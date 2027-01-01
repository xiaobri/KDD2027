import unittest

import numpy as np
import torch

from round19.data import Data, rank2, sample, schedule
from round19.prepare import index, lookup, verify


class HistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([[0, 2, 100], [2, 2, 100], [3, 0, 101], [0, 1, 104],
                                [1, 3, 104], [3, 2, 2_678_390_016]], np.int64)
        self.data = index(self.events)
        # The flattened TGB query order need only be monotone in time.
        self.rows = np.array([0, 2, 4, 3, 5])
        self.ids = np.column_stack((self.events[self.rows, 1], [[1, 0]] * 5)).astype(np.int32)
        self.end = lookup(self.data, self.rows, self.ids)
        fixture = object.__new__(Data)
        fixture.offset, fixture.neighbor, fixture.when = map(torch.from_numpy, self.data[2:])
        fixture.shift, fixture.scale = 1, 1000
        self.fixture = fixture
        self.batch = tuple(map(torch.from_numpy, (self.data[0][self.rows, 0],
                           self.data[1][self.rows], self.ids, self.end)))

    def test_independent_history_loop_ties_and_time_units(self) -> None:
        verify(self.data, self.rows, self.ids, self.end)
        craft, target, ages = self.fixture.craft(*self.batch, 2)
        ids, gaps = self.fixture.dyg(*self.batch)
        self.assertEqual(target.tolist(), (self.ids + 1).tolist())
        for j, row in enumerate(self.rows):
            src, _, t = self.events[row]
            for k, node in enumerate((src, *self.ids[j])):
                history = [(neighbor+1, (t-when)/1000) for u, v, when in self.events if when < t
                           for current, neighbor in [(u, v), (v, u)] if current == node]
                truth = [(node+1, 0.)] + history + [(0, 0.)]*(31-len(history))
                self.assertEqual(ids[j, k].tolist(), [x[0] for x in truth])
                np.testing.assert_allclose(gaps[j, k], [x[1] for x in truth], rtol=1e-6)
                if k:
                    self.assertAlmostEqual(ages[j, k-1].item(), np.float32(
                        history[-1][1] if history else -100000.).item(), places=5)
                else:
                    expected = [x[0] for x in history[-2:]]
                    self.assertEqual(craft[j].tolist(), expected + [0] * (2-len(expected)))
        self.assertEqual(ids[-1, 1, :4].tolist(), [3, 1, 3, 3])

    def test_reject_time_reversal_invalid_target_and_inclusive_bound(self) -> None:
        with self.assertRaises(ValueError):
            lookup(self.data, self.rows[::-1].copy(), self.ids[::-1].copy())
        with self.assertRaises(ValueError):
            lookup(self.data, self.rows, self.ids + 1)
        self.end[0, 0] += 1
        with self.assertRaises(ValueError):
            verify(self.data, self.rows, self.ids, self.end)

    def test_training_randomization_preserves_alignment(self) -> None:
        c, order = schedule(3, 50, 21)
        self.assertTrue(torch.equal(schedule(3, 50, 21)[0], c))
        self.assertFalse(torch.equal(schedule(4, 50, 21)[0], c))
        self.assertTrue(((c > 0) & (c < 21)).all())
        self.assertTrue((c.sort(1).values.diff(dim=1) > 0).all())
        self.assertTrue((order.sort(1).values == torch.arange(50)).all())
        src = torch.arange(50)
        dst = torch.cat((src[:, None], c), 1)
        end = torch.cat((src[:, None], dst+1000), 1)
        for e in range(12):
            rows = order[e]
            x, _, y, ends = sample((src, src*10, dst, end), rows, torch.tensor([e]))
            self.assertTrue(torch.equal(x, rows))
            self.assertTrue(torch.equal(y[:, 1], c[rows, e]))
            self.assertTrue(torch.equal(y+1000, ends[:, 1:]))

    def test_midrank_and_nonfinite_rejection(self) -> None:
        z = torch.tensor([[3, 4, 3, 1], [1, 2, 2, 2], [3, 1, 1, 2], [3, 1, float("nan"), 2]])
        self.assertEqual(rank2(z).tolist(), [5, 8, 2, 0])


class CoverageTests(unittest.TestCase):
    def test_positive_target_groups(self) -> None:
        from round19.exposure import masks

        prev = np.array([2, 3, 2, 4])
        take = np.array([2, 2])
        test = np.array([3, 2, 1, 3, 5, 4])
        groups = masks(prev, take, test)
        self.assertEqual(np.flatnonzero(groups["sampled"]).tolist(), [1])
        self.assertEqual(np.flatnonzero(groups["prefix_only"]).tolist(), [0, 3, 5])
        self.assertEqual(np.flatnonzero(groups["new_target"]).tolist(), [2, 4])
        with self.assertRaises(ValueError):
            masks(prev, np.array([1]), test)

    def test_resampled_training_addresses_follow_the_epoch(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        from round19 import fresh
        from round19.data import EPOCHS, file_hash

        with tempfile.TemporaryDirectory() as folder, patch.object(fresh, "ROOT", Path(folder)):
            mock = object.__new__(fresh.Fresh)
            mock.device = "cpu"
            mock.info = {"split": {"train_rows": 4}}
            hashes = {}
            for e in range(EPOCHS):
                pos = np.arange(4, dtype=np.int32) + 100 * e
                ids = pos[:, None] + np.arange(6, dtype=np.int32)
                path = fresh.ROOT / f"epoch_{e}.npz"
                np.savez(path, src=pos, t=pos, ids=ids,
                         end=np.column_stack((pos, ids+1)))
                hashes[path.name] = file_hash(path)
            (fresh.ROOT / "meta.json").write_text(json.dumps({"hashes": hashes}))
            for seed in (0, 4):
                train, order = mock.training(seed)
                for e in range(EPOCHS):
                    a, _, dst, end = sample(train, order[e], torch.tensor([e]))
                    torch.testing.assert_close(a.sort().values, torch.arange(4, dtype=a.dtype)+100*e)
                    self.assertTrue(torch.equal(a, dst[:, 0]))
                    self.assertTrue(torch.equal(dst[:, 1], a+seed+1))
                    self.assertTrue(torch.equal(end[:, 1:], dst+1))

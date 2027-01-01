import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round16.protocol import digest
from round19.data import Data
from round19.prepare import index, save
from round20 import validation


class ValidationTests(unittest.TestCase):
    def test_random_targets_preserve_batch_rng_and_short_tail(self) -> None:
        targets = np.array([1, 4, 8, 19], np.int32)
        for seed in (0, 1):
            for batch in (200, 400):
                rng = np.random.RandomState(seed)
                wanted = []
                for i in range(0, 821, batch):
                    size = min(821 - i, batch)
                    rng.randint(0, 29, size)
                    wanted.extend(targets[rng.randint(0, len(targets), size)])
                got = validation.random_targets(821, 29, targets, batch, seed)
                self.assertEqual(got.dtype, np.int32)
                np.testing.assert_array_equal(got, wanted)

    def test_author_negatives_and_exclusive_cursors(self) -> None:
        events = np.array([
            [0, 2, 1], [4, 6, 2], [0, 8, 2], [2, 4, 3], [8, 0, 3],
            [0, 2, 4], [0, 2, 4], [4, 0, 4], [6, 0, 4], [2, 6, 5],
            [0, 4, 6], [8, 2, 6], [2, 8, 7], [6, 2, 8]], np.int32)
        start, stop = 5, 13
        data = index(events)
        full_src, full_dst = [np.unique(events[:, i]) for i in (0, 1)]
        part = events[start:stop]
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("UCI", "flight"):
                root = base / "round20" / name / "inputs"
                old = base / "round19" / name / "inputs"
                root.mkdir(parents=True)
                old.mkdir(parents=True)
                files = {k: save(old, k, x) for k, x in
                         zip(("offset", "neighbor", "when"), data[2:], strict=True)}
                ref = dict(name=name, history_sha256=digest(events), files=files)
                (old / "index.json").write_text(json.dumps(ref))
                files = {
                    "full_src": save(root, "full_src", full_src),
                    "full_dst": save(root, "full_dst", full_dst),
                    "val_src": save(root, "val_src", np.ascontiguousarray(part[:, 0])),
                    "val_time": save(root, "val_time", data[1][start:stop]),
                }
                info = dict(name=name, history_sha256=digest(events), files=files,
                            train_end=start, val_end=stop)
                (root / "index.json").write_text(json.dumps(info))
                with patch.multiple(validation, OUT=base / "round20", ROUND19=base / "round19"), \
                        patch.object(validation, "load", return_value=(events,)):
                    validation.prepare(name)
                for method, seed in (("craft", 1), ("dygformer", 0)):
                    loader = object.__new__(Data)
                    loader.root = root.parent / f"val_{method}"
                    if method == "dygformer" and name == "flight":
                        self.assertFalse(loader.root.exists())
                        continue
                    loader.info = json.loads((loader.root / "index.json").read_text())
                    src, times, ids, end = loader.panel("val")
                    self.assertEqual([x.dtype for x in (src, times, ids, end)],
                                     [torch.int32, torch.int64, torch.int32, torch.int32])
                    np.testing.assert_array_equal(src.numpy(), part[:, 0])
                    np.testing.assert_array_equal(times.numpy(), part[:, 2])
                    np.testing.assert_array_equal(ids[:, 0].numpy(), part[:, 1])
                    rng = np.random.RandomState(seed)
                    if name == "UCI" and method == "craft":
                        neg = []
                        for u, _, t in part:
                            neighbors = [b for a, b, w in events if w == t and a == u]
                            neighbors += [a for a, b, w in events if w == t and b == u]
                            pool = np.setdiff1d(full_dst, neighbors)
                            neg.extend(rng.choice(pool, 1, replace=False))
                        self.assertTrue(np.isin(neg[:2], [0, 8]).all())
                    else:
                        rng.randint(0, len(full_src), len(part))
                        neg = full_dst[rng.randint(0, len(full_dst), len(part))]
                    np.testing.assert_array_equal(ids[:, 1].numpy(), neg)
                    for (u, v, t), n, cursors in zip(part, neg, end.numpy(), strict=True):
                        prior = events[events[:, 2] < t, :2]
                        expected = [data[2][x] + np.count_nonzero(prior == x) for x in (u, v, n)]
                        np.testing.assert_array_equal(cursors, expected)


if __name__ == "__main__":
    unittest.main()

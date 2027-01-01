import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from round16.protocol import digest
from round19.prepare import index, save
from round20 import prepare


class PrepareTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.old = base / "round19" / "UCI" / "inputs"
        self.old.mkdir(parents=True)
        self.root = base / "round20" / "UCI" / "inputs"
        # Include a loop, duplicate events, millisecond ticks, and test-only nodes.
        self.events = np.array(
            [[i, i % 10 + 1, i // 2] for i in range(1, 11)]
            + [[2, 2, 7], [2, 2, 7], [1, 4, 10], [1, 4, 10], [5, 1, 10],
               [7, 1, 11], [3, 10, 12], [11, 12, 14]], np.int64)
        self.events[:, 2] += 3_000_000_000
        self.rows = np.array([16, 17], np.int64)
        files = {k: save(self.old, k, x) for k, x in
                 zip(prepare.CSR, index(self.events)[2:], strict=True)}
        self.ref = dict(
            name="UCI", files=files, history_sha256=digest(self.events),
            split=dict(train_end=12, stream_sha256=digest(self.events[:12])),
            panels=dict(original=dict(rows_sha256=digest(self.rows))),
            dst_min=1, dst_max=12, units=1000)
        settings = patch.multiple(prepare, OUT=base / "round20", ROUND19=base / "round19")
        settings.start()
        self.addCleanup(settings.stop)

    def prepare_graph(self) -> None:
        (self.old / "index.json").write_text(json.dumps(self.ref))
        stream = (self.events, self.rows, None, np.ones(len(self.rows), dtype=np.int32))
        with patch.object(prepare, "load", return_value=stream):
            prepare.prepare("UCI")

    def test_complete_panels_strict_times_and_filtered_history(self) -> None:
        self.prepare_graph()
        info = json.loads((self.root / "index.json").read_text())
        arrays = {k: np.load(self.root / f"{k}.npy") for k in info["files"]}
        for k, x in arrays.items():
            self.assertEqual(digest(x), info["files"][k])
            dtype = np.int64 if k.endswith(("_time", "_when")) else np.int32
            self.assertEqual(x.dtype, dtype)
        np.testing.assert_array_equal(arrays["full_src"], np.unique(self.events[:, 0]))
        np.testing.assert_array_equal(arrays["full_dst"], np.unique(self.events[:, 1]))
        self.assertEqual((info["train_end"], info["val_end"]), (12, 16))
        # Reproduce DyGLib's set iteration and independent source/destination masks.
        later = set(self.events[12:, 0]).union(set(self.events[12:, 1]))
        held = random.Random(2020).sample(tuple(later), 1)
        filtered = np.array([e for e in self.events[:12] if not set(e[:2]).intersection(held)])
        self.assertLess(len(filtered), 12)
        for key, wanted in (("train", self.events[:12]), ("val", self.events[12:16]),
                            ("dyg", filtered)):
            np.testing.assert_array_equal(arrays[f"{key}_src"], wanted[:, 0])
            np.testing.assert_array_equal(arrays[f"{key}_ids"], wanted[:, 1:2])
            np.testing.assert_array_equal(arrays[f"{key}_time"], wanted[:, 2])
            if key != "val":
                self.assertEqual(info[f"{key}_src_count"], len(np.unique(wanted[:, 0])))
                np.testing.assert_array_equal(arrays[f"{key}_dst"], np.unique(wanted[:, 1]))
            history = filtered if key == "dyg" else self.events
            offset = arrays["dyg_offset"] if key == "dyg" else np.load(self.old / "offset.npy")
            for (u, v, t), ends in zip(wanted, arrays[f"{key}_end"], strict=True):
                prior = history[history[:, 2] < t, :2]
                truth = [offset[node] + np.count_nonzero(prior == node) for node in (u, v)]
                np.testing.assert_array_equal(ends, truth)
        self.assertFalse((self.root / "offset.npy").exists())
        self.assertFalse(np.isin(arrays["dyg_neighbor"], held).any())
        self.assertEqual(len(arrays["dyg_when"]), 2 * len(filtered))

    def test_reject_cut_through_timestamp_and_changed_csr(self) -> None:
        self.ref["split"] = dict(train_end=11, stream_sha256=digest(self.events[:11]))
        with self.assertRaisesRegex(ValueError, "split"):
            self.prepare_graph()
        self.ref["split"] = dict(train_end=12, stream_sha256=digest(self.events[:12]))
        self.ref["files"]["offset"] = "wrong"
        with self.assertRaisesRegex(ValueError, "offset"):
            self.prepare_graph()
        self.assertFalse((self.root / "index.json").exists())


if __name__ == "__main__":
    unittest.main()

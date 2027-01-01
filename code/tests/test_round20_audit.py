import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round19.data import file_hash
from round20 import audit


def record(rule: str, values: list[tuple], chosen: int, limit: int = 8) -> dict:
    keys = ("mrr",) if rule == "mrr" else ("ap", "auc")
    metrics = [dict(epoch=i, rows=401, steps=3, skipped=0, loss=.25, train_seconds=.8,
                    seconds=1., **dict(zip(keys, v, strict=True)))
               for i, v in enumerate(values, 1)]
    cfg = dict(criterion=rule, epochs=limit, patience=2, batch=200, lr=.0001)
    best = metrics[chosen - 1]
    meta = dict(name="UCI", method="craft" if rule == "ap" else "dygformer", seed=0,
                n_train=401, n_val=10, cfg=cfg, parameters=2, smoke=False,
                digests=["history", "inputs", "validation"])
    return dict(meta=meta, metrics=metrics, chosen=best, check={k: best[k] for k in keys},
                elapsed=len(metrics) + .3, eval_seconds=.1, peak=1024, restarts=1)


class SelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = record("ap", [(.6, .8), (.7, .7), (.7, .9), (.65, .9)], 2)

    def test_strict_ap_and_nonstrict_paired_or_mrr_selection(self) -> None:
        rows = audit.selection(self.doc)
        self.assertEqual([r["improved"] for r in rows], [True, True, False, False])
        self.assertEqual([r["epoch"] for r in rows if r["selected"]], [2])
        paired = record("ap_auc", [(.6, .7), (.7, .6), (.6, .7), (.8, .7),
                                   (.8, .6), (.7, .9)], 4)
        self.assertEqual([r["best_epoch"] for r in audit.selection(paired)], [1, 1, 3, 4, 4, 4])
        mrr = record("mrr", [(.6,), (.6,), (.55,)], 2, limit=3)
        rows = audit.selection(mrr)
        self.assertEqual([r["best_epoch"] for r in rows], [1, 2, 2])
        self.assertEqual(rows[-1]["ap"], "")

    def test_reject_early_or_late_stop_wrong_best_and_reload(self) -> None:
        with self.assertRaisesRegex(ValueError, "stopping"):
            audit.selection(dict(self.doc, metrics=self.doc["metrics"][:-1]))
        extra = dict(self.doc["metrics"][-1], epoch=5, ap=.99)
        with self.assertRaisesRegex(ValueError, "stopping"):
            audit.selection(dict(self.doc, metrics=self.doc["metrics"] + [extra]))
        with self.assertRaisesRegex(ValueError, "selection"):
            audit.selection(dict(self.doc, chosen=self.doc["metrics"][2]))
        with self.assertRaisesRegex(ValueError, "reloaded"):
            audit.selection(dict(self.doc, check=dict(ap=.7, auc=.70001)))

    def test_epoch_coverage_includes_tail_and_skips(self) -> None:
        self.doc["metrics"][0].update(steps=2, skipped=1)
        self.assertEqual(audit.selection(self.doc)[0]["skipped"], 1)
        for key, value in (("epoch", 2), ("rows", 400), ("steps", 1), ("loss", float("inf")),
                           ("ap", float("nan")), ("train_seconds", 1.1)):
            with self.subTest(key=key):
                doc = copy.deepcopy(self.doc)
                doc["metrics"][0][key] = value
                with self.assertRaisesRegex(ValueError, "epoch"):
                    audit.selection(doc)
        doc = record("mrr", [(.6,)], 1, limit=1)
        doc["metrics"][0].update(steps=2, skipped=1)
        with self.assertRaisesRegex(ValueError, "epoch"):
            audit.selection(doc)


class JobTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        job = self.root / "UCI" / "craft"
        job.mkdir(parents=True)
        self.done = job / "done_0.json"
        self.best = job / "best_0.pt"
        self.doc = record("ap", [(.7, .8), (.6, .8), (.6, .85)], 1)
        state = {"weight": torch.ones(2)}
        self.saved = dict(meta=self.doc["meta"], state=state, best=self.doc["chosen"])
        torch.save(self.saved, self.best)
        self.doc["checkpoint_sha256"] = file_hash(self.best)
        expected = dict(self.doc["meta"])
        del expected["seed"]
        self.refs = dict(meta={"craft": (expected, state)}, tests={}, events=6,
                         history_sha256="history")
        self.doc["panels"] = {}
        for mode, width in (("original", 21), ("uniform", 101)):
            ref = dict(lists=4, width=width, rows_sha256="rows", candidates_sha256=mode)
            ranks = job / f"{mode}_rank2_0.npy"
            np.save(ranks, np.array([2, 3, 4, 2 * width], np.uint8))
            self.refs["tests"][mode] = ref
            self.doc["panels"][mode] = dict(**ref, ranked=4, rank2_sha256=file_hash(ranks))
        self.done.write_text(json.dumps(self.doc))
        env = patch.multiple(audit, OUT=self.root, PUBLISHED=("UCI",), METHODS=("craft",),
                             SEEDS=range(2))
        env.start()
        self.addCleanup(env.stop)

    def test_partial_export_and_complete_guard(self) -> None:
        with self.assertRaisesRegex(ValueError, "1/2"):
            audit.export()
        with patch.object(audit, "read_index", return_value={}), \
                patch.object(audit, "references", return_value=self.refs):
            audit.export(partial=True)
        self.assertFalse((self.root / "training.csv").exists())
        with (self.root / "partial/training.csv").open() as f:
            row, = csv.DictReader(f)
        self.assertEqual([row[k] for k in ("steps", "epochs", "best_epoch", "lists", "events")],
                         ["9", "3", "1", "4", "6"])
        with (self.root / "partial/epochs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["selected"] for row in rows], ["True", "False", "False"])

    def test_reject_changed_identity_checkpoint_or_weights(self) -> None:
        doc = copy.deepcopy(self.doc)
        doc["meta"]["smoke"] = True
        self.done.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "configuration"):
            audit.check("UCI", "craft", 0, self.refs)
        self.done.write_text(json.dumps(self.doc))
        torch.save(dict(self.saved, best=self.doc["metrics"][1]), self.best)
        with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
            audit.check("UCI", "craft", 0, self.refs)
        self.doc["checkpoint_sha256"] = file_hash(self.best)
        self.done.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError, "metadata"):
            audit.check("UCI", "craft", 0, self.refs)
        torch.save(dict(self.saved, state={"weight": torch.tensor([0., float("nan")])}), self.best)
        self.doc["checkpoint_sha256"] = file_hash(self.best)
        self.done.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            audit.check("UCI", "craft", 0, self.refs)

    def test_reject_missing_coverage_candidates_hash_and_out_of_range_ranks(self) -> None:
        for key in ("ranked", "rows_sha256", "candidates_sha256", "rank2_sha256"):
            doc = copy.deepcopy(self.doc)
            doc["panels"]["uniform"][key] = 3
            self.done.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "ranks"):
                audit.check("UCI", "craft", 0, self.refs)
        ranks = self.done.parent / "original_rank2_0.npy"
        for invalid in ([2, 3], [2, 3, 4, 43], [1, 3, 4, 5]):
            np.save(ranks, np.array(invalid, np.uint8))
            self.doc["panels"]["original"]["rank2_sha256"] = file_hash(ranks)
            self.done.write_text(json.dumps(self.doc))
            with self.assertRaisesRegex(ValueError, "ranks"):
                audit.check("UCI", "craft", 0, self.refs)


if __name__ == "__main__":
    unittest.main()

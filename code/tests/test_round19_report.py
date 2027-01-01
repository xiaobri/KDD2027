"""Synthetic five-seed panels for the complete and per-baseline reports."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round10.stability import crossed
from round16.effects import blocks, write_csv
from round17 import report as previous
from round19 import report


def read(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class Round19ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1919)
        self.n = 29
        ranks = rng.integers(2, 43, (self.n, 5, 7), dtype=np.uint8)
        ranks[:, :, 0] = ranks[:, :1, 0]
        ranks[0, :, 0] = 3  # top tie
        ranks[0, :, 4] = 2
        ranks[1, :, 0] = 2
        ranks[1, :, 4] = 3
        self.old = ranks[:, :, :4].copy()
        self.extra = [[x.copy() for x in ranks[:, :, k].T] for k in range(4, 7)]
        self.ranks = ranks
        self.dates = np.repeat([1, 2, 5, 11], [6, 17, 4, 2])
        self.mult = rng.integers(1, 9, size=self.n)
        self.repeat = np.arange(self.n) % 3 == 0
        self.repeat[:2] = True
        for module in (report, previous):
            self.enter_patch(module, "DRAWS", 301)

    def enter_patch(self, module, field: str, value: object) -> None:
        context = patch.object(module, field, value)
        context.start()
        self.addCleanup(context.stop)

    def aggregate(self) -> report.Totals:
        return report.totals(self.old, self.extra, self.mult, self.dates, self.repeat, 21)

    def test_weighted_metrics_and_top_one_transitions_match_expanded_lists(self) -> None:
        with patch.object(report, "CHUNK", 7):
            stats = self.aggregate()
        for group, mask in (("first", ~self.repeat), ("repeat", self.repeat),
                            ("all", np.ones(self.n, bool))):
            counts, mass, changes = stats.select(group)
            idx = np.repeat(np.flatnonzero(mask), self.mult[mask])
            dates, sizes = np.unique(self.dates[idx], return_counts=True)
            np.testing.assert_array_equal(counts, sizes)
            ranks = self.ranks[idx].transpose(0, 2, 1)
            for i, date in enumerate(dates):
                r = ranks[self.dates[idx] == date]
                for k, value in enumerate((2 / r, r == 2, r <= 20)):
                    np.testing.assert_allclose(mass[i, k], value.sum(axis=0))
            p, other = ranks[:, :1], ranks[:, 1:]
            flags = ((p > 2) & (other == 2), (p == 2) & (other > 2), other < p, other > p)
            for k, flag in enumerate(flags):
                np.testing.assert_array_equal(changes[..., k], flag.sum(0))

    def test_bootstrap_matches_direct_crossed_pairs_and_signs(self) -> None:
        pairs = report.pairs(report.METHODS)
        self.assertEqual(len({frozenset(p) for p in pairs}), 21)
        self.assertTrue(all((i, j) in pairs for i in range(4) for j in (4, 5, 6)))
        graph = (*report.GRAPHS, *report.NAMES).index("coin")
        seeds = np.random.default_rng(1717 + graph).integers(5, size=(report.DRAWS, 5))
        stats = self.aggregate()
        for group in report.GROUPS:
            counts, mass, _ = stats.select(group)
            draws = report.paired_draws("coin", mass, counts, pairs)
            for k in range(len(report.METRICS)):
                delta = np.stack([(mass[:, k, i] - mass[:, k, j]).T for i, j in pairs])
                ref = crossed(delta, counts, seeds, np.random.default_rng(717 + graph))
                np.testing.assert_allclose(draws[k], ref, atol=1e-14, rtol=1e-14)

    def test_invalid_rank_shape_width_seed_and_reference(self) -> None:
        original = self.extra[0][1]
        for bad in (original[:-1], original[:, None], original.astype(np.uint16),
                    np.full_like(original, 43), np.zeros_like(original)):
            self.extra[0][1] = bad
            with self.assertRaises(ValueError):
                self.aggregate()
        self.extra[0][1] = original
        self.extra[2].pop()
        with self.assertRaises(ValueError):
            self.aggregate()
        self.extra.pop()
        self.old[0, 4, 0] = 2
        with self.assertRaises(ValueError):
            self.aggregate()

    def fixture(self, root: Path) -> None:
        """Create all inputs in a temporary tree, including the published reference tables."""
        for key, folder in (("PREVIOUS", "old"), ("OUT", "new"), ("PANELS", "panels")):
            self.enter_patch(report, key, root / folder)
        graphs = ("UCI", "Taobao", "GoogleLocal")
        self.enter_patch(report, "PUBLISHED", dict.fromkeys(graphs))
        inputs, stats = {}, {}
        refs = []
        for g, name in enumerate(graphs):
            prev = report.PREVIOUS / name
            prev.mkdir(parents=True)
            panels = report.PANELS / name
            panels.mkdir(parents=True)
            events = np.column_stack((np.zeros(self.n), np.arange(self.n),
                                      self.dates * 86400)).astype(np.int32)
            rows = np.arange(self.n)
            ids = np.arange(101, dtype=np.int32)[None, :] + events[:, 1:2]
            np.save(panels / "uniform_ids.npy", ids)
            repeat = self.repeat if g != 2 else np.zeros(self.n, bool)
            np.save(prev / "repeat.npy", repeat)
            mult = self.mult * (g + 1)
            inputs[name] = (events, rows, ids, mult)
            ranks = self.old.copy()
            ranks[:, :, -1] = 2 + g
            stats[name] = previous.totals(ranks, mult, blocks(name, events[:, 2]), repeat, 101)
            for mode in report.MODES:
                path = prev / f"{mode}_rank2.npy"
                np.save(path, ranks)
                refs.append(dict(
                    graph=name, panel=mode, events=int(mult.sum()), ppr_lists=self.n,
                    history_sha256=report.digest(events), rows_sha256=report.digest(rows),
                    candidates_sha256=report.digest(ids), rank2_sha256=report.checksum(path),
                ))
            for i, baseline in enumerate(report.BASELINES):
                (report.OUT / name / baseline).mkdir(parents=True)
                for s in report.SEEDS:
                    panels = {}
                    for mode in report.MODES:
                        path = report.rank_path(name, baseline, mode, s)
                        np.save(path, self.extra[i][s])
                        panels[mode] = dict(candidates_sha256=report.digest(ids),
                                            rank2_sha256=report.checksum(path))
                    record = dict(name=name, method=baseline, seed=s, panels=panels)
                    report.marker(name, baseline, s).write_text(json.dumps(record))
        self.enter_patch(report, "load", inputs.__getitem__)
        write_csv(report.PREVIOUS / "audit.csv", refs)
        tables = [previous.tables(mode, stats) for mode in report.MODES]
        for i, stem in enumerate(("seeds", "contrasts")):
            write_csv(report.PREVIOUS / f"{stem}.csv", tables[0][i] + tables[1][i])

    def test_complete_export_preserves_reference_and_equal_graph_macro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(Path(tmp))
            root = report.export()
            self.assertEqual(root, report.OUT)
            self.assertEqual(len(read(root / "audit.csv")), 3 * 2 * 3 * 5)
            self.assertEqual(len(read(root / "contrasts.csv")), 5 * 2 * 3 * 3 * 21)
            self.assertEqual(len(read(root / "corrections.csv")), 5 * 2 * 3 * 6 * 6)
            scores = {r["graph"]: r for r in read(root / "seeds.csv")
                      if (r["panel"], r["method"], r["metric"], r["group"]) ==
                      ("uniform", "flow_counts", "mrr", "all")}
            self.assertAlmostEqual(float(scores["all14"]["mean"]), (1 + 2 / 3 + .5) / 3)
            self.assertAlmostEqual(float(scores["without_taobao"]["mean"]), .75)
            self.assertEqual(scores["all14"]["events"], str(6 * self.mult.sum()))
            refs = read(report.PREVIOUS / "contrasts.csv")
            refs[0]["low"] = 42
            write_csv(report.PREVIOUS / "contrasts.csv", refs)
            with self.assertRaisesRegex(ValueError, "Round 17 mismatch"):
                report.export()

    def test_partial_requires_all_ten_files_and_all_five_completion_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(Path(tmp))
            report.rank_path("Taobao", "craft", "uniform", 4).unlink()
            report.marker("GoogleLocal", "craft", 1).unlink()
            report.rank_path("UCI", "dygformer", "original", 0).unlink()
            with self.assertRaisesRegex(ValueError, "Insufficient complete panels"):
                report.export()
            root = report.export("craft")
            self.assertEqual(root, report.OUT / "partial" / "craft")
            self.assertFalse((report.OUT / "seeds.csv").exists())
            rows = read(root / "seeds.csv")
            self.assertEqual({r["graph"] for r in rows}, {"UCI", "completed", "without_taobao"})
            self.assertEqual({r["method"] for r in rows}, {*report.FROZEN, "craft"})
            self.assertEqual(len(read(root / "contrasts.csv")), 3 * 2 * 3 * 3 * 10)
            self.assertEqual(len(read(root / "audit.csv")), 10)
            progress = read(root / "coverage.csv")
            self.assertEqual([r["graph"] for r in progress if r["included"] == "True"], ["UCI"])
            self.assertEqual(progress[1]["paired_seeds"], "0 1 2 3")
            self.assertEqual(progress[2]["paired_seeds"], "0 2 3 4")

    def test_reject_swapped_marker_or_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(Path(tmp))
            marker = report.marker("UCI", "craft_r", 2)
            record = json.loads(marker.read_text())
            for mismatch in (dict(seed=1), dict(method="dygformer"), dict(name="Taobao"),
                             dict(panels={})):
                marker.write_text(json.dumps({**record, **mismatch}))
                with self.assertRaisesRegex(ValueError, "Invalid completion record"):
                    report.export("craft_r")
            for field in ("candidates_sha256", "rank2_sha256"):
                info = json.loads(json.dumps(record))
                info["panels"]["original"][field] = "bad"
                marker.write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    report.export("craft_r")
            marker.write_text(json.dumps(record))
            np.save(report.PANELS / "UCI/uniform_ids.npy", np.zeros((self.n, 101), np.int32))
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                report.export("craft_r")

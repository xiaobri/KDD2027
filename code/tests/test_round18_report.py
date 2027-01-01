"""Weighted paired reports on the two overlapping partitions of round 18."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round10.stability import crossed
from round17 import report as previous
from round18 import BANDS, METHODS, report


def find(rows: list[dict], **match: object) -> dict:
    row, = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return row


class Round18ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(81)
        n = 37
        self.ranks = rng.integers(2, 43, (n, 5, len(METHODS)), dtype=np.uint8)
        self.ranks[:, :, 0] = self.ranks[:, :1, 0]
        self.mult = rng.integers(1, 5, size=n)
        self.dates = np.repeat([0, 3, 5, 41], [2, 19, 10, 6])
        self.repeat = np.arange(n) % 3 == 0
        self.bands = (np.arange(n) % 4).astype(np.uint8)
        self.ranks[self.bands == 3, :, 0] = 22

    def aggregate(self) -> report.Totals:
        return report.totals(self.ranks, self.mult, self.dates, self.repeat, self.bands, 21)

    def test_two_partitions_match_expanded_events_across_chunks(self) -> None:
        with patch.object(report, "CHUNK", 7):
            totals = self.aggregate()
        masks = [np.ones(len(self.mult), bool), ~self.repeat, self.repeat]
        masks.extend(self.bands == k for k in range(len(BANDS)))
        for group, mask in zip(report.GROUPS, masks, strict=True):
            index = np.repeat(np.flatnonzero(mask), self.mult[mask])
            days, sizes = np.unique(self.dates[index], return_counts=True)
            counts, mass, changes = totals.select(group)
            np.testing.assert_array_equal(counts, sizes)
            sample = self.ranks[index].transpose(0, 2, 1)
            for block, day in enumerate(days):
                r = sample[self.dates[index] == day]
                for m, metric in enumerate((2 / r, r == 2, r <= 20)):
                    np.testing.assert_allclose(mass[block, m], metric.sum(0))
            p, other = sample[:, :1], sample[:, 1:]
            for k, flag in enumerate(((p > 2) & (other == 2), (p == 2) & (other > 2),
                                      other < p, other > p)):
                np.testing.assert_array_equal(changes[..., k], flag.sum(0))

    def test_history_groups_reproduce_all_round17_baselines(self) -> None:
        selected = [METHODS.index(name) for name in ("ppr", "sum8", "fixed", "full")]
        old = previous.totals(self.ranks[:, :, selected], self.mult, self.dates, self.repeat, 21)
        new = self.aggregate()
        for group in previous.GROUPS:
            counts, mass, changes = new.select(group)
            c, m, t = old.select(group)
            np.testing.assert_array_equal(counts, c)
            np.testing.assert_allclose(mass[:, :, selected], m, rtol=1e-14)
            np.testing.assert_array_equal(changes[np.array(selected[1:]) - 1], t)

    @patch.object(report, "DRAWS", 301)
    def test_all_pairs_match_direct_crossed_resampling(self) -> None:
        self.assertEqual(report.DRAWS, 301)
        self.assertEqual(len({frozenset(pair) for pair in report.PAIRS}), 55)
        names = {(METHODS[i], METHODS[j]) for i, j in report.PAIRS}
        self.assertIn(("flow", "counts"), names)
        self.assertTrue(all(("full", arm) in names for arm in METHODS[:-1]))
        graph = (*report.GRAPHS, *report.NAMES).index("coin")
        seeds = np.random.default_rng(1717 + graph).integers(5, size=(report.DRAWS, 5))
        totals = self.aggregate()
        for group in report.GROUPS:
            counts, mass, _ = totals.select(group)
            draws = report.paired_draws("coin", mass, counts)
            for metric in range(len(report.METRICS)):
                delta = np.stack([(mass[:, metric, i] - mass[:, metric, j]).T
                                  for i, j in report.PAIRS])
                ref = crossed(delta, counts, seeds, np.random.default_rng(717 + graph))
                np.testing.assert_allclose(draws[metric], ref, atol=1e-14, rtol=1e-14)

    @patch.object(report, "DRAWS", 101)
    def test_macro_weights_ties_empty_bands_and_pooled_correction_rates(self) -> None:
        ranks = np.full((3, 5, len(METHODS)), 2, np.uint8)
        ranks[0, :, 0] = 3
        ranks[1, :, -1] = 3
        ranks[0, 4, -1] = 4
        dates = np.zeros(3, np.int64)
        repeat = np.array([True, True, False])
        bands = np.array([0, 0, 2], np.uint8)
        first = report.totals(ranks, np.array([5, 3, 1]), dates, repeat, bands, 21)
        second = report.totals(ranks[:1], np.array([45]), dates[:1], repeat[:1], bands[:1], 21)
        scores, pairs, changes = report.tables("uniform", {"UCI": first, "Taobao": second})
        selection = dict(group="low", method="full")
        pooled = find(changes, **selection, graph="all14", seed="mean")
        self.assertEqual((pooled["events"], pooled["corrected"], pooled["broken"]), (53, 40, 3))
        self.assertEqual((pooled["net"], pooled["corrected_rate"], pooled["broken_rate"]),
                         (37, .8, 1.))
        self.assertEqual(find(changes, **selection, graph="Taobao", seed=0)["broken_rate"], "")
        self.assertEqual(find(changes, graph="all14", group="high", method="full",
                              seed=0)["corrected_rate"], "")
        self.assertAlmostEqual(find(scores, **selection, graph="all14", metric="hits1")["mean"],
                               (.5 + .8) / 2)
        self.assertEqual(find(scores, **selection, graph="without_taobao", metric="hits1")["mean"],
                         .5)
        self.assertEqual(find(scores, graph="all14", group="high", method="full",
                              metric="mrr")["graphs"], 1)
        empty = find(pairs, graph="all14", group="zero", metric="mrr", comparison="full-matched")
        self.assertEqual((empty["graphs"], empty["events"], empty["delta"], empty["low"]),
                         (0, 0, "", ""))

    def test_reject_invalid_masks_and_inconsistent_ppr(self) -> None:
        for invalid in (self.bands.astype(np.int32), self.bands[:-1], self.bands + 1):
            with self.assertRaises(ValueError):
                report.totals(self.ranks, self.mult, self.dates, self.repeat, invalid, 21)
        self.ranks[1, 2, 0] = 3 if self.ranks[1, 0, 0] == 2 else 2
        with self.assertRaises(ValueError):
            self.aggregate()

    @patch.object(report, "DRAWS", 101)
    def test_single_panel_cache_and_csv_export_validate_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            for root in old, new:
                (root / "UCI").mkdir(parents=True)
            n = len(self.mult)
            inputs = (np.zeros((n, 3)), np.arange(n), np.zeros((n, 101)), self.mult)
            np.save(old / "UCI/repeat.npy", self.repeat)
            self.ranks[self.bands == 3, :, 0] = 102
            for mode in report.MODES:
                np.save(old / f"UCI/{mode}_rank2.npy", self.ranks[:, :, [0, 1, 2, -1]])
                np.save(new / f"UCI/{mode}_rank2.npy", self.ranks)
                np.save(new / f"UCI/{mode}_group.npy", self.bands)
            with (patch.object(report, "PREVIOUS", old), patch.object(report, "OUT", new),
                  patch.object(report, "PUBLISHED", {"UCI": 1}),
                  patch.object(report, "load", return_value=inputs)):
                report.result("UCI", ("uniform",))
                self.assertFalse(report.current("UCI", "original"))
                report.result("UCI", ("original",))
                report.export()
                for table, rows in (("seeds", 3 * 11), ("contrasts", 3 * 55), ("corrections", 60)):
                    with (new / f"{table}.csv").open() as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 2 * 3 * 7 * rows)
                changed = new / "UCI/uniform_group.npy"
                stamp = (new / "UCI/uniform_stats.npz").stat().st_mtime_ns + 1_000_000_000
                os.utime(changed, ns=(stamp, stamp))
                with self.assertRaises(ValueError):
                    report.read("UCI", "uniform")
                self.ranks[0, 2, -1] += 1
                np.save(new / "UCI/original_rank2.npy", self.ranks)
                with self.assertRaises(AssertionError):
                    report.result("UCI", ("original",))

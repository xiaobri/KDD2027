"""Synthetic round 17/18 panels for the independent export audit."""

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from round17 import report as previous
from round18 import audit, report


class Round18AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(18)
        self.ranks = rng.integers(2, 43, size=(6, 5, 11), dtype=np.uint8)
        self.ranks[:, :, 0] = np.array([2, 3, 6, 22, 2, 8])[:, None]
        self.old = self.ranks[:, :, [0, 1, 2, 10]]
        self.group = np.array([0, 0, 2, 3, 2, 0], np.uint8)
        self.repeat = np.array([True, False, True, True, False, True])
        self.mult = np.array([7, 2, 5, 1, 1, 4], np.int32)

    def test_invalid_panels_and_changed_shared_ranks(self) -> None:
        for bad in (0, 1, 2, 10):
            changed = self.ranks.copy()
            changed[1, 4, bad] = 2 if changed[1, 4, bad] > 2 else 3
            with self.assertRaisesRegex(ValueError, "Changed round 17"):
                audit.summarize(changed, self.old, self.group, self.repeat, self.mult, 21)
        for bad in (3, 4):
            group = self.group.copy()
            group[0] = bad
            with self.assertRaises(ValueError):
                audit.summarize(self.ranks, self.old, group, self.repeat, self.mult, 21)

    def test_weighted_summaries_empty_groups_and_archive(self) -> None:
        dates = np.array([0, 0, 1, 1, 2, 3])
        rows = np.arange(len(dates))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            old, out = root / "round17", root / "round18"
            for folder in (old, out):
                (folder / "UCI").mkdir(parents=True)
            np.save(old / "UCI/repeat.npy", self.repeat)
            ref = old / "UCI/original_rank2.npy"
            np.save(ref, self.old)
            np.save(out / "UCI/original_rank2.npy", self.ranks)
            np.save(out / "UCI/original_group.npy", self.group)
            audit.write_csv(old / "audit.csv", [dict(
                graph="UCI", panel="original", rank2_sha256=audit.checksum(ref),
                candidates_sha256="test", events=self.mult.sum(), ppr_lists=len(rows),
            )])
            before = previous.totals(self.old, self.mult, dates, self.repeat, 21)
            after = report.totals(self.ranks, self.mult, dates, self.repeat, self.group, 21)
            with patch.object(previous, "DRAWS", 20), patch.object(report, "DRAWS", 20):
                audit.write_csv(old / "seeds.csv", previous.tables("original", {"UCI": before})[0])
                tables = report.tables("original", {"UCI": after})
            for name, table in zip(("seeds", "contrasts", "corrections"), tables, strict=True):
                audit.write_csv(out / f"{name}.csv", table)
            inputs = (None, rows, np.zeros((len(rows), 21)), self.mult)
            with patch.multiple(audit, PREVIOUS=old, OUT=out, PUBLISHED=("UCI",),
                                MODES=("original",), __file__=str(out / "audit.py")), \
                    patch.object(audit, "load", return_value=inputs):
                audit.audit()
                (out / "figures").mkdir()
                for path in (root / "ROUND18.md", out / "README.md", out / "PLAN.md",
                             out / "figures/example.png", out / "figures/example.pdf",
                             out / "ROUND18.pdf"):
                    path.write_bytes(b"test")
                (out / "ROUND18.md").write_text("![Example](figures/example.png)")
                audit.package()
                with ZipFile(out / "round18-results.zip") as z:
                    self.assertIn("figures/example.png", z.namelist())
                    self.assertIn("figures/example.pdf", z.namelist())
                    self.assertIn("ROUND18.pdf", z.namelist())
                    self.assertIn(b"figures/example.png", z.read("ROUND18.md"))
                    for line in z.read("SHA256SUMS").decode().splitlines():
                        digest, name = line.split("  ")
                        self.assertEqual(sha256(z.read(name)).hexdigest(), digest)
                # A group-level error for a new method must fail even if all
                # four inherited methods still match round 17.
                row = next(r for r in tables[0] if r["method"] == "matched" and r["group"] == "low")
                row["seed_4"] += .1
                audit.write_csv(out / "seeds.csv", tables[0])
                with self.assertRaisesRegex(ValueError, "seed_4"):
                    audit.audit()

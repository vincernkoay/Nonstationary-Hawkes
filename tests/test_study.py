"""Check the research tables independently of raw-data availability."""

import csv
from pathlib import Path
import unittest

import numpy as np

from diagnostics import blocks
from sensitivity import coarsen


def records(name):
    path = Path(__file__).resolve().parents[1] / "results" / f"{name}.csv"
    with path.open() as stream:
        return list(csv.DictReader(stream))


class StudyTest(unittest.TestCase):
    def test_millisecond_boundaries(self):
        t = np.array([0.999, 1.0, 1.001, 1.005, 1.006])
        np.testing.assert_allclose(coarsen(t, 5), [0.995, 1.0, 1.005])

    def test_blocks_preserve_pairs(self):
        gains = np.array([-1.0, 2.0, 3.0])
        counts = np.array([10, 5, 1])
        # Wrapping all three days keeps the aggregate invariant to the start.
        np.testing.assert_allclose(blocks(gains, counts, 3), [3 / 16, 3 / 16])

    def test_session_alignment(self):
        hourly = records("hourly")
        manifest = records("manifest")
        self.assertEqual(len(manifest), 31)
        for day, row in enumerate(manifest, 1):
            hours = [r for r in hourly if int(r["day"]) == day]
            self.assertEqual(len(hours), 24)
            self.assertEqual(sum(int(r["events"]) for r in hours), int(row["distinct_ms"]))

    def test_scores_match_day_totals(self):
        daily = records("daily")
        for row in records("scores"):
            subset = [
                r
                for r in daily
                if r["model"] == row["model"]
                and ((int(r["day"]) <= 10) == (row["window"] == "initial"))
            ]
            count = sum(int(r["events"]) for r in subset)
            self.assertEqual(count, int(row["events"]))
            for field in ("ll_per_event", "share_under_01"):
                pooled = sum(int(r["events"]) * float(r[field]) for r in subset) / count
                self.assertAlmostEqual(pooled, float(row[field]), places=10)

    def test_extension_reconciliation(self):
        extension = [r for r in records("paired") if int(r["day"]) >= 11]
        delta = np.array([float(r["delta"]) for r in extension])
        weights = [int(r["events"]) for r in extension]
        row = next(r for r in records("calendar") if r["group"] == "all")
        self.assertEqual(int(row["wins"]), sum(delta > 0))
        self.assertAlmostEqual(np.average(delta, weights=weights), float(row["event_weighted"]))
        original = next(
            r
            for r in records("sensitivity")
            if r["resolution_ms"] == "1" and r["grid"] == "default"
        )
        self.assertAlmostEqual(
            float(row["event_weighted"]), float(original["delta_ll_per_event_jan11_31"])
        )

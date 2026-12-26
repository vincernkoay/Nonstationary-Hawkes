"""Paired evaluation of the two Hawkes fits and descriptive market statistics."""

import csv
from datetime import date

import numpy as np

from research import OUT, load, save


def blocks(gain, counts, width, seed=3721, draws=10000):
    """Resample the same circular day blocks for both models, holding fits fixed."""
    n = len(counts)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + width - 1) // width, 1))
    idx = ((starts + np.arange(width)) % n).reshape(draws, -1)[:, :n]
    scores = (gain * counts)[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return np.quantile(scores, [0.025, 0.975])


def paired():
    with (OUT / "daily.csv").open() as f:
        records = {(int(row["day"]), row["model"]): row for row in csv.DictReader(f)}
    rows = []
    for day in range(8, 32):
        flat, hourly = (records[day, m] for m in ("Hawkes", "Hourly Hawkes"))
        delta = float(hourly["ll_per_event"]) - float(flat["ll_per_event"])
        rows.append(
            dict(
                day=day,
                events=int(flat["events"]),
                weekend=int(date(2024, 1, day).weekday() >= 5),
                delta=delta,
            )
        )
    save("paired", rows)
    counts = np.array([r["events"] for r in rows[3:]])
    diff = np.array([r["delta"] for r in rows[3:]])
    weekend = np.array([r["weekend"] for r in rows[3:]], bool)
    stats = []
    for group, sel in [
        ("all", np.ones(len(diff), bool)),
        ("weekday", ~weekend),
        ("weekend", weekend),
    ]:
        stats.append(
            dict(
                group=group,
                days=sel.sum(),
                events=counts[sel].sum(),
                wins=sum(diff[sel] > 0),
                event_weighted=np.average(diff[sel], weights=counts[sel]),
                equal_days=diff[sel].mean(),
            )
        )
    save("calendar", stats)
    intervals = []
    for width in (1, 3, 7):
        lo, hi = blocks(diff, counts, width)
        intervals.append(dict(block_days=width, low=lo, high=hi))
    save("bootstrap", intervals)


def describe(days):
    rows = []
    for day, t in enumerate(days, 1):
        counts = np.histogram(t, bins=np.arange(25) * 3600)[0]
        rows.extend(dict(day=day, hour=i, events=n) for i, n in enumerate(counts))
    save("hourly", rows)
    stats = []
    for label, subset in [
        ("training", days[:7]),
        ("initial", days[7:10]),
        ("extension", days[10:]),
    ]:
        gaps = np.concatenate([np.diff(t) for t in subset])
        stats.append(
            dict(
                window=label,
                median_sec=np.median(gaps),
                p90_sec=np.quantile(gaps, 0.9),
                share_under_100ms=np.mean(np.rint(1000 * gaps) < 100),
            )
        )
    save("gaps", stats)


if __name__ == "__main__":
    paired()
    describe(load("market.npz") + load("extension.npz"))

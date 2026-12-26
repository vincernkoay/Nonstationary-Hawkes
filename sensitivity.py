"""Refit both Hawkes specifications as event resolution and decay grid change.

Run after fetch.py. Positive deltas favor the hourly model. Each comparison
uses the same events for both fits. Coarsening changes the event definition,
so absolute likelihoods at different resolutions would not be comparable.
"""

import csv
from pathlib import Path

import numpy as np

from model import DEFAULT_GRID, Array, Model, fit

FINE_GRID = tuple(sorted((*DEFAULT_GRID, 2.0, 5.0, 15.0, 20.0, 50.0)))
GRIDS = {
    "default": DEFAULT_GRID,
    "fixed_20": (20.0,),
    "fine": FINE_GRID,
    "fine_without_15": tuple(beta for beta in FINE_GRID if beta != 15.0),
}
DAY_SECONDS = 86_400


def load_days(path: str, count: int) -> list[Array]:
    """Load sessions in chronological order, independent of ZIP member order."""
    with np.load(path) as data:
        if len(data.files) != count:
            raise ValueError(f"Expected {count} sessions in {path}")
        return [data[f"arr_{i}"] for i in range(count)]


def coarsen(day: Array, resolution_ms: int) -> Array:
    """Floor to the left edge of each occupied interval and collapse ties."""
    # Restore integer timestamps first. Flooring floats can move events across
    # exact boundaries, e.g. in Python 1.005 * 1000 is just below 1005.
    ms = np.rint(day * 1000).astype(np.int64)
    return np.unique(ms // resolution_ms) * resolution_ms / 1000


def gain(constant: Model, hourly: Model, days: list[Array]) -> float:
    """Pooled incremental log likelihood, in nats per observed event."""
    improvement = sum(hourly.evaluate(t)[0] - constant.evaluate(t)[0] for t in days)
    return improvement / sum(map(len, days))


def compare(days: list[Array], resolution_ms: int, grid_label: str) -> dict:
    """Profile decay separately for both models on the first seven days."""
    grid = GRIDS[grid_label]
    sessions = [coarsen(t, resolution_ms) for t in days]
    train, test, extension = sessions[:7], sessions[7:10], sessions[10:]
    constant = fit(train, DAY_SECONDS, bins=1, grid=grid)
    hourly = fit(train, DAY_SECONDS, bins=24, grid=grid)
    return {
        "resolution_ms": resolution_ms,
        "grid": grid_label,
        "constant_beta": constant.beta,
        "constant_eta": constant.eta,
        "hourly_beta": hourly.beta,
        "hourly_eta": hourly.eta,
        "events_jan08_10": sum(map(len, test)),
        "events_jan11_31": sum(map(len, extension)),
        "delta_ll_per_event_jan08_10": gain(constant, hourly, test),
        "delta_ll_per_event_jan11_31": gain(constant, hourly, extension),
    }


def main() -> None:
    days = load_days("market.npz", 10) + load_days("extension.npz", 21)
    rows = [compare(days, ms, "default") for ms in (1, 5, 10, 50)]
    rows.append(compare(days, 1, "fine"))
    # Check whether removing a single shared candidate changes the comparison.
    rows.append(compare(days, 1, "fine_without_15"))
    rows.append(compare(days, 1, "fixed_20"))
    output = Path("results/sensitivity.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(output.read_text(), end="")


if __name__ == "__main__":
    main()

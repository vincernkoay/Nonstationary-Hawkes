"""Chronological comparison, training-day influence and parametric recovery."""

from pathlib import Path
import csv

import numpy as np
from scipy.stats import kstest
from model import Model, fit, simulate, DEFAULT_GRID

OUT = Path("results")
DAY = 86400
SPECS = {
    "Poisson": (1, ()),
    "Hourly Poisson": (24, ()),
    "Hawkes": (1, DEFAULT_GRID),
    "Hourly Hawkes": (24, DEFAULT_GRID),
}
WINDOWS = {"initial": slice(0, 3), "extension": slice(3, 24)}


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path) as sample:
        return [sample[f"arr_{i}"] for i in range(len(sample.files))]


def compare(train, test):
    """Lock all parameters before computing any daily scores."""
    fitted = {name: fit(train, DAY, bins, grid) for name, (bins, grid) in SPECS.items()}
    summary, daily, rates, qq = [], [], [], []
    for name, model in fitted.items():
        rates.extend(
            dict(model=name, hour=i, mu=mu)
            for i, mu in enumerate(np.broadcast_to(model.mu, (24,)))
        )
        scores, gaps = zip(*(model.evaluate(t) for t in test))
        daily.extend(
            dict(
                model=name,
                day=i,
                events=len(gap),
                ll_per_event=ll / len(gap),
                share_under_01=np.mean(gap <= 0.1),
                lag1=np.corrcoef(gap[:-1], gap[1:])[0, 1],
            )
            for i, (ll, gap) in enumerate(zip(scores, gaps), 8)
        )
        for label, window in WINDOWS.items():
            z = np.concatenate(gaps[window])
            # Pair only complete, adjacent waiting times within a session.
            a = np.concatenate([r[:-1] for r in gaps[window]])
            b = np.concatenate([r[1:] for r in gaps[window]])
            summary.append(
                dict(
                    model=name,
                    window=label,
                    events=len(z),
                    eta=model.eta,
                    beta=model.beta if model.eta else "",
                    ll_per_event=sum(scores[window]) / len(z),
                    ks=kstest(z, "expon").statistic,
                    lag1=np.corrcoef(a, b)[0, 1],
                    mean_z=z.mean(),
                    share_under_01=np.mean(z <= 0.1),
                )
            )
            probs = np.arange(1, 100) / 100
            qq.extend(
                dict(model=name, window=label, p=p, expected=-np.log1p(-p), observed=q)
                for p, q in zip(probs, np.quantile(z, probs))
            )
    for name, rows in zip(["scores", "daily", "rates", "quantiles"], [summary, daily, rates, qq]):
        save(name, rows)


def influence(train, test):
    """Refit on six days at a time. These overlapping fits measure sensitivity."""
    rows = []
    for i in range(7):
        subset = train[:i] + train[i + 1 :]
        for name, (bins, grid) in SPECS.items():
            m = fit(subset, DAY, bins, grid)
            ll = [m.evaluate(t)[0] for t in test]
            rows.append(
                dict(
                    omitted=i + 1,
                    model=name,
                    noon_mu=m.mu[12 % bins],
                    beta=m.beta if m.eta else "",
                    **{label: sum(ll[s]) / sum(map(len, test[s])) for label, s in WINDOWS.items()},
                )
            )
    save("influence", rows)


def recovery():
    truth = Model([0.15, 0.28, 0.12, 0.20], 0.45, 10.0, 3600.0)
    rng = np.random.default_rng(1701)
    rows = []
    for rep in range(50):
        m = fit([simulate(truth, rng) for _ in range(7)], truth.duration, 4)
        rows.append(
            dict(rep=rep + 1, eta=m.eta, beta=m.beta, **{f"mu{i}": x for i, x in enumerate(m.mu)})
        )
    save("recovery", rows)


def main():
    OUT.mkdir(exist_ok=True)
    sample = load("market.npz")
    train, test = sample[:7], sample[7:] + load("extension.npz")
    if len(train) != 7 or len(test) != 24:
        raise ValueError("Expected 31 UTC sessions. Run python fetch.py")
    compare(train, test)
    recovery()
    influence(train, test)


if __name__ == "__main__":
    main()

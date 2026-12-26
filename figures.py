"""Draw all research exhibits from committed CSV files, without raw data."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import PercentFormatter
import numpy as np

INK, TEAL, RUST, MUTED, GRID = "#133453", "#008479", "#C4522F", "#48627A", "#DBE4E8"
OUT = Path("figures")
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def data(table, field, **filters):
    with open(f"results/{table}.csv") as f:
        return np.array(
            [
                float(r[field])
                for r in csv.DictReader(f)
                if all(r[k] == v for k, v in filters.items())
            ]
        )


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=190)
    plt.close(fig)


def comparison():
    fig, ax = plt.subplots(figsize=(9.4, 3.55))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.77, bottom=0.15)
    x = data("paired", "day")
    y = 1000 * data("paired", "delta")
    fig.text(0.065, 0.902, "Does the hourly baseline improve the fit?", weight="bold", size=15)
    fig.text(
        0.065,
        0.82,
        "Hourly minus constant Hawkes   /   log likelihood in nats per 1,000 events   /   January 2024, UTC",
        color=MUTED,
    )
    for start in (13, 20, 27):
        ax.axvspan(start - 0.5, start + 1.5, color="#EDF1F5", zorder=0)
        ax.text(start + 0.5, 18, "Sat–Sun", ha="center", fontsize=8, color=MUTED)
    ax.bar(x, y, width=0.7, color=np.where(y > 0, TEAL, RUST))
    ax.axhline(0, color=INK, lw=0.9)
    ax.axvline(10.5, color=MUTED, ls="--", lw=0.9)
    ax.text(9, 18.3, "Initial", ha="center", weight="bold", size=8.5)
    ax.text(11.56, 18.3, "Extension", ha="center", weight="bold", size=8.5)
    ax.set(xlim=(7.45, 31.55), ylim=(-16.5, 20.8), xticks=x, yticks=[-15, -10, -5, 0, 5, 10, 15])
    ax.tick_params(axis="x", pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "daily")


def activity():
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.89, bottom=0.14)
    cm = LinearSegmentedColormap.from_list(
        "activity", ["#f1f5f6", "#a5d9d0", "#279787", "#155270", "#10283d"]
    )
    counts = data("hourly", "events").reshape(31, 24).T
    im = ax.imshow(
        counts, aspect="auto", cmap=cm, norm=LogNorm(100, 30000), extent=(0.5, 31.5, 24, 0)
    )
    c = fig.colorbar(im, ax=ax, pad=0.025, aspect=22)
    c.set_ticks(
        [100, 300, 1000, 3000, 10000, 30000], labels=["100", "300", "1k", "3k", "10k", "30k"]
    )
    c.ax.minorticks_off()
    c.outline.set_visible(False)
    for x in [7.5, 10.5]:
        ax.axvline(x, color="white", lw=2)
    for x, name in [(4, "Training"), (9, "Initial"), (21, "Extension")]:
        ax.text(x, -0.85, name, ha="center", weight="bold", size=10)
    ax.add_patch(plt.Rectangle((2.5, 12), 1, 1, lw=1.8, ec=RUST, fill=False))
    ax.set(
        xticks=np.arange(1, 32, 2),
        yticks=np.arange(0, 25, 4),
        ylabel="UTC hour",
        xlabel="Day in January 2024",
    )
    save(fig, "activity")


def baselines():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1))
    fig.subplots_adjust(left=0.066, right=0.987, wspace=0.22, top=0.83, bottom=0.19)
    for ax, name in zip(axes, ["Poisson", "Hawkes"]):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for model, color, ls, label in [
            (name, INK, "--", "Constant"),
            ("Hourly " + name, TEAL, "-", "Hourly"),
        ]:
            ax.stairs(
                data("rates", "mu", model=model),
                np.arange(25),
                baseline=None,
                lw=2,
                color=color,
                linestyle=ls,
                label=label,
            )
        ax.set(
            xlim=(0, 24),
            xticks=np.arange(0, 25, 4),
            xlabel="UTC hour",
            title=name + "   /   events per second",
        )
        ax.set_ylim(0, 1.27 if name == "Poisson" else 0.32)
        ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "baselines")


def calibration():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25))
    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.22, top=0.83, bottom=0.19)
    for ax, window, title in zip(
        axes, ["initial", "extension"], ["8–10 January", "11–31 January"]
    ):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axhline(0, color=MUTED, lw=1)
        for name, color, ls in [("Hourly Hawkes", TEAL, "-"), ("Hawkes", INK, "--")]:
            obs = data("quantiles", "observed", window=window, model=name)
            p = data("quantiles", "p", window=window, model=name)
            u = -np.expm1(-obs)
            ax.plot(
                u,
                p - u,
                color=color,
                ls=ls,
                lw=2.2 if ls == "-" else 1.3,
                label="Constant" if name == "Hawkes" else "Hourly",
            )
        ax.set(
            ylim=(-0.025, 0.19),
            xlim=(0, 1),
            title=title,
            xlabel="Model probability",
            yticks=[0, 0.05, 0.1, 0.15],
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper left" if window == "initial" else "upper right", fontsize=8.5)
    save(fig, "calibration")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for plot in (comparison, activity, baselines, calibration):
        plot()

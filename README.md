# Non-stationary Hawkes processes in financial markets

[**Read the six-page paper**](paper/report.pdf) · [Explore the notebooks](notebooks/) · [Inspect the estimates](results/scores.csv) · [![Tests](https://github.com/vincernkoay/nonstationary-hawkes/actions/workflows/test.yml/badge.svg)](https://github.com/vincernkoay/nonstationary-hawkes/actions/workflows/test.yml)

**After a burst of trades, does knowing the hour still help predict when the next trade arrives?**

On Binance ETH/BTC data from January 2024, the answer was **a little**. Adding self-excitation to a constant Poisson model improved the held-out log likelihood by 1.525 nats per event on January 11–31. Letting the Hawkes background vary by hour added just 0.00504. The latter gain came mainly on weekdays.

[![Daily difference in held-out log likelihood for the hourly and constant Hawkes models. The hourly model wins on 13 of the 21 extension days.](figures/daily.png)](results/paired.csv)

## What changed across days?

The hourly model won on **12 of 15 weekdays** and **one of six weekend days** during the extension. This split emerged after looking at the scores. Three weekends give little evidence about how well that pattern will travel to another month.

| Held-out log likelihood, nats per event ↑ | Jan 8–10 | Jan 11–31 |
|:---|---:|---:|
| Poisson | −1.37779 | −1.70649 |
| Hourly Poisson | −1.41308 | −1.71086 |
| Constant-background Hawkes | −0.01633 | −0.18198 |
| **Hourly Hawkes** | **−0.01239** | **−0.17695** |
| **Increment from the hourly Hawkes baseline** | **+0.00394** | **+0.00504** |

Scores divide the full point-process log likelihood by event count. Time is measured in seconds. Differences use unrounded values. The first comparison used January 1–10. The later extension kept all parameters fixed.

## Where the fit breaks down

- **Short waits.** In the extension, 20.91% of hourly Hawkes rescaled waits were at most 0.1. A well-calibrated continuous model predicts 9.52%. The [residuals](figures/calibration.png) also retain positive serial correlation.
- **An influential hour.** January 3 supplied 82% of the training week's events between noon and 13:00 UTC. [Leaving that date out](results/influence.csv) reduced the estimated noon background from 0.289 to 0.158 events per second.
- **Decay selection.** Removing one candidate from a finer grid made the models select different decay rates and [reversed the initial ranking](results/sensitivity.csv). Fixing both rates at 20 per second restored the hourly advantage.
- **Dependence.** Counting every event as independent would overstate the evidence. A paired [three-day block bootstrap](results/bootstrap.csv) gives a central 95% range of +0.00081 to +0.00846 nats per event for the extension, conditional on the fitted models.

## Experiment

[Binance's public archives](https://github.com/binance/binance-public-data) contain 1,645,311 aggregate trades in this sample. One event is one occupied millisecond, yielding **1,417,735 event times**. The [manifest](results/manifest.csv) records daily checksums and counts. Raw files stay local.

The model combines a recurring UTC background rate with exponentially decaying excitation from earlier arrivals.

$$
\\lambda(t) = \\mu_{b(t)} + \\eta \\sum_{t_i < t} \\beta e^{-\\beta(t-t_i)}
$$

One or 24 bins determine the background. Setting the branching ratio to zero gives the Poisson controls. [The estimator](model.py) evaluates the event history in linear time for each decay candidate, optimizes the other parameters with analytic gradients, and selects decay on training likelihood alone. State crosses hourly boundaries and resets at UTC midnight.

| Period in January 2024 | Events | Role |
|:---|---:|:---|
| 1–7 | 223,244 | Fit the four models |
| 8–10 | 251,016 | Initial held-out comparison |
| 11–31 | 943,475 | Follow-up with the original fits |

The study measures event timing on one venue. It does not evaluate price forecasts, execution quality or investment returns.

## Reproduce

Use Python 3.12. Run commands from the repository root. The tests and chart build work offline once dependencies are installed.

```bash
git clone https://github.com/vincernkoay/nonstationary-hawkes.git
cd nonstationary-hawkes
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python figures.py
```

To regenerate the estimates, download the 31 public archives, verify their SHA-256 checksums and run the experiments in order. No API key is required.

```bash
python fetch.py
python research.py
python diagnostics.py
python sensitivity.py
python figures.py
```

To rebuild the [paper source](paper/report.tex), use `make report` with TeX Live, Palatino, Helvetica and latexmk installed. `make all` runs the full pipeline, including downloads and tests. The paper's prose and rounded tables describe the committed sample. Review them if the inputs or model change.

## Worked examples

The notebooks include executed cells and figures. For an interactive session, run `python -m pip install -e ".[notebooks]"` and `jupyter lab` after fetching the data.

| Notebook | Question |
|:---|:---|
| [01 · Event data](notebooks/01_exploratory_analysis.ipynb) | Can a single burst distort an hourly average? |
| [02 · Estimation](notebooks/02_model_estimation.ipynb) | How does the likelihood account for quiet intervals? |
| [03 · Evaluation](notebooks/03_model_comparison.ipynb) | Why does a higher score coexist with poor timing calibration? |
| [04 · Robustness](notebooks/04_robustness.ipynb) | Can the estimator recover known parameters across 50 simulations? |

[Research discussion guide](docs/interview.md) · [Practitioner reports that informed the figures](docs/references.md) · [Test suite](tests/)

The implementation, analysis and documentation were developed with AI assistance. The code, data provenance and validation checks are available for independent review.

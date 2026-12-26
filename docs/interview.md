# Research discussion guide

[Project overview](../README.md) · [Model](../model.py) · [Worked examples](../notebooks/02_model_estimation.ipynb)

## The finding in one minute

The experiment asks whether the UTC hour helps explain when ETH/BTC market events arrive after accounting for recent arrivals. Each event is a distinct occupied millisecond in Binance's aggregate trade feed.

On 8–10 January, adding self-excitation to a constant-rate Poisson model improves log likelihood by **1.361 nats per event**. Allowing an hourly background on top of that adds **0.00394**. This much smaller improvement persists in aggregate over 11–31 January at **0.00504**, with wins on 13 of 21 days. The hourly model still misses residual dependence, and changing the candidate decay rates can reverse the early comparison.

That is evidence for clustering and tentative evidence for a recurring hourly pattern in this sample. The experiment scores event times. It makes no inference about price direction or returns.

## Questions to work through

### 1. Why use four models?

A time-varying baseline alone can produce groups of short waits. Conversely, a constant-background Hawkes model can infer too much self-excitation if the background truly varies. Crossing a flat or hourly baseline with absent or exponential excitation separates two incremental questions. The most informative comparison for the title is **hourly Hawkes versus constant-background Hawkes**.

### 2. What is non-stationary here?

The background rate repeats every day but changes across the 24 UTC hours. An arbitrary time shift changes that rate. A constant-background Hawkes model with a subcritical kernel admits a stationary version with suitable prehistory. Our finite-day implementation starts empty, so even that comparison model has a transient at midnight. Neither excitation strength nor decay varies by hour.

### 3. How do you interpret the parameters?

For $h(u)=\eta\beta e^{-\beta u}$ at positive lags, the integral over all future time is $\eta$. Under the branching representation, one arrival produces an expected $\eta$ direct children. The expected cluster size including its root is $1/(1-\eta)$ on an unrestricted horizon. The mean direct-child delay is $1/\beta$. With $\beta=10$ per second, the added intensity halves in about 69 ms.

A fitted $\eta$ near 0.5 is a property of the model and observation convention. It does not establish that half of actual orders were caused by earlier orders.

### 4. What keeps evaluation fast?

At arrival $i$, record the predictable history **before** its own jump. For the unscaled kernel sum,

$$
H_1=0,\qquad H_i=(H_{i-1}+\beta)\exp[-\beta(t_i-t_{i-1})].
$$

A direct sum over earlier events costs quadratic time. The recurrence costs one pass per decay candidate. With $N$ events and $K$ bins, each subsequent objective and gradient evaluation costs $O(N+K)$. The implementation caches $O(N+K)$ values and reuses them during optimization.

### 5. Why integrate through the end of the day?

The absence of events is informative. For an event at $t_i$, excitation contributes $\eta(1-\exp[-\beta(T-t_i)])$ to the integrated intensity up to the close $T$. Truncating the day at the last event loses the observed quiet interval. Giving each event its entire infinite-horizon kernel mass overcharges late arrivals.

Reproduce the two-event example in [notebook 2](../notebooks/02_model_estimation.ipynb). Explain why a change in the hourly baseline between its two arrivals leaves the history intact.

### 6. How does fitting avoid leakage?

Only 1–7 January enter estimation. For each decay candidate, the negative log likelihood is convex in the background levels and branching ratio. The optimizer uses analytic gradients, a positive baseline floor, and a branching ratio bounded between 0 and 0.999. The best **training** likelihood selects decay for each Hawkes model. Test-day arrivals update history as they occur while parameters stay fixed. The later January extension is a follow-up on the same asset and month.

### 7. Why can log likelihood and the KS distance disagree?

The log likelihood rewards intensity at arrivals and penalizes integrated intensity. A KS distance measures the largest discrepancy in the marginal CDF of integrated waits. Neither a good marginal fit nor a better relative score guarantees independent residuals.

On 11–31 January, hourly Hawkes residuals average 0.855, with lag-one correlation about 0.206. The ideal values are one and zero. Distinct timestamps remain rounded to milliseconds, so the continuous-time model is approximate. See [scoring and residuals](../notebooks/03_model_comparison.ipynb).

### 8. Which result would you challenge first?

Look at 3 January from 12:00 to 13:00 UTC. This hour provides about 82% of the week's events in that slot. Omitting that day cuts the fitted hourly Hawkes noon background from 0.289 to 0.158 events per second. The early hourly gain falls from 0.00394 to 0.00258. This is an influence calculation on overlapping samples.

Then inspect [decay sensitivity](../results/sensitivity.csv). Removing 15 per second from the finer grid causes the two models to choose different decay rates, reversing the initial ranking. The comparison then combines a change in background with a change in kernel. Fixing both decays at 20 per second restores a positive gain of 0.00306 nats per event for the hourly model.

### 9. Are a million observations enough for inference?

Closely spaced arrivals share history. The extension covers 21 days and only six weekend days. Resampling paired day blocks preserves within-day dependence and some cross-day structure. The [block results](../results/bootstrap.csv) condition on a fixed training fit. They omit training uncertainty and cannot represent regimes absent from this month. The weaker weekend results are exploratory.

### 10. What would you do next?

Choose a shared decay protocol and a new month before inspecting further outcomes. Compare a smoother periodic background with the 24-bin baseline, then test whether adding a slower kernel component reduces residual correlation. Keep the same event definition, chronological splits, and scoring rule. Report both daily and pooled differences.

## Three checks to reproduce without notes

1. At $\eta=0$, derive the per-bin Poisson estimate by dividing the count by total exposure. Explain what the implementation does in an empty bin.
2. Simulate seven hourly paths using [notebook 4](../notebooks/04_robustness.ipynb). Move the true decay off the grid. Explain the change in recovered branching ratios.
3. Reconstruct the extension's pooled gain from [daily event counts and differences](../results/paired.csv). Explain why its value differs from the simple average of the 21 daily differences.

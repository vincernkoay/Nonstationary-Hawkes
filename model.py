"""Exponential Hawkes processes with piecewise-constant background rates.

The history is empty at the start of each session. Times and duration have the
same units. Baselines and beta are rates in inverse time, and eta is unitless.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

Array = NDArray[np.float64]
Indices = NDArray[np.intp]
DEFAULT_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
RATE_FLOOR = 1e-9
MAX_ETA = 0.999


def _positive(value: float, name: str) -> float:
    """Require a finite positive rate or time scale."""
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _times(values: ArrayLike, duration: float) -> Array:
    """Validate an event stream without silently sorting or discarding ties."""
    times = np.asarray(values, dtype=float)
    if (
        times.ndim != 1
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or np.any((times < 0) | (times >= duration))
    ):
        raise ValueError("Expected strictly increasing finite times in [0, duration)")
    return times


def _bin_indices(times: Array, duration: float, bins: int) -> Indices:
    """Assign events to left-closed bins, guarding against endpoint roundoff."""
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    return np.minimum((times / (duration / bins)).astype(np.intp), bins - 1)


def _history(times: Array, duration: float, beta: float) -> tuple[Array, float]:
    """Compute the pre-event kernel and its exposure through session close."""
    # Between arrivals all contributions decay by the same factor. Record the
    # predictable intensity before adding the jump from the current event.
    history = np.zeros_like(times)
    state = 0.0
    for i, decay in enumerate(np.exp(-beta * np.diff(times)), start=1):
        state = (state + beta) * decay
        history[i] = state
    area = -np.expm1(-beta * (duration - times)).sum()
    return history, float(area)


def features(
    t: ArrayLike, T: float, bins: int, beta: float
) -> tuple[Indices, Array, float]:
    """Return bin IDs, pre-event kernel values, and integrated kernel for eta=1.

    The recurrence runs in O(N) time and space for N distinct arrivals in [0, T).
    The area includes the no-event interval after the final observation.
    """
    duration = _positive(T, "duration")
    times = _times(t, duration)
    k = _bin_indices(times, duration, bins)
    h, area = _history(times, duration, _positive(beta, "beta"))
    return k, h, area


@dataclass(frozen=True, eq=False)
class Model:
    """Hawkes model with equally spaced baseline bins and exponential decay.

    For bin k the intensity is mu[k] + eta * sum(beta * exp(-beta * lag)),
    where the sum includes only earlier events. The kernel integrates to eta
    on the infinite horizon. Setting eta=0 gives a Poisson process.
    """

    mu: Array
    eta: float
    beta: float
    duration: float

    def __post_init__(self) -> None:
        """Copy the baseline and enforce the subcritical parameter domain."""
        rates = np.array(self.mu, dtype=float, copy=True)
        if (
            rates.ndim != 1
            or rates.size == 0
            or not np.isfinite(rates).all()
            or np.any(rates < 0)
        ):
            raise ValueError("mu must be a nonempty vector of finite nonnegative rates")
        if not 0 <= self.eta < 1:
            raise ValueError("eta must be in [0, 1)")
        _positive(self.duration, "duration")
        _positive(self.beta, "beta")
        rates.setflags(write=False)
        object.__setattr__(self, "mu", rates)

    def evaluate(self, times: ArrayLike) -> tuple[float, Array]:
        """Return session log likelihood and compensator increments to events.

        The first residual starts at zero time. The right-censored final gap
        contributes to the score but is not a complete residual. An arrival
        at zero intensity has log likelihood minus infinity.
        """
        t = _times(times, self.duration)
        width = self.duration / len(self.mu)
        k = _bin_indices(t, self.duration, len(self.mu))
        cumulative = np.r_[0.0, np.cumsum(self.mu) * width]
        base = cumulative[k] + self.mu[k] * (t - k * width)
        increments = np.diff(base, prepend=0.0)

        if self.eta:
            h, area = _history(t, self.duration, self.beta)
            intensity = self.mu[k] + self.eta * h
            # Integrate the post-jump state across each gap directly. Using
            # expm1 retains precision when the arrival gap is very small.
            mass = -np.expm1(-self.beta * np.diff(t))
            increments[1:] += self.eta * (1.0 + h[:-1] / self.beta) * mass
        else:
            intensity = self.mu[k]
            area = 0.0
        with np.errstate(divide="ignore"):
            score = np.log(intensity).sum() - cumulative[-1] - self.eta * area
        return float(score), increments


def _objective(
    x: Array, rates: Array, exposure: float, k: Indices, h: Array, area: float
) -> tuple[float, Array]:
    """Negative log likelihood and gradient in scaled baseline coordinates."""
    mu = x[:-1] * rates
    intensity = mu[k] + x[-1] * h
    inv = 1.0 / intensity
    loss = exposure * mu.sum() + x[-1] * area - np.log(intensity).sum()
    d_mu = exposure - np.bincount(k, weights=inv, minlength=len(rates))
    gradient = np.r_[d_mu * rates, area - (h * inv).sum()]
    return float(loss), gradient


def fit(
    days: Iterable[ArrayLike],
    T: float,
    bins: int = 24,
    grid: Iterable[float] = DEFAULT_GRID,
) -> Model:
    """Maximize training likelihood over sessions of common duration T.

    Select beta by profiling over grid. For fixed beta the negative log
    likelihood is convex in the background rates and eta. L-BFGS-B uses an
    analytic gradient and constrains eta to [0, 0.999]. Baselines are floored
    at 1e-9 per time unit to keep scores finite in unseen bins.

    An empty grid selects the closed-form Poisson fit. Empty sessions count
    towards exposure. State crosses bin boundaries but resets between days.
    """
    duration = _positive(T, "duration")
    sessions = [_times(day, duration) for day in days]
    if not sessions:
        raise ValueError("At least one training session is required")
    k = np.concatenate([_bin_indices(day, duration, bins) for day in sessions])
    exposure = len(sessions) * duration / bins
    rates = np.maximum(np.bincount(k, minlength=bins) / exposure, RATE_FLOOR)
    decays = tuple(_positive(beta, "beta") for beta in grid)
    if not decays or not k.size:
        return Model(rates, 0.0, decays[0] if decays else 1.0, duration)

    # Empirical rates put baseline multipliers on the same scale as eta.
    start = np.r_[np.maximum(0.5, RATE_FLOOR / rates), 0.5]
    bounds = [(RATE_FLOOR / rate, None) for rate in rates] + [(0.0, MAX_ETA)]
    best_loss = np.inf
    for beta in decays:
        histories, areas = zip(*(_history(day, duration, beta) for day in sessions))
        result = minimize(
            _objective,
            start,
            args=(rates, exposure, k, np.concatenate(histories), sum(areas)),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "maxls": 40},
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"Failed to fit beta={beta}: {result.message}")
        if result.fun < best_loss:
            best_loss = result.fun
            model = Model(result.x[:-1] * rates, result.x[-1], beta, duration)
    return model


def simulate(model: Model, rng: np.random.Generator) -> Array:
    """Sample a session by Poisson branching, starting with no prehistory.

    Immigrants are uniform within bins conditional on each bin's count.
    Every arrival produces Poisson(eta) children with exponential delays.
    Positive delays allow safe pruning after the session closes.
    """
    width = model.duration / len(model.mu)
    events = [
        (i + u) * width
        for i, rate in enumerate(model.mu)
        for u in rng.random(rng.poisson(rate * width))
    ]
    # Iterating the growing list visits descendants as well as immigrants.
    if model.eta:
        for parent in events:
            delays = rng.exponential(1.0 / model.beta, rng.poisson(model.eta))
            events.extend(parent + d for d in delays if parent + d < model.duration)
    return np.sort(events)

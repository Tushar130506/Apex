"""How many times a driver stops, as a probability rather than one answer.

The simulator gives each plan an expected race time. Teams do not all pick
the fastest one: drivers in the same race split between one and two stops
because of track position, traffic, tyre sets left and risk. A conditional
logit (McFadden's discrete-choice model) turns the time gaps into
probabilities::

    utility[k] = a[k] - beta * gap[k] / TIME_SCALE_S + gamma * history[k]
    P(k)       = exp(utility[k]) / sum_j exp(utility[j])

``gap[k]`` is the best expected time at ``k`` stops minus the best over all
stop counts; ``a[k]`` (``a[1] = 0``) is a per-stop preference not explained by
time, which takes the place of the hand-tuned per-stop cost; ``history[k]``
is the log share of drivers who made ``k`` stops at the circuit the year
before (Laplace smoothed). ``beta`` and ``gamma`` are fitted, so how much the
simulator and last year's race are trusted is learned, not set. Three stops
stands for three or more.

Scores: log loss and the ranked probability score (RPS), which suits ordered
outcomes such as stop counts (a forecast of two stops when it was three is
penalised less than one of one stop).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

STOP_COUNTS = (1, 2, 3)
TIME_SCALE_S = 10.0


def outcome_index(stops) -> np.ndarray:
    """Index into STOP_COUNTS; four or more stops count as three."""
    values = np.asarray(stops, dtype=float)
    return (np.clip(values, STOP_COUNTS[0], STOP_COUNTS[-1]) - STOP_COUNTS[0]).astype(int)


def time_gaps(times: np.ndarray) -> np.ndarray:
    """Seconds behind the best stop count; a missing plan gets the row's largest gap.

    A stop count with no legal plan (three stops in a short race) is treated as
    no better than the worst one that exists, so it keeps a small probability
    instead of zero.
    """
    times = np.asarray(times, dtype=float)
    if np.isnan(times).all(axis=1).any():
        raise ValueError("a row has no plan at any stop count")
    gaps = times - np.nanmin(times, axis=1, keepdims=True)
    worst = np.nanmax(gaps, axis=1, keepdims=True)
    return np.where(np.isnan(gaps), worst, gaps)


def history_feature(counts: np.ndarray) -> np.ndarray:
    """Log Laplace-smoothed share of each stop count last year; zeros when unknown.

    Rows without a previous race get zeros, which add the same to every
    utility and so carry no information.
    """
    counts = np.asarray(counts, dtype=float)
    known = ~np.isnan(counts).any(axis=1)
    out = np.zeros_like(counts)
    filled = counts[known] + 1.0
    out[known] = np.log(filled / filled.sum(axis=1, keepdims=True))
    return out


@dataclass
class StopCountLogit:
    use_times: bool = True
    use_history: bool = True
    l2: float = 0.01
    params_: np.ndarray = field(default=None, init=False, repr=False)

    def _design(self, gaps: np.ndarray | None, history: np.ndarray | None) -> np.ndarray:
        n = (gaps if gaps is not None else history).shape[0]
        k = len(STOP_COUNTS)
        columns = []
        for index in range(1, k):                      # a[k], k >= 2
            indicator = np.zeros((n, k))
            indicator[:, index] = 1.0
            columns.append(indicator)
        if self.use_times:
            columns.append(-np.asarray(gaps, dtype=float) / TIME_SCALE_S)
        if self.use_history:
            columns.append(np.asarray(history, dtype=float))
        return np.stack(columns, axis=2)                # n x k x p

    @staticmethod
    def _log_probs(design: np.ndarray, params: np.ndarray) -> np.ndarray:
        utility = design @ params
        utility -= utility.max(axis=1, keepdims=True)
        return utility - np.log(np.exp(utility).sum(axis=1, keepdims=True))

    def objective(self, params: np.ndarray, design: np.ndarray, outcome: np.ndarray) -> tuple[float, np.ndarray]:
        """Mean negative log-likelihood plus l2 / 2 * |params|^2, and its gradient."""
        log_p = self._log_probs(design, params)
        rows = np.arange(len(outcome))
        p = np.exp(log_p)
        expected = np.einsum("nk,nkp->np", p, design)
        grad = -(design[rows, outcome] - expected).mean(axis=0) + self.l2 * params
        value = -log_p[rows, outcome].mean() + 0.5 * self.l2 * params @ params
        return float(value), grad

    def fit(self, outcome: np.ndarray, gaps: np.ndarray | None = None,
            history: np.ndarray | None = None) -> "StopCountLogit":
        design = self._design(gaps, history)
        outcome = np.asarray(outcome, dtype=int)
        result = minimize(self.objective, np.zeros(design.shape[2]), args=(design, outcome),
                          jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"stop-count logit did not converge: {result.message}")
        self.params_ = result.x
        return self

    def predict_proba(self, gaps: np.ndarray | None = None, history: np.ndarray | None = None) -> np.ndarray:
        return np.exp(self._log_probs(self._design(gaps, history), self.params_))

    def named_params(self) -> dict[str, float]:
        names = [f"prefer_{count}_stops" for count in STOP_COUNTS[1:]]
        names += ["time_weight"] * self.use_times + ["history_weight"] * self.use_history
        return dict(zip(names, (float(value) for value in self.params_)))


def log_loss(probs: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Per-row -log P(outcome)."""
    return -np.log(np.clip(probs[np.arange(len(outcome)), outcome], 1e-12, None))


def ranked_probability_score(probs: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Per-row RPS: mean squared gap between forecast and observed cumulative distributions."""
    observed = np.zeros_like(probs)
    observed[np.arange(len(outcome)), outcome] = 1.0
    gap = np.cumsum(probs, axis=1)[:, :-1] - np.cumsum(observed, axis=1)[:, :-1]
    return (gap ** 2).sum(axis=1) / (probs.shape[1] - 1)


__all__ = [
    "STOP_COUNTS",
    "TIME_SCALE_S",
    "StopCountLogit",
    "history_feature",
    "log_loss",
    "outcome_index",
    "ranked_probability_score",
    "time_gaps",
]

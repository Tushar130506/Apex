"""Safety-car and VSC pit decisions: periods, each driver's window and state, and the scoring tools.

A neutralised period comes from race control (``track_status_segments``):
a safety car from code 4 until the code changes, a virtual safety car from
code 6 through its ending (7) until the code changes again. A lap belongs to
the period when it overlaps it in time, as in the lap contract's track
status. Each driver's window runs from the lap they were on when the period
started to the last lap they started before it ended. A driver pitted under
it when one of their tyre changes (in-lap, see
:func:`apex.strategy.validation.actual_plans`) falls in that window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apex.strategy.validation import ActualPlan

KINDS = {"4": "SC", "6": "VSC", "7": "VSC"}


@dataclass(frozen=True)
class Period:
    kind: str                      # "SC" or "VSC"
    start: pd.Timestamp
    end: pd.Timestamp | None       # None: still out when the messages end
    followed_by: str | None        # track status code that ended it


def neutralised_periods(segments: list[tuple[pd.Timestamp, str]]) -> list[Period]:
    """SC and VSC periods from ``(time, code)`` changes. A VSC that becomes a safety car is two periods."""
    periods = []
    current: tuple[str, pd.Timestamp] | None = None
    for when, code in segments:
        kind = KINDS.get(code)
        if current is not None and kind == current[0]:
            continue   # VSC deployed -> VSC ending is the same period
        if current is not None:
            periods.append(Period(current[0], current[1], when, code))
            current = None
        if kind is not None:
            current = (kind, when)
    if current is not None:
        periods.append(Period(current[0], current[1], None, None))
    return periods


def lap_starts(laps: list[dict], codes: dict[int, str]) -> pd.DataFrame:
    """OpenF1 lap records -> driver, lap_no, start (UTC). Laps without a start time are dropped."""
    frame = pd.DataFrame(laps)
    if frame.empty:
        return pd.DataFrame(columns=["driver", "lap_no", "start"])
    frame = frame[frame["date_start"].notna() & frame["lap_number"].notna()].copy()
    frame["driver"] = frame["driver_number"].map(codes)
    frame["lap_no"] = frame["lap_number"].astype(int)
    frame["start"] = pd.to_datetime(frame["date_start"], utc=True, format="ISO8601")
    frame = frame.dropna(subset=["driver"]).drop_duplicates(["driver", "lap_no"])
    return frame[["driver", "lap_no", "start"]].sort_values(["driver", "lap_no"]).reset_index(drop=True)


def driver_windows(period: Period, starts: pd.DataFrame) -> pd.DataFrame:
    """Each running driver's window in one period, and whether they were on the lead lap when it began.

    ``first_lap`` is the lap the driver was on when the period started,
    ``last_lap`` the last lap they started before it ended. The leader is
    the driver furthest round (ties: who started that lap first). A driver is
    on the lead lap when they finish ``first_lap`` before the leader finishes
    the lap after it (a lap ends when the next one starts). ``on_lead_lap``
    is missing where a start time needed for that is missing.
    """
    columns = ["driver", "first_lap", "last_lap", "leader", "on_lead_lap"]
    rows = []
    by_driver = {driver: group.set_index("lap_no")["start"] for driver, group in starts.groupby("driver")}
    for driver, start in by_driver.items():
        begun = start[start <= period.start]
        if begun.empty:
            continue
        first = int(begun.index.max())
        before_end = start if period.end is None else start[start < period.end]
        rows.append({"driver": driver, "first_lap": first, "last_lap": int(before_end.index.max()),
                     "first_lap_start": begun.loc[first]})
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows).sort_values(["first_lap", "first_lap_start"], ascending=[False, True])
    leader = frame["driver"].iloc[0]
    frame["leader"] = frame["driver"].eq(leader)
    lead_starts = by_driver[leader]

    def lead_lap(row) -> object:
        own_end = by_driver[row["driver"]].get(row["first_lap"] + 1)
        leader_end = lead_starts.get(row["first_lap"] + 2)
        if own_end is None or leader_end is None:
            return pd.NA
        return bool(own_end < leader_end)

    frame["on_lead_lap"] = frame.apply(lead_lap, axis=1).astype("boolean")
    return frame[columns].reset_index(drop=True)


def state_at(plan: ActualPlan, lap: int) -> dict:
    """The driver's tyres at the start of ``lap``: compound, laps on the set, stops made, compounds run before."""
    compound, age, used = plan.start_compound, plan.start_tyre_age + lap - 1, []
    stops = 0
    for in_lap, fitted in plan.stops:
        if in_lap >= lap:
            break
        used.append(compound)
        compound, age, stops = fitted, lap - 1 - in_lap, stops + 1
    return {"compound": compound, "tyre_age": age, "stops_made": stops,
            "compounds_used": tuple(dict.fromkeys(c for c in used if c != compound))}


def stopped_in_window(plan: ActualPlan, first_lap: int, last_lap: int) -> bool:
    """Whether one of the driver's tyre changes had its in-lap in ``first_lap..last_lap``."""
    return any(first_lap <= in_lap <= last_lap for in_lap, _ in plan.stops)


# --- scoring -----------------------------------------------------------------

EPS = 1e-12


def log_loss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def branch_rates(train_decision: np.ndarray, train_y: np.ndarray) -> dict[bool, float]:
    """Probability of a pit for each output of a yes/no rule: the training rate, with add-one smoothing."""
    rates = {}
    for value in (False, True):
        picked = np.asarray(train_y)[np.asarray(train_decision, bool) == value]
        rates[value] = (picked.sum() + 1.0) / (len(picked) + 2.0)
    return rates


def rule_probability(decision: np.ndarray, rates: dict[bool, float]) -> np.ndarray:
    return np.where(np.asarray(decision, bool), rates[True], rates[False])


def fit_age_threshold(age: np.ndarray, y: np.ndarray) -> int:
    """Set-age threshold k for "pit if age >= k" with the lowest training log loss (ties: smallest k)."""
    age, y = np.asarray(age), np.asarray(y)
    best, best_loss = 0, np.inf
    for k in range(0, int(age.max()) + 2):
        decision = age >= k
        loss = log_loss_rows(y, rule_probability(decision, branch_rates(decision, y))).mean()
        if loss < best_loss - 1e-12:
            best, best_loss = k, loss
    return best


@dataclass(frozen=True)
class Logistic:
    """P(pit) = 1 / (1 + exp(-(intercept + x . coef))), coefficients on the raw feature scale."""
    intercept: float
    coef: tuple[float, ...]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.intercept + np.asarray(x, float) @ np.asarray(self.coef)
        return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> Logistic:
    """Unregularised logistic regression by maximum likelihood (scipy; features standardised for the solver)."""
    from scipy.optimize import minimize

    x, y = np.asarray(x, float), np.asarray(y, float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])

    def loss(beta):
        z = design @ beta
        value = np.sum(np.logaddexp(0.0, z) - y * z)
        gradient = design.T @ (1.0 / (1.0 + np.exp(-z)) - y)
        return value, gradient

    beta = minimize(loss, np.zeros(design.shape[1]), jac=True, method="BFGS",
                    options={"gtol": 1e-8, "maxiter": 10000}).x
    coef = beta[1:] / scale
    return Logistic(float(beta[0] - coef @ mean), tuple(float(value) for value in coef))


__all__ = [
    "Period", "neutralised_periods", "lap_starts", "driver_windows", "state_at", "stopped_in_window",
    "log_loss_rows", "brier_rows", "branch_rates", "rule_probability", "fit_age_threshold", "Logistic", "fit_logistic",
]

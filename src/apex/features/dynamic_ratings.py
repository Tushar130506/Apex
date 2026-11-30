"""Dynamic driver and constructor ratings from finishing orders.

An online Bayesian filter in the style of Glickman & Hennessy (2015) and
van Kesteren & Bergkamp (2023). It replaces fixed-half-life form averages
with latent strengths whose rate of change is a fitted parameter.

* Each driver has a skill ``d`` and each constructor lineage a car strength
  ``c``. A car's race strength is ``d + c``, and the finishing order is a
  Plackett-Luce draw from those strengths.
* Each rating is Gaussian with a mean and a variance. Between races the
  variance grows a little (form drifts). At a season break it grows more,
  and the car variance grows much more at a regulation reset, when the car
  concept is new.
* After a race the ratings are updated by a Laplace approximation: a few
  Newton steps on the Gaussian prior times the Plackett-Luce likelihood. Only
  the diagonal of the posterior covariance is kept.

The features for a race are read *before* that race's update, so they depend
only on earlier races. A race without results (not run yet) is read but never
updated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from apex.features.form_features import (
    DYNAMIC_COLUMNS,
    canonical_team,
    finished_from_status,
    race_order,
)

# Seasons whose technical rules reset the car concept. Teams get extra
# variance at the start of these seasons.
REGULATION_RESETS = (2014, 2017, 2022, 2026)



@dataclass(frozen=True)
class RatingParams:
    """Variances are on the Plackett-Luce log-strength scale."""

    driver_prior_var: float = 0.5
    team_prior_var: float = 1.0
    driver_race_var: float = 0.002
    team_race_var: float = 0.01
    driver_season_var: float = 0.05
    team_season_var: float = 0.2
    # Multiplies the team season variance at a regulation reset. Not tuned:
    # 2018-2020, the tuning window, contains no reset.
    reset_factor: float = 3.0
    # Each later place in the finishing order counts this much less.
    stage_decay: float = 0.9
    # Whether retirements stay in the ranking at their classified place.
    include_retirements: bool = False
    # Ratings shrink towards zero at a season break by this factor.
    season_shrink: float = 1.0
    newton_steps: int = 4


@dataclass
class _State:
    mean: dict = field(default_factory=dict)
    var: dict = field(default_factory=dict)
    season: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)


def _pl_terms(strength: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood, gradient and Hessian of a full order (best first)."""
    n = len(strength)
    loglik = 0.0
    gradient = np.zeros(n)
    hessian = np.zeros((n, n))
    for stage in range(n - 1):
        rest = strength[stage:]
        peak = rest.max()
        exp = np.exp(rest - peak)
        p = exp / exp.sum()
        w = weights[stage]
        loglik += w * (np.log(p[0]))
        gradient[stage] += w
        gradient[stage:] -= w * p
        hessian[stage:, stage:] -= w * (np.diag(p) - np.outer(p, p))
    return loglik, gradient, hessian


class DynamicRatings:
    """Run the filter over a race table in chronological order."""

    def __init__(self, params: RatingParams = RatingParams()):
        self.params = params
        self.state = _State()

    # ---- prior with drift ------------------------------------------------
    def _prior(self, key: tuple, season: int, order: int) -> tuple[float, float]:
        p = self.params
        kind = key[0]
        if key not in self.state.mean:
            start = p.driver_prior_var if kind == "d" else p.team_prior_var
            self.state.mean[key], self.state.var[key] = 0.0, start
            self.state.season[key], self.state.last[key] = season, order
            return 0.0, start
        mean, var = self.state.mean[key], self.state.var[key]
        seasons = season - self.state.season[key]
        if seasons > 0:
            mean *= p.season_shrink ** seasons
            extra = p.driver_season_var if kind == "d" else p.team_season_var
            if kind == "t" and any(self.state.season[key] < s <= season for s in REGULATION_RESETS):
                extra *= p.reset_factor
            var += extra * seasons
        var += p.driver_race_var if kind == "d" else p.team_race_var
        start = p.driver_prior_var if kind == "d" else p.team_prior_var
        return mean, min(var, start)

    def _commit(self, key, mean, var, season, order):
        self.state.mean[key], self.state.var[key] = float(mean), float(var)
        self.state.season[key], self.state.last[key] = season, order

    # ---- one race --------------------------------------------------------
    def step(self, race: pd.DataFrame, season: int, order: int) -> pd.DataFrame:
        """Return pre-race ratings for ``race`` rows, then update on its result.

        ``race`` needs ``driver``, ``team_canonical``, ``finish_position`` and
        ``status``.
        """
        drivers = race["driver"].astype(str).to_numpy()
        teams = race["team_canonical"].astype(str).to_numpy()
        keys = sorted({("d", d) for d in drivers} | {("t", t) for t in teams})
        index = {key: i for i, key in enumerate(keys)}
        prior = np.array([self._prior(key, season, order) for key in keys])
        mean, var = prior[:, 0].copy(), prior[:, 1].copy()

        di = np.array([index[("d", d)] for d in drivers])
        ti = np.array([index[("t", t)] for t in teams])
        strength = mean[di] + mean[ti]
        sd = np.sqrt(var[di] + var[ti])
        team_mean = pd.Series(mean[di]).groupby(teams).transform("mean").to_numpy()
        out = pd.DataFrame(
            {
                "dyn_driver_skill": mean[di],
                "dyn_team_strength": mean[ti],
                "dyn_strength_gap": strength - strength.max(),
                "dyn_strength_sd": sd,
                "dyn_driver_vs_teammate": mean[di] - team_mean,
            },
            index=race.index,
        )

        finish = pd.to_numeric(race["finish_position"], errors="coerce").to_numpy()
        usable = np.isfinite(finish) & (finish > 0)
        if not self.params.include_retirements and "status" in race:
            usable &= finished_from_status(race["status"]).to_numpy()
        if usable.sum() >= 2:
            mean, var = self._update(mean, var, di[usable], ti[usable], finish[usable])
        for key, i in index.items():
            self._commit(key, mean[i], var[i], season, order)
        return out

    def _update(self, mean, var, di, ti, finish):
        ranking = np.argsort(finish, kind="stable")
        di, ti = di[ranking], ti[ranking]
        n, k = len(di), len(mean)
        design = np.zeros((n, k))
        design[np.arange(n), di] = 1.0
        design[np.arange(n), ti] = 1.0
        weights = self.params.stage_decay ** np.arange(n)
        precision = 1.0 / var
        x = mean.copy()
        for _ in range(self.params.newton_steps):
            _, g, h = _pl_terms(design @ x, weights)
            grad = design.T @ g - precision * (x - mean)
            hess = design.T @ h @ design - np.diag(precision)
            x = x - np.linalg.solve(hess, grad)
        _, _, h = _pl_terms(design @ x, weights)
        posterior = np.linalg.inv(np.diag(precision) - design.T @ h @ design)
        return x, np.clip(np.diag(posterior), 1e-6, None)


def _prepare(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.copy()
    frame["_order"] = race_order(frame["race_id"])
    if "team_canonical" not in frame:
        team = canonical_team(frame["team"]) if "team" in frame else pd.Series(None, index=frame.index)
        ordered = frame.assign(_team=team).sort_values("_order")
        filled = ordered.groupby("driver")["_team"].transform(lambda v: v.ffill().bfill())
        frame["team_canonical"] = filled.reindex(frame.index).fillna("UNKNOWN")
    for column in ("finish_position", "status"):
        if column not in frame:
            frame[column] = np.nan
    return frame


def add_dynamic_ratings(table: pd.DataFrame, params: RatingParams | None = None) -> pd.DataFrame:
    """Return ``table`` with :data:`DYNAMIC_COLUMNS` added (prior races only)."""
    frame = _prepare(table)
    filt = DynamicRatings(params or TUNED_PARAMS)
    parts = []
    for order, race in frame.groupby("_order", sort=True):
        parts.append(filt.step(race, int(order) // 100, int(order)))
    ratings = pd.concat(parts).reindex(frame.index)
    result = table.copy()
    for column in DYNAMIC_COLUMNS:
        result[column] = ratings[column].to_numpy()
    return result


def predictive_log_loss(
    table: pd.DataFrame,
    params: RatingParams,
    *,
    first_order: int,
    last_order: int,
) -> float:
    """Mean winner log loss of the filter's own pre-race strengths.

    Used to tune :class:`RatingParams` on a window before the evaluation
    seasons. Win probability is the softmax of the mean strengths.
    """
    rated = add_dynamic_ratings(table, params)
    rated["_order"] = race_order(rated["race_id"])
    window = rated[rated["_order"].between(first_order, last_order)]
    losses = []
    for _, race in window.groupby("race_id"):
        finish = pd.to_numeric(race["finish_position"], errors="coerce")
        if not finish.eq(1).any():
            continue
        s = (race["dyn_driver_skill"] + race["dyn_team_strength"]).to_numpy()
        log_p = s - s.max() - np.log(np.exp(s - s.max()).sum())
        losses.append(-log_p[finish.eq(1).to_numpy()][0])
    return float(np.mean(losses))


# Tuned on 2019-2020 one-step-ahead winner log loss (2018 is burn-in);
# see scripts/tune_dynamic_ratings.py and runs/dynamic_ratings/tuning.json.
# 2021 onward was not used. Three of the four drift variances ended at the
# edge of their allowed range: driver skill barely drifts, and a car's
# strength is nearly re-learned every season. Two season breaks cannot pin
# these down precisely, so read them as directions, not estimates.
TUNED_PARAMS = RatingParams(
    driver_race_var=1e-4,
    team_race_var=0.0075,
    driver_season_var=1e-3,
    team_season_var=1.0,
    stage_decay=0.7,
    include_retirements=True,
)

__all__ = [
    "DYNAMIC_COLUMNS",
    "DynamicRatings",
    "REGULATION_RESETS",
    "RatingParams",
    "TUNED_PARAMS",
    "add_dynamic_ratings",
    "predictive_log_loss",
]

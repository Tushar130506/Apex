"""The kinds of F1 prediction model that are publicly available, reimplemented.

These are not other people's repositories. They are the approaches commonly
published (rules of thumb, Elo ratings, scikit-learn classifiers on a handful of
inputs, gradient-boosted ranking) written once with ordinary settings and run
under APEX's own walk-forward protocol: every race is predicted from strictly
earlier races.

No setting here was tuned on the benchmark races. What a published project would
fit (temperature, Elo step size) is fitted on earlier races only.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import partial
import warnings

import numpy as np
import pandas as pd

from apex.features.form_features import ORDER_MODEL_COLUMNS, race_order
from apex.models.plackett_luce import break_ties, build_layout, fit_temperature, win_probabilities
from apex.models.race_order import MIN_CALIBRATION_RACES
from apex.models.walk_forward import grid_only_probabilities

# Inputs that recur in published notebooks: the grid, qualifying, recent points,
# standings and circuit history.
COMMON_COLUMNS = [
    "grid_filled",
    "quali_rank",
    "quali_gap_pct",
    "driver_points_fast",
    "team_points_fast",
    "driver_season_points_share",
    "team_season_points_share",
    "driver_track_finish",
]
# A classifier may give a driver exactly zero; without a floor one such winner
# would make its log loss infinite. Applied before normalising, to all of them.
PROBABILITY_FLOOR = 1e-3
# Baseline scores have arbitrary scales, so their temperature is freer than
# APEX's own (which has bounds 0.4-2.5 and a prior worth 10 races).
TEMPERATURE_BOUNDS = (0.05, 20.0)
TEMPERATURE_PRIOR = 1.0
ELO_START = 1500.0
ELO_STEPS = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
RANK_PSEUDOCOUNT = 0.5
LAMBDARANK_ROUNDS = 200
LAMBDARANK_PARAMS = {
    "objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 20,
}


@dataclass(frozen=True)
class Baseline:
    name: str
    kind: str  # "rule", "rating", "probability", "classifier" or "ranker"
    uses: str
    settings: str


BASELINES = {
    "pole_sitter": Baseline("Pole-sitter", "rule", "starting grid", "drivers ranked by grid slot"),
    "championship_leader": Baseline(
        "Championship leader", "rule", "standings before the race (Grand Prix points)",
        "drivers ranked by points; last season's final standings before round 1",
    ),
    "last_winner": Baseline(
        "Winner of the last race", "rule", "previous race result", "drivers ranked by the previous finish"
    ),
    "elo": Baseline(
        "Driver + constructor Elo", "rating", "earlier results only (does not see qualifying)",
        f"pairwise, start {ELO_START:.0f}, step chosen from {ELO_STEPS} on earlier races only",
    ),
    "grid_model": Baseline(
        "Grid-only Plackett-Luce", "probability", "starting grid", "one input, log grid slot, l2 0.01"
    ),
    "logistic_regression": Baseline(
        "Logistic regression", "classifier", "eight common inputs",
        "standardised, scikit-learn default l2 (C=1); ridge (alpha 1) for the finishing order",
    ),
    "random_forest": Baseline(
        "Random forest", "classifier", "eight common inputs", "300 trees, min_samples_leaf 5, sqrt features"
    ),
    "gradient_boosting": Baseline(
        "Gradient boosting", "classifier", "eight common inputs",
        "scikit-learn defaults: 100 trees, depth 3, learning rate 0.1",
    ),
    "lambdarank": Baseline(
        "LightGBM LambdaRank", "ranker", "all APEX feature columns",
        "200 trees, 15 leaves, learning rate 0.05, default exponential gain",
    ),
    "lambdarank_linear": Baseline(
        "LightGBM LambdaRank (linear gain)", "ranker", "all APEX feature columns",
        "as above, but every finishing place counts equally",
    ),
}
RULES = tuple(key for key, value in BASELINES.items() if value.kind == "rule")
FITTED = ("logistic_regression", "random_forest", "gradient_boosting", "lambdarank", "lambdarank_linear")


def _prepare(features: pd.DataFrame) -> pd.DataFrame:
    """Order rows by race then driver, so results never depend on input order."""
    frame = features.copy()
    frame["_order"] = race_order(frame["race_id"])
    finish = pd.to_numeric(frame["finish_position"], errors="coerce")
    frame["finish_position"] = finish.where(finish.gt(0))
    return frame.sort_values(["_order", "driver"]).reset_index(drop=True)


# ---- rules -------------------------------------------------------------------

def _rule_values(name: str, frame: pd.DataFrame, order: int) -> np.ndarray:
    """Sort key of the target race's drivers under a rule (smaller is better)."""
    target = frame[frame["_order"].eq(order)]
    if name == "pole_sitter":
        return target["grid_filled"].to_numpy(dtype=float)
    past = frame[frame["_order"].lt(order) & frame["finish_position"].notna()]
    if past.empty:
        return np.full(len(target), np.nan)
    if name == "last_winner":
        last = past[past["_order"].eq(past["_order"].max())]
        return target["driver"].map(last.set_index("driver")["finish_position"]).to_numpy(dtype=float)
    if name == "championship_leader":
        season = order // 100
        if not past["_order"].floordiv(100).eq(season).any():
            season = past["_order"].max() // 100
        standings = past[past["_order"].floordiv(100).eq(season)].groupby("driver")["points"].sum()
        return -target["driver"].map(standings).to_numpy(dtype=float)
    raise ValueError(f"unknown rule {name!r}")


def _strict_ranks(strengths: np.ndarray, target: pd.DataFrame) -> np.ndarray:
    """1..n, best first; level values go to the better grid slot, then driver code."""
    values = pd.Series(np.asarray(strengths, dtype=float))
    dense = values.rank(method="dense", na_option="top").to_numpy()
    codes = target["driver"].rank(method="dense").to_numpy()
    strict = break_ties(dense, target["grid_filled"].to_numpy(), codes)
    return pd.Series(-strict).rank(method="first").to_numpy(dtype=int)


def _score_rule(name: str, frame: pd.DataFrame, orders: list[int]) -> pd.DataFrame:
    """Rank by the rule; probability is how often each rank won in earlier races.

    A rule has no probabilities of its own. The pick gets the rule's historical
    hit rate, the second choice the rate at which second choices won, and so on.
    """
    counts: dict[int, int] = defaultdict(int)
    wanted, rows, last = set(orders), [], max(orders)
    for order in sorted(value for value in frame["_order"].unique() if value <= last):
        target = frame[frame["_order"].eq(order)]
        rank = _strict_ranks(-_rule_values(name, frame, order), target)
        if order in wanted:
            weight = np.array([counts[value] for value in rank]) + RANK_PSEUDOCOUNT
            rows.append(_rows(target, np.log(weight), -rank, -rank, -rank))
        for value in rank[target["finish_position"].eq(1).to_numpy()]:
            counts[int(value)] += 1
    return pd.concat(rows, ignore_index=True)


# ---- Elo ---------------------------------------------------------------------

def elo_update(ratings: np.ndarray, finish: np.ndarray, step: float) -> np.ndarray:
    """Rating change of each entrant after one race of pairwise comparisons.

    ``step`` is the most a race can move an entrant, shared over the field.
    Changes sum to zero; entrants without a finishing position are left out.
    """
    ratings, finish = np.asarray(ratings, dtype=float), np.asarray(finish, dtype=float)
    change = np.zeros(len(ratings))
    ran = np.flatnonzero(np.isfinite(finish))
    if len(ran) < 2:
        return change
    gap = ratings[ran][:, None] - ratings[ran][None, :]
    expected = 1.0 / (1.0 + 10.0 ** (-gap / 400.0))
    places = finish[ran]
    actual = np.where(places[:, None] < places[None, :], 1.0, 0.0)
    actual[places[:, None] == places[None, :]] = 0.5
    change[ran] = step * (actual - expected).sum(axis=1) / (len(ran) - 1)
    return change


def elo_ratings(frame: pd.DataFrame, step: float) -> np.ndarray:
    """Pre-race driver + constructor rating per row, in log-strength units.

    Each change is split equally between the driver and the constructor.
    """
    drivers: dict[str, float] = defaultdict(lambda: ELO_START / 2)
    teams: dict[str, float] = defaultdict(lambda: ELO_START / 2)
    output = np.empty(len(frame))
    for _, race in frame.groupby("_order", sort=True):
        names, cars = race["driver"].tolist(), race["team_canonical"].tolist()
        rating = np.array([drivers[name] + teams[car] for name, car in zip(names, cars)])
        output[race.index] = rating
        change = elo_update(rating, race["finish_position"].to_numpy(), step) / 2
        by_team = pd.Series(change).groupby(pd.Series(cars)).mean()
        for name, value in zip(names, change):
            drivers[name] += value
        for car, value in by_team.items():
            teams[car] += value
    return (output - ELO_START) * np.log(10.0) / 400.0


def _score_elo(frame: pd.DataFrame, orders: list[int]) -> pd.DataFrame:
    """Elo with the step size that forecast earlier target races best."""
    by_step = [elo_ratings(frame, step) for step in ELO_STEPS]
    winner = frame["finish_position"].eq(1).to_numpy()
    rows: list[pd.DataFrame] = []
    for position, order in enumerate(orders):
        past = frame["_order"].isin(orders[:position]).to_numpy()
        best = 1  # step 32 until there is enough history to choose
        if position >= MIN_CALIBRATION_RACES:
            race_id = frame.loc[past, "race_id"]
            losses = []
            for values in by_step:
                temperature = _temperature(race_id, frame.loc[past, "finish_position"], values[past])
                probability = win_probabilities(race_id, values[past] / temperature)
                losses.append(-np.log(probability[winner[past]]).mean())
            best = int(np.argmin(losses))
        target = frame[frame["_order"].eq(order)]
        strength = by_step[best][target.index]
        rows.append(_rows(target, strength, strength, strength, strength))
    return pd.concat(rows, ignore_index=True)


# ---- fitted models -----------------------------------------------------------

def _estimators(name: str, seed: int):
    from sklearn.ensemble import (
        GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    if name == "logistic_regression":
        return (
            lambda: [StandardScaler(), LogisticRegression(max_iter=2000)],
            lambda: [StandardScaler(), Ridge(alpha=1.0)],
        )
    if name == "random_forest":
        shared = dict(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=1, random_state=seed)
        return lambda: [RandomForestClassifier(**shared)], lambda: [RandomForestRegressor(**shared)]
    if name == "gradient_boosting":
        return (
            lambda: [GradientBoostingClassifier(random_state=seed)],
            lambda: [GradientBoostingRegressor(random_state=seed)],
        )
    raise ValueError(f"unknown classifier {name!r}")


def _score_classifier(name: str, training: pd.DataFrame, target: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A winner classifier, a podium classifier and a finishing-position regressor."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    classifier, regressor = _estimators(name, seed)
    finish = training["finish_position"]

    def fit(steps, rows: pd.DataFrame, outcome: pd.Series):
        pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *steps())
        return pipeline.fit(rows[COMMON_COLUMNS].to_numpy(dtype=float), outcome.to_numpy())

    inputs = target[COMMON_COLUMNS].to_numpy(dtype=float)
    win = fit(classifier, training, finish.eq(1).astype(int)).predict_proba(inputs)[:, 1]
    podium = fit(classifier, training, finish.le(3).astype(int)).predict_proba(inputs)[:, 1]
    ran = finish.notna()
    place = fit(regressor, training[ran], finish[ran]).predict(inputs)
    return _rows(target, np.log(np.maximum(win, PROBABILITY_FLOOR)), win, podium, -place)


def _score_lambdarank(training: pd.DataFrame, target: pd.DataFrame, seed: int, *, linear: bool) -> pd.DataFrame:
    import lightgbm as lgb

    rows = training[training["finish_position"].notna()]
    field = rows.groupby("_order")["driver"].transform("size")
    relevance = (field - rows["finish_position"]).clip(lower=0).astype(int)
    params = {**LAMBDARANK_PARAMS, "seed": seed, "deterministic": True, "num_threads": 1, "verbosity": -1}
    if linear:
        params["label_gain"] = list(range(int(relevance.max()) + 1))
    data = lgb.Dataset(
        rows[ORDER_MODEL_COLUMNS].to_numpy(dtype=float), relevance.to_numpy(),
        group=rows.groupby("_order", sort=True).size().to_numpy(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        booster = lgb.train(params, data, num_boost_round=LAMBDARANK_ROUNDS)
        score = booster.predict(target[ORDER_MODEL_COLUMNS].to_numpy(dtype=float))
    return _rows(target, score, score, score, score)


def _rows(target: pd.DataFrame, strength, pick, podium, place) -> pd.DataFrame:
    """One scored race. Ranks are strict: 1 is the first choice."""
    return pd.DataFrame(
        {
            "race_id": target["race_id"].to_numpy(),
            "driver": target["driver"].to_numpy(),
            "finish_position": target["finish_position"].to_numpy(),
            "raw_strength": np.asarray(strength, dtype=float),
            "win_rank": _strict_ranks(pick, target),
            "podium_rank": _strict_ranks(podium, target),
            "finish_rank": _strict_ranks(place, target),
        }
    )


def score_baseline(name: str, features: pd.DataFrame, target_orders: list[int], seed: int = 0) -> pd.DataFrame:
    """Uncalibrated scores for each target race, from strictly earlier races.

    For the :data:`FITTED` models races are independent of each other, so the
    targets may be split over processes and concatenated.
    """
    frame, orders = _prepare(features), sorted(target_orders)
    if name in RULES:
        return _score_rule(name, frame, orders)
    if name == "elo":
        return _score_elo(frame, orders)
    if name == "grid_model":
        probability = grid_only_probabilities(frame, orders)
        rows = []
        for order in orders:
            target = frame[frame["_order"].eq(order)]
            strength = np.log(probability[target.index].to_numpy())
            rows.append(_rows(target, strength, strength, strength, strength))
        return pd.concat(rows, ignore_index=True)
    scorers = {
        "lambdarank": partial(_score_lambdarank, linear=False),
        "lambdarank_linear": partial(_score_lambdarank, linear=True),
    }
    scorer = scorers.get(name, partial(_score_classifier, name))
    return pd.concat(
        [
            scorer(frame[frame["_order"].lt(order)], frame[frame["_order"].eq(order)], seed)
            for order in orders
        ],
        ignore_index=True,
    )


# ---- calibration -------------------------------------------------------------

def _temperature(race_id: pd.Series, finish: pd.Series, strength: np.ndarray) -> float:
    return fit_temperature(
        np.asarray(strength), build_layout(race_id, finish),
        prior_strength=TEMPERATURE_PRIOR, bounds=TEMPERATURE_BOUNDS,
    )


def add_probabilities(scored: pd.DataFrame) -> pd.DataFrame:
    """Add ``raw_probability`` and the temperature-calibrated ``win_probability``.

    Each race's temperature is fitted only on this model's earlier out-of-sample
    scores. Both probabilities sum to 1 within a race.
    """
    frame = scored.copy()
    order = race_order(frame["race_id"])
    frame["raw_probability"] = win_probabilities(frame["race_id"], frame["raw_strength"].to_numpy())
    frame["temperature"] = 1.0
    for position, current in enumerate(sorted(order.unique())):
        if position >= MIN_CALIBRATION_RACES:
            past = frame[order.lt(current)]
            frame.loc[order.eq(current), "temperature"] = _temperature(
                past["race_id"], past["finish_position"], past["raw_strength"].to_numpy()
            )
    frame["win_probability"] = win_probabilities(
        frame["race_id"], (frame["raw_strength"] / frame["temperature"]).to_numpy()
    )
    return frame


def walk_forward_baseline(name: str, features: pd.DataFrame, target_orders: list[int], seed: int = 0) -> pd.DataFrame:
    """Scores plus raw and calibrated probabilities. Pass warm-up races as targets too."""
    return add_probabilities(score_baseline(name, features, target_orders, seed))


# ---- metrics -----------------------------------------------------------------

METRICS = {
    # name: (label, higher is better)
    "winner_accuracy": ("Winner accuracy", True),
    "winner_in_top_three": ("Winner in top 3", True),
    "winner_log_loss": ("Winner log loss", False),
    "podium_overlap": ("Podium overlap", True),
    "finish_order_spearman": ("Finish-order Spearman", True),
}


def race_scores(predictions: pd.DataFrame, probability: str = "win_probability") -> pd.DataFrame:
    """One row per race with every metric in :data:`METRICS`, in race order."""
    rows = []
    for race_id, race in predictions.groupby("race_id"):
        finish = race["finish_position"]
        winner = race[finish.eq(1)].iloc[0]
        rows.append(
            {
                "race_id": race_id,
                "pick": race.loc[race["win_rank"].idxmin(), "driver"],
                "actual": winner["driver"],
                "winner_probability": float(winner[probability]),
                "winner_accuracy": float(winner["win_rank"] == 1),
                "winner_in_top_three": float(winner["win_rank"] <= 3),
                "winner_log_loss": float(-np.log(max(winner[probability], 1e-12))),
                "podium_overlap": float(finish[race["podium_rank"].le(3)].le(3).sum() / 3.0),
                "finish_order_spearman": float(race["finish_rank"].corr(finish, method="spearman")),
            }
        )
    table = pd.DataFrame(rows).set_index("race_id")
    return table.loc[race_order(table.index.to_series()).sort_values().index]


__all__ = [
    "BASELINES", "COMMON_COLUMNS", "FITTED", "METRICS", "RULES", "add_probabilities", "elo_ratings",
    "elo_update", "race_scores", "score_baseline", "walk_forward_baseline",
]

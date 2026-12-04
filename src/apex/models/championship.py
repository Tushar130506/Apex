"""Chronological Monte Carlo forecasts for driver and constructor championships.

Completed points are fixed. Every remaining race is sampled as a complete
Plackett-Luce finishing order, points are accumulated, and the final table is
ranked with the sporting-regulation countback (most wins, then most second
places, and so on), so a simulated season never ends in a shared title.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apex.models.plackett_luce import sample_orders
from apex.models.points import GRAND_PRIX_POINTS, derive_points, fastest_lap_point, sprint_scale

RACE_POINTS = GRAND_PRIX_POINTS
MISSING_TEAM_LABELS = {"", "None", "nan"}


@dataclass(frozen=True)
class ChampionshipForecast:
    """Aggregated championship probabilities and expected final points."""

    driver: pd.DataFrame
    constructor: pd.DataFrame
    simulations: int
    completed_races: int
    projected_races: int
    projected_sprints: int = 0
    title_status_sprints: int = 0


def title_status(current_points: pd.Series, max_gain: float) -> pd.DataFrame:
    """Whether each entrant can still win, from points alone.

    ``max_gain`` is the most one entrant can still score. An entrant is
    eliminated when even scoring all of it leaves them below someone's current
    total, and has clinched when no rival can reach their current total.
    Draws on points are settled by countback, which is unknown in advance, so
    a possible draw keeps both sides open. With a full grid there are always
    enough other cars to take the lower places, so these bounds are exact.
    """
    points = current_points.astype(float).to_numpy()
    best = points + max_gain
    leader = points.max() if len(points) else 0.0
    status = []
    for index, value in enumerate(points):
        others = np.delete(points, index)
        others_best = np.delete(best, index)
        if len(others) and best[index] < others.max():
            status.append("eliminated")
        elif not len(others) or value > others_best.max():
            status.append("clinched")
        else:
            status.append("contender")
    return pd.DataFrame(
        {
            "max_possible_points": best,
            "points_behind_leader": leader - points,
            "title_status": status,
        },
        index=current_points.index,
    )


def describe_title_chances(
    forecast: "ChampionshipForecast", name: str, constructor: bool = False
) -> str:
    """One plain sentence on a driver's or team's title chances."""
    frame = forecast.constructor if constructor else forecast.driver
    key = "team" if constructor else "driver"
    rows = frame[frame[key].astype(str).str.upper() == name.upper()]
    if rows.empty:
        raise ValueError(f"{name} is not in the forecast")
    row = rows.iloc[0]
    label = str(row[key])
    leader = frame.sort_values("current_points", ascending=False).iloc[0]
    left = f"{forecast.projected_races} race(s)"
    sprints = max(forecast.projected_sprints, forecast.title_status_sprints)
    if sprints:
        left += f" and {sprints} sprint(s)"
        if sprints > forecast.projected_sprints:
            left += f", {sprints - forecast.projected_sprints} of them assumed rather than simulated"
    points = f"{row.current_points:.0f} points"
    if row.title_status == "clinched":
        return f"{label} has won the title: {points}, and no rival can reach that with {left} left."
    if row.title_status == "eliminated":
        text = (
            f"{label} can no longer win the title: {points}, at most {row.max_possible_points:.0f} "
            f"with {left} left, and {leader[key]} already has {leader.current_points:.0f}."
        )
        if not constructor:
            text += f" Chance of finishing in the top three: {100 * row.top_three_probability:.1f}%."
        return text
    if row.win_probability > 0:
        chance = f"{100 * row.win_probability:.1f}% chance of the title"
    else:
        chance = (
            f"under {100 / forecast.simulations:.2g}% chance of the title "
            f"(no win in {forecast.simulations:,} simulations)"
        )
    gap = (
        "leads the standings"
        if row.points_behind_leader == 0
        else f"is {row.points_behind_leader:.0f} behind {leader[key]}"
    )
    return (
        f"{label}: {chance}. The title is still mathematically open: {points}, "
        f"{gap}, at most {row.max_possible_points:.0f} with {left} left."
    )


def _race_order(race_id: pd.Series) -> pd.Series:
    parts = race_id.astype(str).str.extract(r"^(?P<season>\d{4})_(?P<round>\d+)$")
    if parts.isna().any().any():
        raise ValueError("race_id values must have the form YYYY_round")
    return parts["season"].astype(int) * 100 + parts["round"].astype(int)


def _has_missing_team(team: pd.Series) -> bool:
    return bool(team.isna().any() or team.astype(str).str.strip().isin(MISSING_TEAM_LABELS).any())


def _validate_results(results: pd.DataFrame) -> None:
    required = {"race_id", "driver", "team", "points"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results missing columns: {sorted(missing)}")
    if _has_missing_team(results["team"]):
        raise ValueError("results contain missing team labels")


def _validate_predictions(predictions: pd.DataFrame) -> None:
    required = {"race_id", "driver", "team"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if not ({"strength", "score", "race_probability"} & set(predictions.columns)):
        raise ValueError("predictions require strength, race_probability, or score")
    if _has_missing_team(predictions["team"]):
        raise ValueError("predictions contain missing team labels")
    if predictions.duplicated(["race_id", "driver"]).any():
        raise ValueError("predictions contain duplicate race/driver rows")


def _log_strengths(group: pd.DataFrame, temperature: float) -> np.ndarray:
    """Log-strengths for one race.

    ``strength`` is already a log-strength. ``race_probability`` and ``score``
    are proportional to strength, so their logarithm is used.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if "strength" in group:
        raw = pd.to_numeric(group["strength"], errors="coerce").to_numpy(float)
        if np.isfinite(raw).all():
            return (raw - raw.max()) / temperature
    for column in ("race_probability", "score"):
        if column not in group:
            continue
        raw = pd.to_numeric(group[column], errors="coerce").to_numpy(float)
        if np.isfinite(raw).all() and (raw >= 0).all():
            logs = np.log(np.maximum(raw, 1e-12))
            return (logs - logs.max()) / temperature
    raise ValueError("prediction strengths must be finite and non-negative")


def countback_ranks(points: np.ndarray, position_counts: np.ndarray) -> np.ndarray:
    """Rank entrants (0 = champion) by points, then wins, seconds, thirds, ...

    ``points`` has shape ``(simulations, entrants)`` and ``position_counts``
    ``(simulations, entrants, positions)``. Entrants that are still level after
    the full countback keep their input order, which only happens when their
    simulated seasons are identical in every counted position.
    """
    simulations, entrants = points.shape
    ranks = np.empty((simulations, entrants), dtype=int)
    positions = position_counts.shape[2]
    for simulation in range(simulations):
        keys = [
            -position_counts[simulation, :, position]
            for position in range(positions - 1, -1, -1)
        ]
        keys.append(-points[simulation])
        order = np.lexsort(keys)
        ranks[simulation, order] = np.arange(entrants)
    return ranks


def _completed_position_counts(
    completed: pd.DataFrame, key: str, labels: list[str], positions: int
) -> np.ndarray:
    counts = np.zeros((len(labels), positions))
    if "finish_position" not in completed:
        return counts
    races = completed
    if "event_type" in races:
        races = races[races["event_type"].astype(str).str.lower().isin({"race", "grand prix", "gp"})]
    finish = pd.to_numeric(races["finish_position"], errors="coerce")
    index = {label: number for number, label in enumerate(labels)}
    for label, position in zip(races[key], finish):
        if label in index and pd.notna(position) and 1 <= position <= positions:
            counts[index[label], int(position) - 1] += 1
    return counts


def forecast_championship(
    completed_results: pd.DataFrame,
    future_predictions: pd.DataFrame,
    *,
    simulations: int = 5000,
    seed: int = 0,
    temperature: float = 1.0,
    sprint_race_ids: list[str] | None = None,
    form_drift_per_race: float = 0.0,
    sprints_for_title_status: int | None = None,
) -> ChampionshipForecast:
    """Forecast WDC/WCC from completed points and future race predictions.

    ``completed_results`` must contain only races known at the prediction
    timestamp. ``future_predictions`` must contain only races after that
    timestamp. The function never reads future result columns.

    ``sprint_race_ids`` lists future rounds that also hold a sprint; a second,
    independent order is sampled for each and scored on the sprint scale.
    ``form_drift_per_race`` is the standard deviation of a per-driver random
    walk added to log-strengths race after race. It widens long-horizon
    forecasts, because form measured today is a worse guide to a race ten
    rounds away than to the next one.
    ``sprints_for_title_status`` is how many sprints the clinched/eliminated
    check assumes are still to score; it defaults to the simulated sprints.
    Pass a larger number when the remaining sprints are not known, so the
    check stays a safe bound.
    """
    if simulations < 1:
        raise ValueError("simulations must be positive")
    if form_drift_per_race < 0:
        raise ValueError("form_drift_per_race must be non-negative")
    _validate_results(completed_results)
    _validate_predictions(future_predictions)
    if {"finish_position", "classified"} <= set(completed_results.columns):
        completed = derive_points(completed_results)
        if "points" in completed:
            # Official points win where given: they include half-points races
            # and fastest-lap points that positions alone cannot reproduce.
            official = pd.to_numeric(completed["points"], errors="coerce")
            completed["derived_points"] = official.where(official.notna(), completed["derived_points"])
    else:
        completed = completed_results.copy()
        completed["derived_points"] = pd.to_numeric(completed["points"], errors="coerce").fillna(0.0)
    future = future_predictions.copy()
    completed["_order"] = _race_order(completed["race_id"])
    future["_order"] = _race_order(future["race_id"])
    if set(completed["race_id"]) & set(future["race_id"]):
        raise ValueError("completed and future races overlap")
    if not future.empty and not completed.empty and completed["_order"].max() >= future["_order"].min():
        raise ValueError("future predictions must be chronologically after completed races")
    sprint_ids = set(sprint_race_ids or [])
    unknown_sprints = sprint_ids - set(future["race_id"])
    if unknown_sprints:
        raise ValueError(f"sprint rounds without predictions: {sorted(unknown_sprints)}")

    drivers = sorted(set(completed["driver"]) | set(future["driver"]))
    driver_index = {driver: number for number, driver in enumerate(drivers)}
    # A driver's current team is the one from the latest known race.
    latest_team = (
        pd.concat([completed[["driver", "team", "_order"]], future[["driver", "team", "_order"]]])
        .sort_values("_order")
        .drop_duplicates("driver", keep="last")
        .set_index("driver")["team"]
        .to_dict()
    )
    teams = sorted(set(completed["team"]) | set(future["team"]))
    team_index = {team: number for number, team in enumerate(teams)}
    positions = max(
        int(future.groupby("race_id").size().max()) if not future.empty else 0,
        int(pd.to_numeric(completed.get("finish_position", pd.Series(dtype=float)), errors="coerce").max())
        if "finish_position" in completed and completed["finish_position"].notna().any()
        else 0,
        1,
    )

    base_driver = completed.groupby("driver")["derived_points"].sum()
    base_team = completed.groupby("team")["derived_points"].sum()
    driver_points = np.tile(
        np.array([float(base_driver.get(driver, 0.0)) for driver in drivers]), (simulations, 1)
    )
    team_points = np.tile(
        np.array([float(base_team.get(team, 0.0)) for team in teams]), (simulations, 1)
    )
    driver_counts = np.tile(
        _completed_position_counts(completed, "driver", drivers, positions), (simulations, 1, 1)
    )
    team_counts = np.tile(
        _completed_position_counts(completed, "team", teams, positions), (simulations, 1, 1)
    )

    rng = np.random.default_rng(seed)
    rows = np.arange(simulations)[:, None]
    drift = np.zeros((simulations, len(drivers)))
    race_scale = np.zeros(max(positions, len(RACE_POINTS)))
    race_scale[: len(RACE_POINTS)] = RACE_POINTS
    def sprint_points(race_id: str) -> np.ndarray:
        values = sprint_scale(int(str(race_id)[:4]))
        scale = np.zeros(max(positions, len(values)))
        scale[: len(values)] = values
        return scale

    projected_sprints = 0
    for _, group in future.groupby("_order", sort=True):
        group = group.sort_values("driver")
        entrants = np.array([driver_index[driver] for driver in group["driver"]])
        entrant_teams = np.array([team_index[team] for team in group["team"]])
        strengths = _log_strengths(group, temperature)
        if form_drift_per_race > 0:
            drift += rng.normal(0.0, form_drift_per_race, size=drift.shape)
        current = strengths[None, :] + drift[:, entrants]
        events = [("race", race_scale)]
        if group["race_id"].iloc[0] in sprint_ids:
            events.insert(0, ("sprint", sprint_points(group["race_id"].iloc[0])))
            projected_sprints += 1
        for kind, scale in events:
            noise = rng.gumbel(size=current.shape)
            orders = np.argsort(-(current + noise), axis=1, kind="stable")
            width = orders.shape[1]
            earned = np.broadcast_to(scale[:width], orders.shape)
            np.add.at(driver_points, (rows, entrants[orders]), earned)
            np.add.at(team_points, (rows, entrant_teams[orders]), earned)
            if kind == "race":
                slots = np.broadcast_to(np.arange(width), orders.shape)
                np.add.at(driver_counts, (rows, entrants[orders], slots), 1.0)
                np.add.at(team_counts, (rows, entrant_teams[orders], slots), 1.0)

    projected_races = int(future["race_id"].nunique())
    bound_sprints = max(projected_sprints, sprints_for_title_status or 0)
    # The bound uses the richest sprint scale among the seasons forecast.
    seasons = {int(str(race_id)[:4]) for race_id in future["race_id"]} or {
        int(str(race_id)[:4]) for race_id in completed["race_id"]
    }
    best_sprint = max((sprint_scale(season) for season in seasons), key=lambda scale: scale[0], default=sprint_scale(None))
    # Seasons that paid a fastest-lap point let one entrant add it to each race.
    fastest_laps = sum(
        fastest_lap_point(int(str(race_id)[:4])) for race_id in future["race_id"].unique()
    )
    driver_gain = projected_races * RACE_POINTS[0] + fastest_laps + bound_sprints * best_sprint[0]
    team_gain = (
        projected_races * (RACE_POINTS[0] + RACE_POINTS[1])
        + fastest_laps
        + bound_sprints * (best_sprint[0] + best_sprint[1])
    )
    driver_ranks = countback_ranks(driver_points, driver_counts)
    team_ranks = countback_ranks(team_points, team_counts)
    driver_frame = pd.DataFrame(
        {
            "driver": drivers,
            "team": [latest_team.get(driver) for driver in drivers],
            "current_points": [float(base_driver.get(driver, 0.0)) for driver in drivers],
            "expected_final_points": driver_points.mean(axis=0),
            "points_p05": np.quantile(driver_points, 0.05, axis=0),
            "points_p95": np.quantile(driver_points, 0.95, axis=0),
            "win_probability": (driver_ranks == 0).mean(axis=0),
            "top_three_probability": (driver_ranks < 3).mean(axis=0),
            "expected_final_position": driver_ranks.mean(axis=0) + 1.0,
        }
    )
    driver_frame = driver_frame.join(title_status(driver_frame["current_points"], driver_gain)).sort_values(
        ["win_probability", "expected_final_points", "driver"], ascending=[False, False, True]
    )
    constructor_frame = pd.DataFrame(
        {
            "team": teams,
            "current_points": [float(base_team.get(team, 0.0)) for team in teams],
            "expected_final_points": team_points.mean(axis=0),
            "points_p05": np.quantile(team_points, 0.05, axis=0),
            "points_p95": np.quantile(team_points, 0.95, axis=0),
            "win_probability": (team_ranks == 0).mean(axis=0),
            "expected_final_position": team_ranks.mean(axis=0) + 1.0,
        }
    )
    constructor_frame = constructor_frame.join(
        title_status(constructor_frame["current_points"], team_gain)
    ).sort_values(
        ["win_probability", "expected_final_points", "team"], ascending=[False, False, True]
    )
    return ChampionshipForecast(
        driver=driver_frame.reset_index(drop=True),
        constructor=constructor_frame.reset_index(drop=True),
        simulations=simulations,
        completed_races=int(completed["race_id"].nunique()),
        projected_races=projected_races,
        projected_sprints=projected_sprints,
        title_status_sprints=bound_sprints,
    )


__all__ = [
    "ChampionshipForecast",
    "RACE_POINTS",
    "countback_ranks",
    "describe_title_chances",
    "forecast_championship",
    "sample_orders",
    "title_status",
]

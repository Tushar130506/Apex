"""Read the committed results in ``runs/`` into tables for the dashboard.

Everything here works from files in the repository alone (no lap data, no
network), so the dashboard can show forecasts, standings, model accuracy and
race-pace measurements on a fresh clone. Functions return empty frames or
``None`` when a file is missing rather than raising.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import pandas as pd

RUNS = Path(__file__).resolve().parents[2] / "runs"


def _order(race_id: str) -> int:
    match = re.fullmatch(r"(\d{4})_(\d+)", race_id)
    return int(match.group(1)) * 100 + int(match.group(2)) if match else -1


@dataclass(frozen=True)
class RaceForecast:
    race_id: str
    track: str
    mode: str                 # "pre-weekend" or "after qualifying"
    trained_through: str
    table: pd.DataFrame       # driver, team, grid, win/podium/points probability, expected position
    source: str
    later_calibration: str = ""  # "beta" or "temperature"; "" for forecasts saved before it was recorded


def race_forecasts(runs: Path = RUNS) -> list[RaceForecast]:
    """Every stored single-race forecast, newest race first.

    A race forecast directory holds ``summary.json`` and ``race_forecast.csv``
    (``scripts/predict_race.py``). Where a race has both, the forecast made
    after qualifying comes first.
    """
    found = []
    for summary_path in sorted(Path(runs).glob("forecast_*/summary.json")):
        table_path = summary_path.with_name("race_forecast.csv")
        if not table_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        table = pd.read_csv(table_path).sort_values("race_probability", ascending=False).reset_index(drop=True)
        through = int(summary.get("trained_through_race", 0) or 0)
        mode = summary.get("forecast_mode", "")
        found.append(RaceForecast(
            race_id=str(summary["race_id"]),
            track=str(summary.get("track") or ""),
            mode="after qualifying" if mode and mode != "pre-weekend" else "pre-weekend",
            trained_through=f"{through // 100}_{through % 100}" if through else "",
            table=table,
            source=str(summary_path.parent),
            later_calibration=str(summary.get("later_calibration") or ""),
        ))
    return sorted(found, key=lambda item: (_order(item.race_id), item.mode == "after qualifying"), reverse=True)


@dataclass(frozen=True)
class SeasonForecast:
    season: int
    completed_races: int
    remaining: list[str]
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    source: str


def season_forecast(runs: Path = RUNS) -> SeasonForecast | None:
    """The latest stored season outlook (``scripts/forecast_season.py``)."""
    paths = sorted(Path(runs).glob("season_forecast_*/summary.json"))
    best = None
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        drivers, teams = path.with_name("driver_forecast.csv"), path.with_name("constructor_forecast.csv")
        if not (drivers.exists() and teams.exists()):
            continue
        key = (int(summary.get("season", 0)), int(summary.get("completed_races", 0)))
        if best is None or key > best[0]:
            best = (key, summary, drivers, teams, path.parent)
    if best is None:
        return None
    _, summary, drivers, teams, folder = best
    return SeasonForecast(
        season=int(summary["season"]),
        completed_races=int(summary.get("completed_races", 0)),
        remaining=[f"{item.get('track', item['race_id'])}" for item in summary.get("remaining", [])],
        drivers=pd.read_csv(drivers),
        constructors=pd.read_csv(teams),
        source=str(folder),
    )


def championship_forecast(runs: Path = RUNS) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(drivers, constructors, folder) of the latest stored championship forecast.

    "Latest" is the most completed races of the newest season, read from each
    folder's ``summary.json`` (season from the folder name when the summary has
    none); file times are not used, since a fresh clone sets them in checkout
    order. Empty frames and "" when there is none.
    """
    best = None
    for drivers in Path(runs).glob("*/driver_forecast.parquet"):
        teams = drivers.with_name("constructor_forecast.parquet")
        summary_path = drivers.with_name("summary.json")
        if not (teams.exists() and summary_path.exists()):
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        named = re.search(r"(?<!\d)(\d{4})(?!\d)", drivers.parent.name)
        season = int(summary.get("season") or (named.group(1) if named else 0))
        key = (season, int(summary.get("completed_races", 0)), drivers.parent.name)
        if best is None or key > best[0]:
            best = (key, drivers, teams)
    if best is None:
        return pd.DataFrame(), pd.DataFrame(), ""
    _, drivers, teams = best
    return pd.read_parquet(drivers), pd.read_parquet(teams), str(drivers.parent)


@dataclass(frozen=True)
class ModelAccuracy:
    overall: dict
    by_season: pd.DataFrame
    versus_grid_log_loss: dict
    versus_pole_accuracy_points: float | None
    versus_pole_interval_points: tuple[float, float] | None
    win_calibration: pd.DataFrame
    podium_calibration: pd.DataFrame


def model_accuracy(runs: Path = RUNS) -> ModelAccuracy | None:
    """Walk-forward evaluation (``scripts/evaluate_race_model.py``)."""
    path = Path(runs) / "race_order_walk_forward" / "metrics.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    seasons = pd.DataFrame.from_dict(metrics.get("by_season", {}), orient="index")
    seasons.index.name = "season"
    pole = metrics.get("model_vs_pole_sitter_accuracy")
    # Stored with hits negated (negative = model better); flip back to points.
    interval = (-100 * pole["ci95_high"], -100 * pole["ci95_low"]) if pole else None
    plain = metrics.get("model_minus_pole_sitter_accuracy")
    if plain is None and pole:
        plain = -pole["mean_difference"]
    return ModelAccuracy(
        overall=metrics.get("overall", {}),
        by_season=seasons.reset_index(),
        versus_grid_log_loss=metrics.get("model_vs_grid_only_log_loss", {}),
        versus_pole_accuracy_points=None if plain is None else 100 * plain,
        versus_pole_interval_points=interval,
        win_calibration=pd.DataFrame(metrics.get("win_reliability", [])),
        podium_calibration=pd.DataFrame(metrics.get("podium_reliability", [])),
    )


def feature_tests(runs: Path = RUNS) -> pd.DataFrame:
    """One row per stored feature test (``scripts/compare_features.py --out``)."""
    rows = []
    for path in sorted((Path(runs) / "feature_tests").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        difference = report.get("log_loss_difference", {})
        rows.append({
            "test": path.stem,
            "features": ", ".join(report.get("extra_columns", [])),
            "races": report.get("races"),
            "log_loss_current": report.get("current", {}).get("log_loss"),
            "log_loss_with_features": report.get("with_extra", {}).get("log_loss"),
            "difference": difference.get("mean_difference"),
            "ci95_low": difference.get("ci95_low"),
            "ci95_high": difference.get("ci95_high"),
            "verdict": report.get("verdict"),
        })
    return pd.DataFrame(rows)


def race_pace_tables(runs: Path = RUNS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(circuits, team averages per season) from ``scripts/race_pace_study.py``."""
    folder = Path(runs) / "race_pace"
    circuits = pd.read_csv(folder / "circuits.csv") if (folder / "circuits.csv").exists() else pd.DataFrame()
    teams = pd.DataFrame()
    if (folder / "teams.csv").exists():
        raw = pd.read_csv(folder / "teams.csv")
        if "mixed_conditions" in raw:
            raw = raw[~raw["mixed_conditions"].astype(bool)]
        raw = raw.assign(season=raw["race_id"].str[:4].astype(int))
        teams = (
            raw.groupby(["season", "team"], as_index=False)
            .agg(races=("race_id", "nunique"), pace_gap_pct=("pace_gap_pct", "mean"),
                 deg_rel_s_per_lap=("deg_rel_s_per_lap", "mean"))
            .sort_values(["season", "pace_gap_pct"], ascending=[False, True])
        )
    return circuits, teams


@dataclass(frozen=True)
class StrategyValidation:
    protocol: str
    wear_scale: float
    stop_cost_s: float
    methods: pd.DataFrame      # method, stop-count accuracy and first-stop error with 95% intervals
    drivers: int               # drivers and races every method is scored on (circuit raced the year before)
    races: int
    examples: pd.DataFrame     # per test-season driver: actual plan and the tuned simulator's plan


STRATEGY_METHODS = {
    "simulator_tuned": "Simulator (tuned on 2024)",
    "simulator_untuned": "Simulator (untuned)",
    "last_year_same_circuit": "Repeat last year at this circuit",
    "always_one_stop": "Always one stop",
    "always_hard": "Always hard at the first stop",
}


def strategy_validation(runs: Path = RUNS) -> StrategyValidation | None:
    """Simulator against real strategies (``scripts/validate_strategy.py``), test seasons."""
    folder = Path(runs) / "strategy_validation"
    path = folder / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    test = summary.get("test")
    if not test:
        return None
    rows = []
    for key, label in STRATEGY_METHODS.items():
        stops = test["stop_count_accuracy"].get(key, {})
        first = test["first_stop_abs_error_laps"].get(key, {})
        compound = test.get("first_stop_compound_accuracy", {}).get(key, {})
        if not stops and not compound:
            continue
        rows.append({
            "method": label,
            "stop_accuracy_pct": 100 * stops["mean"] if stops else None,
            "stop_accuracy_range": (f"{100 * stops['ci95_low']:.0f} to {100 * stops['ci95_high']:.0f}"
                                    if stops else ""),
            "compound_accuracy_pct": 100 * compound["mean"] if compound else None,
            "first_stop_error_laps": first.get("mean"),
            "first_stop_error_range": (f"{first['ci95_low']:.1f} to {first['ci95_high']:.1f}" if first else ""),
        })
    scored = test["stop_count_accuracy"].get("simulator_tuned", {})
    calibration_seasons = [int(season) for season in summary.get("calibration_seasons", [])]
    examples = pd.DataFrame()
    if (folder / "drivers.csv").exists():
        drivers = pd.read_csv(folder / "drivers.csv")
        columns = ["race_id", "circuit", "driver", "actual_plan", "tuned_plan"]
        if set(columns) <= set(drivers.columns):
            if calibration_seasons and "season" in drivers:
                drivers = drivers[~drivers["season"].isin(calibration_seasons)]
            examples = drivers[columns].fillna("")
    return StrategyValidation(
        protocol=str(summary.get("protocol", "")),
        wear_scale=float(summary.get("tuned_wear_scale", 1.0)),
        stop_cost_s=float(summary.get("tuned_stop_cost_s", 0.0)),
        methods=pd.DataFrame(rows),
        drivers=int(scored.get("drivers", 0)),
        races=int(scored.get("races", 0)),
        examples=examples,
    )


__all__ = [
    "ModelAccuracy",
    "StrategyValidation",
    "RaceForecast",
    "SeasonForecast",
    "championship_forecast",
    "feature_tests",
    "model_accuracy",
    "race_forecasts",
    "race_pace_tables",
    "season_forecast",
    "strategy_validation",
]

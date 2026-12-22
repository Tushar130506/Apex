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



@dataclass(frozen=True)
class SeasonFinal:
    season: int
    races: int
    sprints: int
    drivers: pd.DataFrame          # position, driver, team, points, wins
    constructors: pd.DataFrame     # position, team, points, wins
    matches_official: bool         # checked against the official totals and none differed


def season_final(season: int, runs: Path = RUNS) -> SeasonFinal | None:
    """Final standings of a finished season (``scripts/final_standings.py``)."""
    folder = Path(runs) / f"season_final_{season}"
    paths = [folder / name for name in ("summary.json", "drivers.csv", "constructors.csv")]
    if not all(path.exists() for path in paths):
        return None
    summary = json.loads(paths[0].read_text(encoding="utf-8"))
    checked = [summary.get(f"{kind}s_checked") for kind in ("driver", "constructor")]
    different = [summary.get(f"{kind}s_different_from_official") for kind in ("driver", "constructor")]
    tables = []
    for path, columns in ((paths[1], ["position", "driver", "team", "points", "wins"]),
                          (paths[2], ["position", "team", "points", "wins"])):
        table = pd.read_csv(path)
        tables.append(table[[column for column in columns if column in table]])
    return SeasonFinal(
        season=int(season), races=int(summary.get("races", 0)), sprints=int(summary.get("sprints", 0)),
        drivers=tables[0], constructors=tables[1],
        matches_official=all(checked) and all(item == [] for item in different),
    )


def latest_season_final(runs: Path = RUNS) -> SeasonFinal | None:
    seasons = [int(path.name.rsplit("_", 1)[1]) for path in Path(runs).glob("season_final_*")
               if path.name.rsplit("_", 1)[1].isdigit()]
    return next((final for final in (season_final(year, runs) for year in sorted(seasons, reverse=True)) if final), None)


def outlook_against_final(outlook: SeasonForecast, final: SeasonFinal) -> pd.DataFrame:
    """The stored season forecast next to what happened, per driver."""
    columns = ["driver", "current_points", "expected_final_points", "win_probability"]
    before = outlook.drivers[[column for column in columns if column in outlook.drivers]]
    table = final.drivers.merge(before, on="driver", how="left")
    if "expected_final_points" in table:
        table["forecast_error"] = table["expected_final_points"] - table["points"]
    return table


SAVED = {"qualifying": "Before qualifying", "race": "Between qualifying and the race", "": "Not shown to be pre-race"}


def forecast_scorecard(runs: Path = RUNS) -> pd.DataFrame:
    """Stored race forecasts against results (``scripts/score_forecasts.py``), oldest first.

    ``saved`` says when git shows the file was committed. Only forecasts with
    ``pre_race`` true count as forecasts.
    """
    path = Path(runs) / "forecast_scorecard" / "scorecard.csv"
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    for column in ("pre_race", "pre_qualifying", "winner_correct"):
        table[column] = table[column].astype(str).str.lower().eq("true") if column in table else False
    table["saved"] = [
        SAVED["qualifying" if quali and race else "race" if race else ""]
        for race, quali in zip(table["pre_race"], table["pre_qualifying"])
    ]
    order = table["race_id"].map(_order)
    return table.assign(_order=order).sort_values(["_order", "forecast"]).drop(columns="_order").reset_index(drop=True)


@dataclass(frozen=True)
class ModelBenchmark:
    races: int
    first_race: str
    last_race: str
    labels: dict[str, str]         # metric key -> label
    lower_is_better: list[str]     # metric keys where less is better
    scores: pd.DataFrame           # model, uses, one column per metric; APEX first
    verdicts: pd.DataFrame         # model, one column per metric: "APEX better", "not established", "APEX worse"
    counts: dict[str, int]
    level_with_apex: list[str]     # models with no established difference on any metric
    notes: list[str]


def model_benchmark(runs: Path = RUNS) -> ModelBenchmark | None:
    """APEX against publicly available kinds of model (``scripts/benchmark_models.py``).

    Returns None when the file is missing, being rewritten or has no models.
    """
    path = Path(runs) / "model_benchmark" / "summary.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    models, apex = report.get("models") or [], report.get("apex") or {}
    if not models or not apex.get("overall"):
        return None
    metrics = report.get("metrics") or {}
    labels = {key: value.get("label", key) for key, value in metrics.items() if key in apex["overall"]}
    scores = [{"model": apex.get("name", "APEX"), "uses": "grid, session pace, form",
               **{key: apex["overall"].get(key) for key in labels}}]
    verdicts = []
    for model in models:
        name = model.get("name", model.get("id"))
        scores.append({"model": name, "uses": model.get("uses", ""),
                       **{key: model.get("overall", {}).get(key) for key in labels}})
        verdicts.append({"model": name, **{key: model.get("versus_apex", {}).get(key, {}).get("verdict", "")
                                           for key in labels}})
    names = {model.get("id"): model.get("name", model.get("id")) for model in models}
    protocol = report.get("protocol") or {}
    return ModelBenchmark(
        races=int(apex["overall"].get("races") or protocol.get("races") or 0),
        first_race=str(protocol.get("first_race", "")), last_race=str(protocol.get("last_race", "")),
        labels=labels, lower_is_better=[key for key in labels if metrics[key].get("higher_is_better") is False],
        scores=pd.DataFrame(scores), verdicts=pd.DataFrame(verdicts),
        counts={str(key): int(value) for key, value in (report.get("verdict_counts") or {}).items()},
        level_with_apex=[names.get(item, str(item))
                         for item in report.get("no_established_difference_on_any_metric") or []],
        notes=[str(note) for note in report.get("notes") or []],
    )


PREDICTION_COLUMNS = [
    "race_id", "season", "track", "driver", "team", "team_canonical", "grid_position", "quali_rank",
    "practice_rank", "driver_points_fast", "race_probability", "podium_probability", "points_probability",
    "expected_position", "predicted_position", "finish_position", "classified", "status", "points",
    "training_races", "training_through_race",
]


def race_predictions(runs: Path = RUNS) -> pd.DataFrame:
    """The published race-order model's walk-forward predictions, one row per driver and race.

    Each race was predicted by a model fitted on earlier races only
    (``scripts/evaluate_race_model.py``); results sit next to them. Sorted by race.
    """
    path = Path(runs) / "race_order_walk_forward" / "race_predictions.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["race_id", "season", "track", "driver"])
    table = pd.read_parquet(path)
    table = table[[column for column in PREDICTION_COLUMNS if column in table]].copy()
    table["round"] = table["race_id"].str.split("_").str[1].astype(int)
    return table.sort_values(["season", "round", "predicted_position"]).reset_index(drop=True)


def grand_prix_points(predictions: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(drivers, constructors) by Grand Prix points of a season. Sprint points are not in these files."""
    rows = predictions[predictions["season"].eq(season)]
    if rows.empty or "points" not in rows:
        return pd.DataFrame(), pd.DataFrame()
    rows = rows.assign(points=pd.to_numeric(rows["points"], errors="coerce").fillna(0),
                       win=pd.to_numeric(rows["finish_position"], errors="coerce").eq(1))
    tables = []
    for key in ("driver", "team"):
        table = (rows.groupby(key, as_index=False).agg(points=("points", "sum"), wins=("win", "sum"))
                 .sort_values(["points", "wins"], ascending=False).reset_index(drop=True))
        table.insert(0, "position", range(1, len(table) + 1))
        tables.append(table)
    return tables[0], tables[1]


def title_odds(season: int, runs: Path = RUNS, top: int = 4) -> pd.DataFrame:
    """Title probability before each race for the drivers who were ever most likely (walk-forward)."""
    path = Path(runs) / "race_order_championship_walk_forward" / "wdc_checkpoints.parquet"
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_parquet(path, columns=["season", "before_race_id", "driver", "win_probability"])
    table = table[table["season"].eq(season)]
    table["round"] = table["before_race_id"].str.split("_").str[1].astype(int)
    best = table.groupby("driver")["win_probability"].max().nlargest(top).index
    return table[table["driver"].isin(best)].sort_values(["round", "driver"]).reset_index(drop=True)


# --- lap tables ------------------------------------------------------------

def with_session(laps: pd.DataFrame) -> pd.DataFrame:
    """Adds ``race_id``, ``round`` and ``session`` from the session id."""
    parts = laps["session_id"].astype(str).str.extract(r"^[a-z0-9]+_(\d{4})_(\d+)_(.+)$")
    return laps.assign(race_id=parts[0] + "_" + parts[1],
                       round=pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int),
                       session=parts[2].fillna("Other"))


def stints(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver and stint of one session: laps run, compound and median clean lap."""
    laps = laps[laps["stint_id"].gt(0)]
    if laps.empty:
        return pd.DataFrame(columns=["driver", "stint_id", "compound", "first_lap", "last_lap", "laps",
                                     "start_age", "median_lap_s"])
    clean = laps["lap_time_s"].where(laps["valid"])
    table = laps.assign(_clean=clean).groupby(["driver", "stint_id"], as_index=False).agg(
        compound=("compound", "first"), first_lap=("lap_no", "min"), last_lap=("lap_no", "max"),
        start_age=("tyre_age", "min"), median_lap_s=("_clean", "median"))
    table["laps"] = table["last_lap"] - table["first_lap"] + 1
    return table


def round_summary(laps: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per round of a season's laps (:func:`with_session`): sessions, winner and race facts."""
    race = laps[laps["session"].eq("Race")]
    table = laps.groupby(["round", "race_id"], as_index=False).agg(
        track=("track", "first"), sessions=("session", "nunique"), laps=("lap_no", "size"))
    neutral = race["track_status"].astype(str).str.contains("[4567]")
    facts = race.assign(_clean=race["lap_time_s"].where(race["valid"]), _neutral=neutral).groupby("race_id").agg(
        race_laps=("lap_no", "max"), median_lap_s=("_clean", "median"), neutralised_pct=("_neutral", "mean"))
    facts["neutralised_pct"] *= 100
    used = race[race["stint_id"].gt(0)].groupby(["race_id", "driver"])["stint_id"].nunique() - 1
    facts["stops_per_driver"] = used.groupby("race_id").mean()
    table = table.merge(facts, left_on="race_id", right_index=True, how="left")
    if not predictions.empty:
        winners = predictions[predictions["finish_position"].eq(1)].set_index("race_id")["driver"]
        favourites = predictions[predictions["predicted_position"].eq(1)].set_index("race_id")["driver"]
        table["winner"], table["favourite"] = table["race_id"].map(winners), table["race_id"].map(favourites)
    return table.sort_values("round").reset_index(drop=True)


__all__ = [
    "ModelBenchmark",
    "SeasonFinal",
    "forecast_scorecard",
    "grand_prix_points",
    "latest_season_final",
    "model_benchmark",
    "outlook_against_final",
    "race_predictions",
    "round_summary",
    "season_final",
    "stints",
    "title_odds",
    "with_session",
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

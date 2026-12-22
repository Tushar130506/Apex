"""One race weekend: starting grid, the races to add, and the saved forecast.

Shared by ``scripts/race_weekend.py`` (one command for a weekend),
``scripts/fetch_weekend.py`` and ``scripts/predict_race.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd

from apex.features.form_features import race_order
from apex.models.forecast import add_upcoming_race, append_missing_results, predict_race
from apex.models.race_order import later_calibration_record

PIT_LANE = 0
SHOWN = [
    "predicted_position", "driver", "team", "grid_position", "race_probability",
    "podium_probability", "points_probability", "expected_position",
]


def starting_grid(entries: pd.DataFrame, overrides: dict[str, int]) -> pd.Series:
    """Qualifying order with penalised cars moved to their slots.

    A slot of :data:`PIT_LANE` (0) is a pit-lane start: the car gets grid 0
    and the cars on the grid fill slots 1 to field size minus pit starters.
    """
    unknown = set(overrides) - set(entries["driver"])
    if unknown:
        raise ValueError(f"not in qualifying: {sorted(unknown)}")
    pit = {driver for driver, slot in overrides.items() if slot == PIT_LANE}
    placed = {driver: slot for driver, slot in overrides.items() if slot != PIT_LANE}
    on_grid = len(entries) - len(pit)
    slots = sorted(placed.values())
    if len(set(slots)) != len(slots) or not all(1 <= slot <= on_grid for slot in slots):
        raise ValueError(f"grid slots must be distinct and between 1 and {on_grid}")
    order = entries.sort_values("qualifying_position")["driver"]
    rest = iter(driver for driver in order if driver not in overrides)
    taken = {slot: driver for driver, slot in placed.items()}
    grid = {taken[slot] if slot in taken else next(rest): slot for slot in range(1, on_grid + 1)}
    grid.update({driver: PIT_LANE for driver in pit})
    return entries["driver"].map(grid)


def parse_grid(items: list[str]) -> dict[str, int]:
    """``["ANT=6", "LEC=pit"]`` -> ``{"ANT": 6, "LEC": 0}``."""
    overrides = {}
    for item in items:
        driver, sep, slot = item.partition("=")
        if not sep or not driver:
            raise ValueError(f"expected DRIVER=SLOT or DRIVER=PIT, got {item!r}")
        value, code = slot.strip().upper(), driver.strip().upper()
        if code in overrides:
            raise ValueError(f"{code} is given more than one grid slot")
        overrides[code] = PIT_LANE if value == "PIT" else int(value)
    return overrides


def grid_table(entries: pd.DataFrame) -> pd.DataFrame:
    """Entry list for ``--entries``: grid order, pit-lane starters last."""
    return entries.assign(_pit=entries["grid_position"].eq(PIT_LANE)).sort_values(["_pit", "grid_position"])[
        ["driver", "team", "grid_position", "qualifying_best_lap_s"]
    ]


def extra_result_files(features: pd.DataFrame, race_id: str, folder: str | Path = "data/manual") -> list[Path]:
    """Completed races in ``folder`` (``YYYY_round.csv``) after the feature table and before ``race_id``."""
    last = int(race_order(features["race_id"]).max())
    target = int(race_order(pd.Series([race_id])).iloc[0])
    found = []
    for path in Path(folder).glob("*.csv"):
        match = re.fullmatch(r"(\d{4})_(\d+)", path.stem)
        if match and last < int(match.group(1)) * 100 + int(match.group(2)) < target:
            found.append(path)
    return sorted(found, key=lambda path: int(race_order(pd.Series([path.stem])).iloc[0]))


def forecast_summary(
    forecast: pd.DataFrame, race_id: str, track: str | None, extra_results: list[str | Path] = ()
) -> dict:
    """``summary.json`` content for a forecast sorted by predicted position."""
    return {
        "race_id": race_id,
        "track": track,
        "forecast_mode": str(forecast["forecast_mode"].iloc[0]),
        "trained_on_races": int(forecast["training_races"].iloc[0]),
        "trained_through_race": int(forecast["training_through_race"].iloc[0]),
        "win_temperature": float(forecast["temperature"].iloc[0]),
        **{key: value for key, value in later_calibration_record(forecast).items() if key != "beta_race_id"},
        "predicted_winner": str(forecast["driver"].iloc[0]),
        "predicted_winner_probability": float(forecast["race_probability"].iloc[0]),
        "extra_results": [str(path) for path in extra_results],
        "missing_weekend_inputs": [
            column for column in str(forecast["missing_weekend_inputs"].iloc[0]).split(", ") if column
        ],
    }


def forecast_and_save(
    table: pd.DataFrame,
    race_id: str,
    track: str | None,
    entries: pd.DataFrame | None,
    out: str | Path,
    *,
    extra_results: list[str | Path] = (),
    calibration_races: int = 40,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Forecast one unrun race and write ``race_forecast.{parquet,csv}`` and ``summary.json``."""
    for path in extra_results:
        table = append_missing_results(table, pd.read_csv(path))
    table = add_upcoming_race(table, race_id, track, entries)
    forecast = predict_race(table, race_id, calibration_races=calibration_races, seed=seed)
    forecast["team"] = forecast["team_canonical"]
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    forecast.to_parquet(output / "race_forecast.parquet", index=False)
    forecast[SHOWN].to_csv(output / "race_forecast.csv", index=False, float_format="%.4f")
    summary = forecast_summary(forecast, race_id, track, extra_results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return forecast, summary


__all__ = [
    "PIT_LANE",
    "SHOWN",
    "extra_result_files",
    "forecast_and_save",
    "forecast_summary",
    "grid_table",
    "parse_grid",
    "starting_grid",
]

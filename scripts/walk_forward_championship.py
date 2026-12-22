#!/usr/bin/env python
"""Run race-by-race predictions and WDC checkpoints across seasons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import CIRCUITS_FILE, race_order
from apex.models.championship import countback_ranks
from apex.models.season_walk_forward import expanding_season_predictions

FIRST_SPRINT_SEASON = 2021
SPRINT_FILES = ["data/processed/sprint_results.parquet", "data/manual/sprint_results_*.csv"]


def load_calendar(path: str | Path) -> pd.DataFrame:
    """Scheduled rounds (``race_id``) from the circuit reference table."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["race_id"])
    return pd.read_csv(path)[["race_id"]].drop_duplicates()


def load_sprints(paths: list[str]) -> pd.DataFrame:
    """Completed sprint results (``race_id``, ``driver``, ``points``) from parquet or CSV files.

    Patterns are expanded and missing files skipped; a sprint held in more than
    one file keeps the row of the file listed last.
    """
    files = [found for path in paths for found in sorted(Path().glob(path))]
    frames = [(pd.read_csv if file.suffix == ".csv" else pd.read_parquet)(file) for file in files]
    if not frames:
        return pd.DataFrame(columns=["race_id", "season", "driver", "points"])
    sprints = pd.concat(frames, ignore_index=True)
    missing = {"race_id", "driver", "points"} - set(sprints.columns)
    if missing:
        raise ValueError(f"sprint results missing columns: {sorted(missing)}")
    sprints["season"] = sprints["race_id"].astype(str).str[:4].astype(int)
    return sprints.drop_duplicates(["race_id", "driver"], keep="last").reset_index(drop=True)


def season_champion(results: pd.DataFrame, sprints: pd.DataFrame | None = None) -> str:
    """Drivers' champion of one season: Grand Prix plus sprint points, ties split by countback.

    ``results`` holds the Grand Prix rows (``driver``, ``points``,
    ``finish_position``) and ``sprints`` that season's sprint rows
    (``driver``, ``points``). Level points go to the driver with more Grand
    Prix wins, then more second places, and so on.
    """
    points = results.groupby("driver")["points"].sum()
    if sprints is not None and not sprints.empty:
        points = points.add(sprints.groupby("driver")["points"].sum(), fill_value=0)
    finish = pd.to_numeric(results["finish_position"], errors="coerce")
    counts = (
        results.assign(_position=finish).dropna(subset=["_position"])
        .astype({"_position": int}).groupby(["driver", "_position"]).size().unstack(fill_value=0)
    )
    positions = int(counts.columns.max()) if not counts.empty else 1
    counts = counts.reindex(index=points.index, columns=range(1, positions + 1), fill_value=0)
    ranks = countback_ranks(points.to_numpy(dtype=float)[None, :], counts.to_numpy(dtype=float)[None, :, :])[0]
    return str(points.index[int(np.argmin(ranks))])


def checkpoint_scores(
    checkpoints: pd.DataFrame,
    data: pd.DataFrame,
    calendar: pd.DataFrame | None = None,
    sprints: pd.DataFrame | None = None,
) -> dict:
    """Score title probabilities against the champion of each finished season.

    The champion is decided as the championship is (:func:`season_champion`):
    the table's Grand Prix points plus the points of ``sprints`` (completed
    sprint results), level points split by countback. A season still in
    progress is skipped: one whose calendar rounds are not all in the table,
    or whose table races were not all checkpointed.
    """
    scheduled = pd.Series(dtype=int)
    if calendar is not None and not calendar.empty:
        scheduled = race_order(calendar["race_id"]) // 100
    rows = []
    for season, group in checkpoints.groupby("season"):
        season_rows = data[data["season"].eq(season)]
        if group["before_race_id"].nunique() < season_rows["race_id"].nunique():
            continue
        if season_rows["race_id"].nunique() < int(scheduled.eq(season).sum()):
            continue
        season_sprints = None if sprints is None else sprints[sprints["season"].eq(season)]
        champion = season_champion(season_rows, season_sprints)
        for race_id, board in group.groupby("before_race_id", sort=False):
            probability = float(board.loc[board["driver"].eq(champion), "win_probability"].sum())
            rows.append(
                {
                    "season": int(season),
                    "before_race_id": race_id,
                    "remaining_races": int(board["remaining_races"].iloc[0]),
                    "champion": champion,
                    "champion_probability": probability,
                    "favourite": board.sort_values("win_probability", ascending=False)["driver"].iloc[0],
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return {"checkpoints": 0}
    return {
        "checkpoints": len(table),
        "seasons": sorted(table["season"].unique().tolist()),
        "champion_was_favourite": float((table["favourite"] == table["champion"]).mean()),
        "mean_champion_probability": float(table["champion_probability"].mean()),
        "champion_log_loss": float(-np.log(table["champion_probability"].clip(lower=1e-4)).mean()),
        "by_phase": {
            phase: {
                "checkpoints": int(len(rows_)),
                "champion_was_favourite": float((rows_["favourite"] == rows_["champion"]).mean()),
                "mean_champion_probability": float(rows_["champion_probability"].mean()),
            }
            for phase, rows_ in table.groupby(
                pd.cut(table["remaining_races"], [0, 6, 12, 18, 30], labels=["1-6 left", "7-12 left", "13-18 left", "19+ left"]),
                observed=True,
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--out", default="runs/race_order_championship_walk_forward")
    parser.add_argument("--seed-through", type=int, default=2022, help="last season used only for training")
    parser.add_argument("--simulations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calendar", default=str(CIRCUITS_FILE),
                        help="CSV of scheduled race_ids; rounds not in --features are simulated, and an unfinished season is not scored")
    parser.add_argument("--sprint-results", nargs="*", default=SPRINT_FILES,
                        help="parquet or CSV files (patterns allowed) of completed sprint results, counted towards the champion")
    args = parser.parse_args()

    data = pd.read_parquet(args.features)
    calendar = load_calendar(args.calendar)
    sprints = load_sprints(args.sprint_results)
    seasons = sorted(data["season"].unique().tolist())
    lacking = [season for season in seasons
               if season > args.seed_through and season >= FIRST_SPRINT_SEASON and not sprints["season"].eq(season).any()]
    if lacking:
        raise SystemExit(
            f"no sprint results for {lacking}, so their champions cannot be scored; build them with "
            "scripts/build_race_results.py --event-type sprint (see scripts/rebuild_data.py) and pass --sprint-results"
        )
    predictions, checkpoints = expanding_season_predictions(
        data,
        seed_seasons=[season for season in seasons if season <= args.seed_through],
        forecast_seasons=[season for season in seasons if season > args.seed_through],
        championship_simulations=args.simulations,
        seed=args.seed,
        calendar=calendar,
    )
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output / "race_predictions.parquet", index=False)
    checkpoints.to_parquet(output / "wdc_checkpoints.parquet", index=False)
    scores = checkpoint_scores(checkpoints, data, calendar, sprints)
    (output / "wdc_checkpoint_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "predicted_races": int(predictions["race_id"].nunique()),
                "wdc_checkpoints": int(checkpoints["before_race_id"].nunique()),
                "wdc_checkpoint_scores": scores,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

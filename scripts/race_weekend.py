#!/usr/bin/env python
"""Forecast a race weekend in one command.

  python scripts/race_weekend.py --race-id 2026_22
  python scripts/race_weekend.py --race-id 2026_22 --grid ANT=6 LEC=PIT

- Finds the event name from the season schedule (Jolpica, cached).
- Adds every completed race in ``data/manual/<YYYY_round>.csv`` that the
  feature table does not have yet.
- If qualifying is published, builds the starting grid (``--grid`` for
  penalties or pit-lane starts), writes ``data/manual/<race_id>_grid.csv``
  and forecasts with it into ``runs/forecast_<race_id>_post_qualifying``.
  Otherwise, or with ``--pre-weekend``, it makes the form-only forecast into
  ``runs/forecast_<race_id>``.

Practice pace is not used for races after the feature table (it needs F1TV
lap data); qualifying times and the grid are.
"""
from __future__ import annotations

import argparse
import http.client
import json
from pathlib import Path
import sys
import urllib.error

import pandas as pd

sys.path.insert(0, "src")
from apex.ingestion.jolpica import qualifying, races
from apex.weekend import SHOWN, extra_result_files, forecast_and_save, grid_table, parse_grid, starting_grid


def event_name(season: int, round_number: int) -> str | None:
    for race in races(f"{season}"):
        if int(race["round"]) == round_number:
            return race["raceName"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race-id", required=True, help="YYYY_round")
    parser.add_argument("--track", default=None, help="event name; looked up from the schedule when left out")
    parser.add_argument("--grid", nargs="*", default=[], help="penalties as DRIVER=SLOT or DRIVER=PIT")
    parser.add_argument("--pre-weekend", action="store_true", help="form-only forecast even if qualifying is out")
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--manual", default="data/manual", help="folder with completed-race CSVs and grids")
    parser.add_argument("--out", default=None, help="output folder (default runs/forecast_<race_id>[_post_qualifying])")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        season, round_number = (int(part) for part in args.race_id.split("_"))
        overrides = parse_grid(args.grid)
    except ValueError as error:
        parser.error(str(error))
    if args.pre_weekend and overrides:
        parser.error("--grid cannot be combined with --pre-weekend (the grid comes from qualifying)")

    track = args.track or event_name(season, round_number)
    if track is None:
        parser.error(f"{args.race_id} is not on the {season} schedule; pass --track")
    features = pd.read_parquet(args.features)
    if args.race_id in set(features["race_id"]):
        # Before anything is written: the stored forecast and grid of a race are its pre-race record.
        parser.error(f"{args.race_id} has been run and is in the feature table; there is nothing left to forecast. "
                     "Stored forecasts are scored in runs/forecast_scorecard (scripts/score_forecasts.py)")
    extra = extra_result_files(features, args.race_id, args.manual)

    entries = None
    if not args.pre_weekend:
        entries = qualifying(season, round_number)
        if entries.empty:
            if overrides:
                parser.error(f"--grid needs qualifying results, and none are published for {args.race_id} yet")
            print(f"Qualifying for {args.race_id} is not published yet: making the pre-weekend forecast.")
            entries = None
        else:
            try:
                entries["grid_position"] = starting_grid(entries, overrides)
            except ValueError as error:
                parser.error(str(error))
            entries = grid_table(entries)
            grid_path = Path(args.manual) / f"{args.race_id}_grid.csv"
            entries.to_csv(grid_path, index=False)
            print(f"Starting grid written to {grid_path}")
    suffix = "_post_qualifying" if entries is not None else ""
    out = args.out or f"runs/forecast_{args.race_id}{suffix}"

    forecast, summary = forecast_and_save(
        features, args.race_id, track, entries, out, extra_results=extra, seed=args.seed
    )
    print(json.dumps(summary, indent=2))
    print(forecast[SHOWN].head(10).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    try:
        main()
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
        raise SystemExit(f"No answer from the results or lap-time service ({error}). Nothing was lost: check the "
                         "internet connection, or wait an hour if it says 429, and run the same command again.")

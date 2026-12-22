#!/usr/bin/env python
"""Forecast a race that has not been run yet.

Before qualifying only prior-race form is used. Pass ``--entries`` with a
starting grid (and optionally ``qualifying_best_lap_s``) for the
post-qualifying model.

  python scripts/predict_race.py --race-id 2026_22 --track "Qatar Grand Prix" \
      --extra-results data/manual/2026_20.csv data/manual/2026_21.csv
  python scripts/predict_race.py ... --entries data/manual/2026_22_grid.csv

For a whole weekend in one command see ``scripts/race_weekend.py``.
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from apex.weekend import SHOWN, forecast_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--extra-results", nargs="*", default=[], help="CSV files of completed races missing from --features")
    parser.add_argument("--race-id", required=True, help="YYYY_round of the race to forecast")
    parser.add_argument("--track", default=None, help="Event name as used in the feature table")
    parser.add_argument("--entries", default=None, help="CSV with driver and optionally team, grid_position, qualifying_best_lap_s")
    parser.add_argument("--calibration-races", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    features = pd.read_parquet(args.features)
    if args.race_id in set(features["race_id"]):
        parser.error(f"{args.race_id} has been run and is in the feature table; there is nothing left to forecast")
    entries = pd.read_csv(args.entries) if args.entries else None
    forecast, summary = forecast_and_save(
        features, args.race_id, args.track, entries,
        args.out or f"runs/forecast_{args.race_id}", extra_results=args.extra_results,
        calibration_races=args.calibration_races, seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    print(forecast[SHOWN].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()

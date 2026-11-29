#!/usr/bin/env python
"""Masked backtest for forecasts made with only the grid published.

Each of the last ``--races`` completed races is forecast from earlier races
with its practice and qualifying-time columns blanked, as for a race after
qualifying where Jolpica has the order but not the times and there is no
practice data. Three models are scored on the winner (uncalibrated):

- full_true:   full model, real values (reference)
- full_masked: full model, blanks filled with the training median (old behaviour)
- reduced:     model trained without the blanked columns (what predict_race does)

  python scripts/masked_backtest.py --out runs/feature_tests/masked_weekend_inputs.csv
  python scripts/masked_backtest.py --keep-qualifying   # qualifying times known, practice missing
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import ORDER_MODEL_COLUMNS, build_order_features, race_order
from apex.models.forecast import completed_orders
from apex.models.race_order import RaceOrderModel

MASKED = [
    "quali_gap_pct", "quali_rank", "best_lap_gap_pct", "practice_gap_pct", "practice_rank",
    "degradation_rel", "team_quali_gap_pct_now", "practice_wet_lap_fraction",
    "prior_track_safety_car_lap_rate",
]

QUALIFYING = ["quali_gap_pct", "quali_rank", "team_quali_gap_pct_now"]


def winner_scores(strengths: np.ndarray, winner: np.ndarray) -> tuple[float, int]:
    probability = np.exp(strengths - strengths.max())
    probability /= probability.sum()
    return float(-np.log(probability[winner][0])), int(np.argmax(probability) == np.flatnonzero(winner)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--races", type=int, default=40)
    parser.add_argument("--out", default=None, help="per-race CSV")
    parser.add_argument("--keep-qualifying", action="store_true",
                        help="blank only practice and track columns (qualifying times published)")
    args = parser.parse_args()

    features = build_order_features(pd.read_parquet(args.features))
    features["_order"] = race_order(features["race_id"])
    blank = [column for column in MASKED if not (args.keep_qualifying and column in QUALIFYING)]
    reduced = [column for column in ORDER_MODEL_COLUMNS if column not in blank]
    rows = []
    for target_order in completed_orders(features)[-args.races:]:
        train = features[features["_order"] < target_order]
        target = features[features["_order"] == target_order]
        winner = pd.to_numeric(target["finish_position"], errors="coerce").eq(1).to_numpy()
        if winner.sum() != 1:
            continue
        masked = target.copy()
        masked[blank] = np.nan
        row = {"race_id": target["race_id"].iloc[0]}
        for name, columns, rows_in in (
            ("full_true", ORDER_MODEL_COLUMNS, target),
            ("full_masked", ORDER_MODEL_COLUMNS, masked),
            ("reduced", reduced, masked),
        ):
            model = RaceOrderModel(columns=list(columns)).fit(train)
            row[f"{name}_log_loss"], row[f"{name}_hit"] = winner_scores(model.strengths(rows_in), winner)
        rows.append(row)
        print(row, flush=True)

    table = pd.DataFrame(rows)
    print(table.mean(numeric_only=True).to_string())
    difference = table["reduced_log_loss"] - table["full_masked_log_loss"]
    boot = [difference.sample(len(difference), replace=True, random_state=i).mean() for i in range(2000)]
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"reduced - full_masked log loss: {difference.mean():.3f} (95% interval {low:.3f} to {high:.3f})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()

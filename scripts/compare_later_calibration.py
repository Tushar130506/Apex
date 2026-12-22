#!/usr/bin/env python
"""Apply the pre-registered rule: beta map or temperature for the places behind the winner.

  python scripts/evaluate_race_model.py                       # published: beta map
  python scripts/evaluate_race_model.py --later-calibration temperature \
      --out runs/race_order_walk_forward_temperature
  python scripts/compare_later_calibration.py

Both prediction files come from the full walk-forward of the published model
(scripts/evaluate_race_model.py), identical except for how places 2-3 are
calibrated. The rule was applied on 18 December 2026 and passed, so the beta
map is now the published default. Rule (fixed before the results were seen): adopt the beta map if
and only if (a) the paired race-bootstrap 95% interval of the podium log-loss
difference lies entirely below zero and (b) winner log loss and winner
accuracy are unchanged (any change below 0.001).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import race_order
from apex.models.race_order import paired_bootstrap, reliability_table

PODIUM_EDGES = (0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0)
NOISE = 1e-3


def per_race(predictions: pd.DataFrame) -> pd.DataFrame:
    """Winner log loss and hit, podium log loss and Brier score for each completed race."""
    frame = predictions.copy()
    frame["_finish"] = pd.to_numeric(frame["finish_position"], errors="coerce")
    frame = frame[frame["_finish"].eq(1).groupby(frame["race_id"]).transform("any")]
    podium = frame["_finish"].le(3).astype(float)
    p = frame["podium_probability"].clip(1e-6, 1 - 1e-6)
    frame["_podium_log_loss"] = -(podium * np.log(p) + (1 - podium) * np.log1p(-p))
    frame["_podium_brier"] = (frame["podium_probability"] - podium) ** 2
    rank = frame.groupby("race_id")["race_probability"].rank(method="first", ascending=False)
    winners = frame[frame["_finish"].eq(1)].set_index("race_id")
    grouped = frame.groupby("race_id")
    return pd.DataFrame(
        {
            "season": grouped["season"].first(),
            "winner_log_loss": -np.log(winners["race_probability"].clip(lower=1e-12)),
            "winner_hit": rank[frame["_finish"].eq(1)].eq(1).astype(float).set_axis(winners.index),
            "podium_log_loss": grouped["_podium_log_loss"].mean(),
            "podium_brier": grouped["_podium_brier"].mean(),
        }
    )


def decide(report: dict) -> dict:
    podium = report["podium_log_loss"]["difference"]
    winner_loss = report["winner_log_loss"]["difference"]["mean_difference"]
    winner_accuracy = report["winner_accuracy"]["difference"]["mean_difference"]
    rule_a = podium["ci95_high"] < 0
    rule_b = abs(winner_loss) < NOISE and abs(winner_accuracy) < NOISE
    return {
        "a_podium_interval_below_zero": bool(rule_a),
        "b_winner_unchanged": bool(rule_b),
        "adopt_beta": bool(rule_a and rule_b),
    }


def compare(baseline: pd.DataFrame, candidate: pd.DataFrame) -> dict:
    before, after = per_race(baseline), per_race(candidate)
    # The published run gains races after the temperature run was stored; those are left out.
    extra = after.index.difference(before.index)
    order = race_order(pd.Series(after.index, index=after.index))
    shared = order[order.index.isin(before.index)]
    if len(before.index.difference(after.index)) or shared.empty or (order[extra] <= shared.max()).any():
        raise ValueError("the two prediction files do not score the same races")
    candidate = candidate[~candidate["race_id"].isin(extra)]
    chronological = race_order(pd.Series(before.index)).argsort(kind="stable").to_numpy()
    before = before.iloc[chronological]
    after = after.reindex(before.index)
    report: dict = {"races": int(len(before)), "first_race": before.index[0], "last_race": before.index[-1]}
    for metric, column in (
        ("podium_log_loss", "podium_log_loss"),
        ("podium_brier", "podium_brier"),
        ("winner_log_loss", "winner_log_loss"),
        ("winner_accuracy", "winner_hit"),
    ):
        report[metric] = {
            "temperature": float(before[column].mean()),
            "beta": float(after[column].mean()),
            "difference": paired_bootstrap(after[column].to_numpy(), before[column].to_numpy()),
        }
    report["by_season_podium_log_loss"] = {
        str(season): {
            "races": int(len(rows)),
            "temperature": float(rows["podium_log_loss"].mean()),
            "beta": float(after.loc[rows.index, "podium_log_loss"].mean()),
            "difference": paired_bootstrap(
                after.loc[rows.index, "podium_log_loss"].to_numpy(), rows["podium_log_loss"].to_numpy()
            ),
        }
        for season, rows in before.groupby("season")
    }
    reliability = {}
    for name, frame in (("temperature", baseline), ("beta", candidate)):
        finish = pd.to_numeric(frame["finish_position"], errors="coerce")
        reliability[name] = reliability_table(
            frame, "podium_probability", finish.le(3), edges=PODIUM_EDGES
        ).to_dict("records")
    report["podium_reliability"] = reliability
    if {"beta_a", "beta_b"} <= set(candidate.columns):
        maps = candidate.groupby("race_id", sort=False)[["beta_a", "beta_b"]].first()
        report["beta_map"] = {
            "a_range": [float(maps["beta_a"].min()), float(maps["beta_a"].max())],
            "b_range": [float(maps["beta_b"].min()), float(maps["beta_b"].max())],
            "last": {"race_id": maps.index[-1], "a": float(maps["beta_a"].iloc[-1]), "b": float(maps["beta_b"].iloc[-1])},
        }
    report["decision"] = decide(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="runs/race_order_walk_forward_temperature/race_predictions.parquet")
    parser.add_argument("--candidate", default="runs/race_order_walk_forward/race_predictions.parquet")
    parser.add_argument("--out", default="runs/race_order_walk_forward/later_calibration_comparison.json")
    args = parser.parse_args()
    report = compare(pd.read_parquet(args.baseline), pd.read_parquet(args.candidate))
    report["baseline"], report["candidate"] = args.baseline, args.candidate
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

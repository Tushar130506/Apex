#!/usr/bin/env python
"""Measure each driver's practice long-run pace for every race weekend since 2023.

  python scripts/long_run_study.py --seasons 2023 2024 2025 2026
  python scripts/long_run_study.py --describe   # rank correlations with the finish

Lap data come from OpenF1 (no account) and are cached in data/raw/openf1; the
first run of a season downloads about 65 practice sessions. Writes
runs/long_run_pace/long_runs.csv (one row per race and driver with a long run)
and, with --describe, runs/long_run_pace/summary.json from that table.
Test the feature with ``python scripts/compare_features.py --set long_run
--first-season 2024 --last-season 2025``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import build_order_features
from apex.features.long_run_pace import PRACTICE, add_long_run_pace, long_run_pace
from apex.ingestion.openf1_laps import load_season

COMPARED = ["long_run_gap_pct", "quali_gap_pct", "practice_gap_pct"]


def describe(features: pd.DataFrame) -> dict:
    """Coverage and mean within-race Spearman correlation with the finish.

    Correlations use the same rows for every column: drivers with a finishing
    position, a long run, a qualifying time and practice laps.
    """
    frame = features[features["season"].ge(2023)].copy()
    frame["finish"] = pd.to_numeric(frame["finish_position"], errors="coerce")
    frame["finish"] = frame["finish"].where(frame["finish"].gt(0))
    report = {}
    for label, seasons in (("2023", [2023]), ("2024-2025", [2024, 2025]), ("2026", [2026])):
        rows = frame[frame["season"].isin(seasons)]
        if rows.empty:
            continue
        shared = rows.dropna(subset=["finish", *COMPARED])
        ranks = shared.groupby("race_id")[COMPARED + ["finish"]].corr(method="spearman")
        finish = ranks.xs("finish", level=1)[COMPARED]
        report[label] = {
            "races": int(rows["race_id"].nunique()),
            "races_with_long_runs": int(rows.dropna(subset=["long_run_gap_pct"])["race_id"].nunique()),
            "drivers_with_long_run_share": float(rows["long_run_gap_pct"].notna().mean()),
            "winners_with_long_run_share": float(rows.loc[rows["finish"].eq(1), "long_run_gap_pct"].notna().mean()),
            "rows_compared": int(len(shared)),
            "races_compared": int(finish.dropna().shape[0]),
            "mean_spearman_with_finish": {column: float(finish[column].mean()) for column in COMPARED},
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--compound-pace", default="runs/compound_pace/races.csv")
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet",
                        help="race table with results (for --describe)")
    parser.add_argument("--out", default="runs/long_run_pace")
    parser.add_argument("--describe", action="store_true", help="summarise the stored table instead of measuring")
    args = parser.parse_args()
    output = Path(args.out)
    if args.describe:
        features = build_order_features(pd.read_parquet(args.features))
        report = describe(add_long_run_pace(features, pd.read_csv(output / "long_runs.csv")))
        (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    compounds = pd.read_csv(args.compound_pace)
    tables = []
    for season in sorted(args.seasons):
        table = long_run_pace(load_season(season, sessions=PRACTICE), compounds)
        drivers = table.groupby("race_id").size()
        print(f"{season}: {len(drivers)} weekends, median {drivers.median():.0f} drivers with a long run", flush=True)
        tables.append(table)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(output / "long_runs.csv", index=False, float_format="%.4f")
    print(f"-> {output / 'long_runs.csv'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Measure each tyre compound's pace and wear in every dry race since 2023.

  python scripts/compound_pace_study.py --seasons 2023 2024 2025 2026

Lap times and pit stops from Jolpica, compounds and set ages from OpenF1
(both cached under data/raw). Races flagged wet or mixed in
runs/race_pace/races.csv, or with wet tyres, are left out. Writes
runs/compound_pace/races.csv (one row per race) and summary.json (medians
and spread over races).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, "src")
from apex.features.compound_pace import DRY, add_compounds, fit_compound_pace
from apex.features.race_pace import clean_race_laps
from apex.ingestion.jolpica import race_laps, races
from apex.ingestion.openf1 import race_sessions, stints
from apex.strategy.validation import match_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--race-pace", default="runs/race_pace/races.csv")
    parser.add_argument("--out", default="runs/compound_pace")
    args = parser.parse_args()
    measured = pd.read_csv(args.race_pace).set_index("race_id")
    rows, skipped = [], {}
    for season in args.seasons:
        sessions = match_sessions(races(f"{season}"), race_sessions(season))
        for race in races(f"{season}"):
            race_id = f"{season}_{race['round']}"
            if race_id not in measured.index:
                skipped[race_id] = "not in the race-pace table"
                continue
            if bool(measured.loc[race_id, "mixed_conditions"]):
                skipped[race_id] = "wet or mixed conditions"
                continue
            if race_id not in sessions:
                skipped[race_id] = "no OpenF1 session"
                continue
            stint_table = stints(sessions[race_id])
            if not stint_table["compound"].isin(DRY).all():
                skipped[race_id] = "wet or unknown tyres used"
                continue
            try:
                laps, pits = race_laps(season, int(race["round"]))
                result = fit_compound_pace(add_compounds(clean_race_laps(laps, pits), stint_table))
            except ValueError as error:
                skipped[race_id] = str(error)
                continue
            rows.append({"race_id": race_id, "season": season, "circuit": measured.loc[race_id, "circuit"],
                         **result})
            print(f"{race_id:8s} {measured.loc[race_id, 'circuit']:14s} "
                  + "  ".join(f"{c[0]} {result[f'offset_{c}']:+.2f}s {result[f'deg_{c}']:+.3f}/lap" for c in DRY),
                  flush=True)
    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "races.csv", index=False, float_format="%.4f")
    summary = {"races": len(table), "skipped": skipped}
    for column in ("offset_SOFT", "offset_HARD", "deg_SOFT", "deg_MEDIUM", "deg_HARD"):
        values = table[column].dropna()
        summary[column] = {"races": int(len(values)), "median": float(values.median()),
                           "p10": float(values.quantile(0.1)), "p90": float(values.quantile(0.9))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "skipped"}, indent=1))


if __name__ == "__main__":
    main()

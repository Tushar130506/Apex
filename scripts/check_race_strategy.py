#!/usr/bin/env python
"""Check the strategy simulator on one race, with and without its stint limit.

  python scripts/check_race_strategy.py --race-id 2026_22 --circuit losail

For races after the race-pace table (so not in the season validation), with
the same set-up as scripts/validate_strategy.py: circuit wear and race
progress from ``runs/race_pace/races.csv`` rows before the race, pit loss
from earlier races at the circuit, the settings tuned in
``runs/strategy_validation/summary.json``, compound pace measured in earlier
races (``runs/compound_pace``), each lead-lap finisher started on
their real tyre. Each plan is simulated twice: with the race's Pirelli stint
limit (``apex.strategy.regulations``) and without one. Writes
runs/strategy_validation/race_checks/<race_id>.csv.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from apex.features.compound_pace import compound_table
from apex.features.form_features import race_order
from apex.features.race_pace import circuit_table
from apex.ingestion.jolpica import race_laps, races
from apex.ingestion.openf1 import race_sessions
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions
from apex.strategy.regulations import max_stint_laps
from apex.strategy.validation import best_plan, match_sessions, pit_loss_estimate


def describe(plan) -> str:
    return " / ".join(f"L{lap} {compound}" for lap, compound in plan.stops)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--circuit", required=True, help="circuit key in runs/race_pace/races.csv, e.g. losail")
    parser.add_argument("--race-pace", default="runs/race_pace/races.csv")
    parser.add_argument("--summary", default="runs/strategy_validation/summary.json")
    parser.add_argument("--compound-pace", default="runs/compound_pace/races.csv",
                        help="measured compound figures; races before this one are used (empty to skip)")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--out", default="runs/strategy_validation/race_checks")
    args = parser.parse_args()
    from validate_strategy import race_data

    season = int(args.race_id.split("_")[0])
    sessions = match_sessions(races(str(season)), race_sessions(season))
    data = race_data(args.race_id, sessions.get(args.race_id))
    if data is None or not data["plans"]:
        raise SystemExit(f"no laps, stints or usable plans for {args.race_id}")

    measured = pd.read_csv(args.race_pace)
    target_order = int(race_order(pd.Series([args.race_id])).iloc[0])
    earlier = measured[race_order(measured["race_id"]).lt(target_order)]
    table = circuit_table(earlier).set_index("circuit")
    if args.circuit in table.index:
        row = table.loc[args.circuit]
        pace = ParametricPace.from_race_pace(
            float(row["progress_s_per_lap"]), float(row["deg_s_per_lap"]), float(row["deg_quad_s_per_lap2"]),
            provenance=f"race_pace:{args.circuit}:{int(row['races'])}races_before",
        )
    else:
        pace = ParametricPace()
    if args.compound_pace and Path(args.compound_pace).exists():
        compounds = pd.read_csv(args.compound_pace)
        compounds = compounds[race_order(compounds["race_id"]).lt(target_order)]
        if not compounds.empty:
            found = compound_table(compounds, args.circuit)
            pace = pace.with_compounds(
                {"SOFT": found["offset_SOFT"], "HARD": found["offset_HARD"]},
                {"SOFT": found["deg_diff_SOFT"], "HARD": found["deg_diff_HARD"]},
                provenance=f"{pace.fit_provenance}+compounds:{found['races']}races_before",
            )
    same = earlier[earlier["circuit"].eq(args.circuit)]["race_id"]
    frames = []
    for race_id in same:
        try:
            frames.append(race_laps(*(int(part) for part in race_id.split("_")))[1])
        except ValueError:
            pass
    pit_loss = pit_loss_estimate(pd.concat(frames)) if frames else pit_loss_estimate(data["pits"].iloc[:0])

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    settings = {"tuned": (summary["tuned_wear_scale"], summary["tuned_stop_cost_s"]), "untuned": (1.0, 0.0)}
    limit = max_stint_laps(args.race_id)
    rows, cache = [], {}
    for plan in data["plans"]:
        row = {"race_id": args.race_id, "driver": plan.driver, "start_compound": plan.start_compound,
               "actual_stops": plan.n_stops, "actual_first_stop": plan.first_stop,
               "actual_plan": describe(plan), "stint_limit": limit, "pit_loss_s": round(pit_loss, 2),
               "pace_model": pace.fit_provenance}
        for with_limit in (True, False):
            base = Assumptions(pit_loss_mean=pit_loss, max_stint_laps=limit if with_limit else None)
            for name, (scale, cost) in settings.items():
                key = (plan.start_compound, plan.start_tyre_age, with_limit, scale)
                if key not in cache:
                    cache[key] = best_plan(pace, data["total_laps"], plan.start_compound, plan.start_tyre_age,
                                           replace(base, deg_mult_scale=scale), n=args.samples)[1]
                means = cache[key]
                best = min(means, key=lambda option: means[option] + cost * len(option.stops))
                tag = f"{name}_{'limit' if with_limit else 'no_limit'}"
                row[f"{tag}_stops"] = len(best.stops)
                row[f"{tag}_plan"] = describe(best)
        rows.append(row)
    frame = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"{args.race_id}.csv", index=False)
    pd.set_option("display.width", 220)
    print(frame.drop(columns=["race_id", "pace_model", "stint_limit", "pit_loss_s"]).to_string(index=False))
    print(f"stint limit {limit}, pit loss {pit_loss:.1f}s, {pace.fit_provenance}")


if __name__ == "__main__":
    main()

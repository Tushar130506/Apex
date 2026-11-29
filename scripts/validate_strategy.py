#!/usr/bin/env python
"""Check the strategy simulator against the strategies teams actually ran.

  python scripts/validate_strategy.py --seasons 2024 2025 2026

For every dry race in the seasons given, the simulator is set up from
earlier races only: the circuit's tyre wear and race progress from
``runs/race_pace/races.csv`` rows before the race, the median pit-lane time
at the circuit in earlier seasons. Each lead-lap finisher starts on the tyre
they really started on, and the simulator picks the plan with the lowest
expected time. Tyre compounds come from OpenF1 (2023 on), lap times and pit
stops from Jolpica; both are cached under data/raw.

Compared with two baselines: always one stop, and repeat what lead-lap
finishers did at the same circuit the year before. Writes
runs/strategy_validation/{drivers.csv,races.csv,summary.json}.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import race_order
from apex.features.race_pace import circuit_table
from apex.ingestion.jolpica import race_laps, races
from apex.ingestion.openf1 import race_sessions, stints
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions
from apex.strategy.validation import (
    actual_plans,
    as_strategy,
    best_plan,
    match_sessions,
    pit_loss_estimate,
)


def bootstrap_interval(values: np.ndarray, groups: np.ndarray, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, resampling whole races (drivers in a race are not independent)."""
    rng = np.random.default_rng(seed)
    labels = np.unique(groups)
    by_group = {label: values[groups == label] for label in labels}
    means = []
    for _ in range(rounds):
        picked = rng.choice(labels, size=len(labels), replace=True)
        means.append(np.concatenate([by_group[label] for label in picked]).mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def race_data(race_id: str, session_key: int | None) -> dict | None:
    season, round_number = (int(part) for part in race_id.split("_"))
    try:
        laps, pits = race_laps(season, round_number)
    except ValueError:
        return None
    if laps.empty or session_key is None:
        return None
    total = int(laps["lap_no"].max())
    completed = laps.groupby("driver")["lap_no"].max()
    finishers = sorted(completed[completed.eq(total)].index)
    stint_table = stints(session_key)
    wet = stint_table["compound"].isin(["INTERMEDIATE", "WET"]).any()
    return {
        "total_laps": total,
        "finishers": finishers,
        "pits": pits,
        "stints": stint_table,
        "wet": bool(wet),
        "plans": actual_plans(stint_table, pits, finishers),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--race-pace", default="runs/race_pace/races.csv")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--out", default="runs/strategy_validation")
    args = parser.parse_args()

    measured = pd.read_csv(args.race_pace)
    measured["_order"] = race_order(measured["race_id"])
    seasons = sorted(set(args.seasons) | {min(args.seasons) - 1})
    sessions: dict[str, int] = {}
    for season in seasons:
        sessions.update(match_sessions(races(f"{season}"), race_sessions(season)))

    cache: dict[str, dict | None] = {}

    def load(race_id: str) -> dict | None:
        if race_id not in cache:
            cache[race_id] = race_data(race_id, sessions.get(race_id))
        return cache[race_id]

    def pits_of(race_id: str) -> pd.DataFrame | None:
        season, round_number = (int(part) for part in race_id.split("_"))
        try:
            return race_laps(season, round_number)[1]
        except ValueError:
            return None

    driver_rows, race_rows, skipped = [], [], {}
    targets = measured[measured["season"].isin(args.seasons)].sort_values("_order")
    for _, target in targets.iterrows():
        race_id, circuit = target["race_id"], target["circuit"]
        if bool(target["mixed_conditions"]):
            skipped[race_id] = "wet or mixed conditions"
            continue
        data = load(race_id)
        if data is None:
            skipped[race_id] = "no laps or no OpenF1 session"
            continue
        if data["wet"]:
            skipped[race_id] = "wet tyres used"
            continue
        if not data["plans"]:
            skipped[race_id] = "no usable driver plans"
            continue

        earlier = measured[measured["_order"].lt(target["_order"])]
        table = circuit_table(earlier).set_index("circuit")
        if circuit in table.index:
            row = table.loc[circuit]
            pace = ParametricPace.from_race_pace(
                float(row["progress_s_per_lap"]), float(row["deg_s_per_lap"]), float(row["deg_quad_s_per_lap2"]),
                provenance=f"race_pace:{circuit}:{int(row['races'])}races_before",
            )
        else:
            pace = ParametricPace()
        same_circuit = earlier[earlier["circuit"].eq(circuit)].sort_values("_order")
        pit_frames = [frame for frame in (pits_of(rid) for rid in same_circuit["race_id"]) if frame is not None]
        pit_loss = pit_loss_estimate(pd.concat(pit_frames)) if pit_frames else pit_loss_estimate(data["pits"].iloc[:0])
        assumptions = Assumptions(pit_loss_mean=pit_loss)

        # Baseline: what lead-lap finishers did at this circuit last time.
        previous = load(same_circuit["race_id"].iloc[-1]) if not same_circuit.empty else None
        previous_stops = previous_first_fraction = None
        if previous is not None and not previous["wet"] and previous["plans"]:
            previous_stops = Counter(plan.n_stops for plan in previous["plans"]).most_common(1)[0][0]
            firsts = [plan.first_stop / previous["total_laps"] for plan in previous["plans"] if plan.first_stop]
            previous_first_fraction = float(np.median(firsts)) if firsts else None

        total = data["total_laps"]
        extra = [as_strategy(plan) for plan in data["plans"]]
        picks = {}
        for plan in data["plans"]:
            key = (plan.start_compound, plan.start_tyre_age)
            if key not in picks:
                picks[key] = best_plan(pace, total, plan.start_compound, plan.start_tyre_age, assumptions,
                                       n=args.samples, extra=extra)
        for plan in data["plans"]:
            best, means = picks[(plan.start_compound, plan.start_tyre_age)]
            actual = as_strategy(plan)
            best_first = best.stops[0][0] if best.stops else None
            driver_rows.append({
                "race_id": race_id,
                "circuit": circuit,
                "driver": plan.driver,
                "total_laps": total,
                "start_compound": plan.start_compound,
                "actual_stops": plan.n_stops,
                "actual_first_stop": plan.first_stop,
                "actual_plan": " / ".join(f"L{lap} {compound}" for lap, compound in plan.stops),
                "sim_stops": len(best.stops),
                "sim_first_stop": best_first,
                "sim_plan": " / ".join(f"L{lap} {compound}" for lap, compound in best.stops),
                "actual_plan_gap_s": means.get(actual, np.nan) - means[best],
                "last_year_stops": previous_stops,
                "last_year_first_stop": None if previous_first_fraction is None else round(previous_first_fraction * total),
                "pit_loss_s": pit_loss,
                "pace_model": pace.fit_provenance,
            })
        race_rows.append({
            "race_id": race_id, "circuit": circuit, "total_laps": total, "drivers": len(data["plans"]),
            "pit_loss_s": round(pit_loss, 2), "deg_s_per_lap": pace.deg["MEDIUM"],
            "pace_model": pace.fit_provenance,
        })
        print(f"{race_id} {circuit}: {len(data['plans'])} drivers, pit loss {pit_loss:.1f}s", flush=True)

    drivers = pd.DataFrame(driver_rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drivers.to_csv(out / "drivers.csv", index=False, float_format="%.3f")
    pd.DataFrame(race_rows).to_csv(out / "races.csv", index=False)
    summary = summarise(drivers)
    summary["skipped"] = skipped
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "skipped"}, indent=2))


def summarise(drivers: pd.DataFrame) -> dict:
    groups = drivers["race_id"].to_numpy()

    def rate(hit: pd.Series, mask: pd.Series | None = None) -> dict:
        mask = hit.notna() if mask is None else mask & hit.notna()
        values = hit[mask].astype(float).to_numpy()
        low, high = bootstrap_interval(values, groups[mask.to_numpy()])
        return {"mean": float(values.mean()), "ci95_low": low, "ci95_high": high,
                "drivers": int(mask.sum()), "races": int(drivers.loc[mask, "race_id"].nunique())}

    has_last_year = drivers["last_year_stops"].notna()
    stops = {
        "simulator": rate(drivers["sim_stops"].eq(drivers["actual_stops"])),
        "always_one_stop": rate(drivers["actual_stops"].eq(1)),
        "simulator_where_last_year_known": rate(drivers["sim_stops"].eq(drivers["actual_stops"]), has_last_year),
        "last_year_same_circuit": rate(drivers["last_year_stops"].eq(drivers["actual_stops"]), has_last_year),
    }
    both_first = drivers["actual_first_stop"].notna() & drivers["sim_first_stop"].notna()
    first = {
        "simulator_abs_error_laps": rate((drivers["sim_first_stop"] - drivers["actual_first_stop"]).abs(), both_first),
        "last_year_abs_error_laps": rate(
            (drivers["last_year_first_stop"] - drivers["actual_first_stop"]).abs(),
            both_first & drivers["last_year_first_stop"].notna(),
        ),
        "simulator_abs_error_laps_where_last_year_known": rate(
            (drivers["sim_first_stop"] - drivers["actual_first_stop"]).abs(),
            both_first & drivers["last_year_first_stop"].notna(),
        ),
    }
    return {
        "drivers": int(len(drivers)),
        "races": int(drivers["race_id"].nunique()),
        "stop_count_accuracy": stops,
        "first_stop_lap": first,
        "actual_stop_counts": {str(k): int(v) for k, v in drivers["actual_stops"].value_counts().sort_index().items()},
        "simulator_stop_counts": {str(k): int(v) for k, v in drivers["sim_stops"].value_counts().sort_index().items()},
        "median_actual_plan_gap_s": float(drivers["actual_plan_gap_s"].median()),
    }


if __name__ == "__main__":
    main()

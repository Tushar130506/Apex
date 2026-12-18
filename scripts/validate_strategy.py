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

The simulator has no notion of track position, so two settings are tuned
on the calibration seasons (default 2024) only: a scale on tyre wear and a
time cost per stop beyond the pit lane (rejoining in traffic). The other
seasons are the test. Compared with two baselines on the same drivers:
always one stop, and repeat what lead-lap finishers did at the same circuit
the year before. Writes runs/strategy_validation/{drivers.csv,
configurations.csv,calibration_grid.csv,races.csv,plan_times.csv,summary.json};
plan_times.csv holds each driver's best expected time at one, two and three
stops for every wear scale (scripts/strategy_choice.py uses it).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import race_order
from apex.features.compound_pace import compound_table
from apex.features.race_pace import circuit_table
from apex.ingestion.jolpica import race_laps, races
from apex.ingestion.openf1 import race_sessions, stints
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions
from apex.strategy.regulations import max_stint_laps
from apex.strategy.choice_model import STOP_COUNTS
from apex.strategy.validation import (
    actual_plans,
    best_plan,
    match_sessions,
    pit_loss_estimate,
    red_flag_race,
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
    parser.add_argument("--calibration-seasons", type=int, nargs="+", default=[2024],
                        help="seasons used to tune wear scale and stop cost; the rest are the test")
    parser.add_argument("--wear-scales", type=float, nargs="+", default=[0.7, 1.0, 1.4, 2.0])
    parser.add_argument("--stop-costs", type=float, nargs="+", default=[0.0, 3.0, 6.0, 10.0, 15.0])
    parser.add_argument("--compound-pace", default="runs/compound_pace/races.csv",
                        help="measured compound pace and wear (scripts/compound_pace_study.py); the figures "
                             "from races before each target replace the generic compound assumptions")
    parser.add_argument("--generic-compounds", action="store_true",
                        help="ignore --compound-pace and use the generic compound assumptions")
    parser.add_argument("--context-seasons", type=int, nargs="+", default=None,
                        help="also load these seasons' OpenF1 sessions (for last year's race); lets one "
                             "season be run on its own with the same baselines as a multi-season run")
    parser.add_argument("--from-results", action="store_true",
                        help="re-score the stored configurations.csv and drivers.csv in --out without simulating")
    args = parser.parse_args()
    # The untuned simulator (wear scale 1, no stop cost) is always scored as well.
    args.wear_scales = sorted(set(args.wear_scales) | {1.0})
    args.stop_costs = sorted(set(args.stop_costs) | {0.0})

    if args.from_results:
        out = Path(args.out)
        stored = pd.read_csv(out / "drivers.csv")
        stored = stored.drop(columns=[c for c in stored.columns if c.startswith(("tuned_", "untuned_"))])
        previous = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        finish(stored, pd.read_csv(out / "configurations.csv"), previous.get("skipped", {}),
               args.calibration_seasons, out)
        return

    measured = pd.read_csv(args.race_pace)
    measured["_order"] = race_order(measured["race_id"])
    compounds = None
    if args.compound_pace and not args.generic_compounds:
        compounds = pd.read_csv(args.compound_pace)
        compounds["_order"] = race_order(compounds["race_id"])
    seasons = sorted(set(args.seasons) | {min(args.seasons) - 1} | set(args.context_seasons or []))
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

    driver_rows, race_rows, config_rows, time_rows, skipped = [], [], [], [], {}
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
        if red_flag_race(data["pits"]):
            skipped[race_id] = "red flag (tyres changed during the stoppage)"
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
        if compounds is not None:
            earlier_compounds = compounds[compounds["_order"].lt(target["_order"])]
            if not earlier_compounds.empty:
                found = compound_table(earlier_compounds, circuit)
                pace = pace.with_compounds(
                    {"SOFT": found["offset_SOFT"], "HARD": found["offset_HARD"]},
                    {"SOFT": found["deg_diff_SOFT"], "HARD": found["deg_diff_HARD"]},
                    provenance=f"{pace.fit_provenance}+compounds:{found['races']}races_before",
                )
        same_circuit = earlier[earlier["circuit"].eq(circuit)].sort_values("_order")
        pit_frames = [frame for frame in (pits_of(rid) for rid in same_circuit["race_id"]) if frame is not None]
        pit_loss = pit_loss_estimate(pd.concat(pit_frames)) if pit_frames else pit_loss_estimate(data["pits"].iloc[:0])
        assumptions = Assumptions(pit_loss_mean=pit_loss, max_stint_laps=max_stint_laps(race_id))

        # Baseline: what lead-lap finishers did at this circuit last time.
        previous = load(same_circuit["race_id"].iloc[-1]) if not same_circuit.empty else None
        previous_stops = previous_first_fraction = previous_compound = None
        previous_shares = {count: None for count in STOP_COUNTS}
        if previous is not None and not previous["wet"] and previous["plans"]:
            previous_stops = Counter(plan.n_stops for plan in previous["plans"]).most_common(1)[0][0]
            counted = Counter(min(plan.n_stops, STOP_COUNTS[-1]) for plan in previous["plans"])
            previous_shares = {count: counted[count] for count in STOP_COUNTS}
            fitted = [plan.stops[0][1] for plan in previous["plans"] if plan.stops]
            previous_compound = Counter(fitted).most_common(1)[0][0] if fitted else None
            firsts = [plan.first_stop / previous["total_laps"] for plan in previous["plans"] if plan.first_stop]
            previous_first_fraction = float(np.median(firsts)) if firsts else None

        total = data["total_laps"]
        means_by = {}
        for plan in data["plans"]:
            key = (plan.start_compound, plan.start_tyre_age)
            for scale in args.wear_scales:
                if (key, scale) not in means_by:
                    _, means_by[(key, scale)] = best_plan(
                        pace, total, plan.start_compound, plan.start_tyre_age,
                        replace(assumptions, deg_mult_scale=scale), n=args.samples,
                    )
        for plan in data["plans"]:
            key = (plan.start_compound, plan.start_tyre_age)
            row = {
                "race_id": race_id,
                "season": int(race_id[:4]),
                "circuit": circuit,
                "driver": plan.driver,
                "total_laps": total,
                "start_compound": plan.start_compound,
                "actual_stops": plan.n_stops,
                "actual_first_stop": plan.first_stop,
                "actual_plan": " / ".join(f"L{lap} {compound}" for lap, compound in plan.stops),
                "last_year_stops": previous_stops,
                "last_year_first_stop": None if previous_first_fraction is None else round(previous_first_fraction * total),
                "last_year_first_compound": previous_compound,
                "pit_loss_s": pit_loss,
                "pace_model": pace.fit_provenance,
                **{f"last_year_drivers_{count}_stops": previous_shares[count] for count in STOP_COUNTS},
            }
            for scale in args.wear_scales:
                means = means_by[(key, scale)]
                for cost in args.stop_costs:
                    # A per-stop cost adds the same time to every draw, so it shifts the mean exactly.
                    best = min(means, key=lambda option: means[option] + cost * len(option.stops))
                    config_rows.append({
                        **{name: row[name] for name in ("race_id", "season", "driver")},
                        "wear_scale": scale, "stop_cost_s": cost,
                        "sim_stops": len(best.stops),
                        "sim_first_stop": best.stops[0][0] if best.stops else None,
                        "sim_plan": " / ".join(f"L{lap} {compound}" for lap, compound in best.stops),
                    })
                # Best expected time at each stop count, for the stop-count choice model.
                time_row = {"race_id": race_id, "season": row["season"], "driver": plan.driver, "wear_scale": scale}
                for count in STOP_COUNTS:
                    times = [value for option, value in means.items() if len(option.stops) == count]
                    time_row[f"time_{count}_stops"] = min(times) if times else None
                time_rows.append(time_row)
            driver_rows.append(row)
        race_rows.append({
            "race_id": race_id, "circuit": circuit, "total_laps": total, "drivers": len(data["plans"]),
            "pit_loss_s": round(pit_loss, 2), "deg_s_per_lap": pace.deg["MEDIUM"],
            "pace_model": pace.fit_provenance,
        })
        print(f"{race_id} {circuit}: {len(data['plans'])} drivers, pit loss {pit_loss:.1f}s", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(race_rows).to_csv(out / "races.csv", index=False)
    pd.DataFrame(time_rows).to_csv(out / "plan_times.csv", index=False, float_format="%.3f")
    finish(pd.DataFrame(driver_rows), pd.DataFrame(config_rows), skipped, args.calibration_seasons, out)


def finish(drivers: pd.DataFrame, configs: pd.DataFrame, skipped: dict, calibration_seasons: list[int],
           out: Path) -> None:
    """Tune on the calibration seasons, score the rest, write the result files."""
    configs.to_csv(out / "configurations.csv", index=False)
    calibration = configs[configs["season"].isin(calibration_seasons)].merge(
        drivers[["race_id", "driver", "actual_stops", "actual_first_stop"]], on=["race_id", "driver"])
    calibration["hit"] = calibration["sim_stops"].eq(calibration["actual_stops"])
    calibration["first_error"] = (calibration["sim_first_stop"] - calibration["actual_first_stop"]).abs()
    scores = (calibration.groupby(["wear_scale", "stop_cost_s"])
              .agg(stop_accuracy=("hit", "mean"), first_stop_error=("first_error", "mean")).reset_index()
              .sort_values(["stop_accuracy", "first_stop_error"], ascending=[False, True]))
    scores.to_csv(out / "calibration_grid.csv", index=False, float_format="%.4f")
    chosen = scores.iloc[0]
    tuned = (float(chosen["wear_scale"]), float(chosen["stop_cost_s"]))

    def attach(frame: pd.DataFrame, config: tuple[float, float], prefix: str) -> pd.DataFrame:
        picked = configs[configs["wear_scale"].eq(config[0]) & configs["stop_cost_s"].eq(config[1])]
        picked = picked[["race_id", "driver", "sim_stops", "sim_first_stop", "sim_plan"]]
        return frame.merge(picked.rename(columns=lambda c: c.replace("sim_", f"{prefix}_")), on=["race_id", "driver"])

    drivers = attach(attach(drivers, (1.0, 0.0), "untuned"), tuned, "tuned")
    drivers.to_csv(out / "drivers.csv", index=False, float_format="%.3f")
    test = drivers[~drivers["season"].isin(calibration_seasons)]
    summary = {
        "protocol": (
            "Each race simulated from earlier races only. Wear scale and per-stop cost tuned on "
            f"{calibration_seasons}, scored on the other seasons."
        ),
        "calibration_seasons": list(calibration_seasons),
        "tuned_wear_scale": tuned[0],
        "tuned_stop_cost_s": tuned[1],
        "test": summarise(test),
        "all_seasons": summarise(drivers),
        "skipped": skipped,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(scores.head(8).to_string(index=False))
    print(json.dumps(summary["test"], indent=2))


def summarise(drivers: pd.DataFrame) -> dict:
    groups = drivers["race_id"].to_numpy()

    def rate(values: pd.Series, mask: pd.Series) -> dict:
        mask = mask & values.notna()
        picked = values[mask].astype(float).to_numpy()
        low, high = bootstrap_interval(picked, groups[mask.to_numpy()])
        return {"mean": float(picked.mean()), "ci95_low": low, "ci95_high": high,
                "drivers": int(mask.sum()), "races": int(drivers.loc[mask, "race_id"].nunique())}

    # Every method is scored on the same drivers: those whose circuit was run the year before.
    known = drivers["last_year_stops"].notna()
    actual = drivers["actual_stops"]
    stops = {
        "simulator_tuned": rate(drivers["tuned_stops"].eq(actual), known),
        "simulator_untuned": rate(drivers["untuned_stops"].eq(actual), known),
        "last_year_same_circuit": rate(drivers["last_year_stops"].eq(actual), known),
        "always_one_stop": rate(actual.eq(1), known),
    }
    first_known = known & drivers["actual_first_stop"].notna() & drivers["last_year_first_stop"].notna()

    def error(column: str) -> pd.Series:
        return (drivers[column] - drivers["actual_first_stop"]).abs()

    first = {
        "simulator_tuned": rate(error("tuned_first_stop"), first_known & drivers["tuned_first_stop"].notna()),
        "simulator_untuned": rate(error("untuned_first_stop"), first_known & drivers["untuned_first_stop"].notna()),
        "last_year_same_circuit": rate(error("last_year_first_stop"), first_known),
    }
    # Paired with the same driver's last-year error; positive = closer to the real first stop than last year.
    last_year_error = error("last_year_first_stop")
    first_minus_last_year = {
        f"simulator_{name}": rate(last_year_error - error(f"{name}_first_stop"),
                                  first_known & drivers[f"{name}_first_stop"].notna())
        for name in ("tuned", "untuned")
    }
    # Compound fitted at the first stop, for drivers who stopped.
    def first_compound(plans: pd.Series) -> pd.Series:
        return plans.fillna("").str.extract(r"^L\d+ (\w+)", expand=False)

    actual_compound = first_compound(drivers["actual_plan"])
    stopped = known & actual_compound.notna()
    compound = {
        "simulator_tuned": rate(first_compound(drivers["tuned_plan"]).eq(actual_compound), stopped),
        "simulator_untuned": rate(first_compound(drivers["untuned_plan"]).eq(actual_compound), stopped),
        "always_hard": rate(actual_compound.eq("HARD"), stopped),
    }
    if "last_year_first_compound" in drivers:
        compound["last_year_same_circuit"] = rate(drivers["last_year_first_compound"].eq(actual_compound),
                                                  stopped & drivers["last_year_first_compound"].notna())

    def paired(other: pd.Series) -> dict:
        tuned_hit = drivers["tuned_stops"].eq(actual).astype(float)
        return rate(tuned_hit - other.astype(float), known)

    hits = {
        "always_one_stop": actual.eq(1),
        "last_year_same_circuit": drivers["last_year_stops"].eq(actual),
        "simulator_untuned": drivers["untuned_stops"].eq(actual),
    }
    tuned_minus = {name: paired(hit) for name, hit in hits.items()}

    # Race level: the most common stop count among each race's lead-lap finishers.
    def modal(series: pd.Series) -> float:
        return float(series.mode().min())

    by_race = drivers[known].groupby("race_id").agg(
        actual=("actual_stops", modal), simulator_tuned=("tuned_stops", modal),
        simulator_untuned=("untuned_stops", modal), last_year_same_circuit=("last_year_stops", "first"))
    by_race["always_one_stop"] = 1.0
    race_level = {
        column: {"matched": int(by_race[column].eq(by_race["actual"]).sum()), "races": int(len(by_race))}
        for column in ("simulator_tuned", "simulator_untuned", "last_year_same_circuit", "always_one_stop")
    }
    return {
        "drivers": int(len(drivers)),
        "races": int(drivers["race_id"].nunique()),
        "stop_count_accuracy": stops,
        "tuned_minus_baseline_stop_accuracy": tuned_minus,
        "race_level_stop_count": race_level,
        "first_stop_abs_error_laps": first,
        "first_stop_laps_closer_than_last_year": first_minus_last_year,
        "first_stop_compound_accuracy": compound,
        "actual_stop_counts": {str(k): int(v) for k, v in actual.value_counts().sort_index().items()},
        "tuned_stop_counts": {str(k): int(v) for k, v in drivers["tuned_stops"].value_counts().sort_index().items()},
    }


if __name__ == "__main__":
    main()

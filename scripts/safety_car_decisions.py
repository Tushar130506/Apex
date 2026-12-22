#!/usr/bin/env python
"""Pit or stay out when a safety car or VSC comes out: the simulator against simple rules.

  python scripts/safety_car_decisions.py            # fetch (cached), simulate, score
  python scripts/safety_car_decisions.py --from-rows  # re-score the stored rows only

Events are the safety-car (track status 4) and VSC (6, 7) periods of the dry
races of 2023-2026 that scripts/validate_strategy.py accepts (no wet tyres,
no red flag with tyre changes), from OpenF1 race control
(``track_status_segments``) and lap start times. Drivers: classified
finishers on the lead lap when the period starts, with at least 5 laps left
after that lap and a real plan from ``actual_plans`` (Jolpica pit laps plus
OpenF1 stints). Outcome: a tyre change with its in-lap inside the driver's
neutralised window (the lap they were on when it started to the last lap
they started before it ended).

The simulator is set up for the race exactly as validate_strategy.py does
(``race_setup``: pace, compounds and pit loss from earlier races only;
untuned: wear scale 1, no stop cost) and started from each driver's real
state at that lap with the neutralisation known to last k more laps, k the
median length (leader's laps) of earlier periods of the same kind (4 laps,
the simulator's default, before any). Gain = best expected time with no stop
in those k laps minus best expected time pitting this lap.

Scoring rule (fixed in docs/plans/2026-12-22-safety-car-strategy.md before
any result): fit on 2023-2024, test on 2025-2026; methods (a) always pit,
(b) pit if no stop yet, (c) pit if set age >= k, (d) logistic on set age,
stops made, fraction of race left and SC vs VSC, (e) pit if gain > 0,
(f) logistic on gain, (g) logistic on gain plus (d)'s features. Yes/no rules
get, for log loss and Brier, the training pit rate of each of their two
answers (add-one smoothed); accuracy takes the rule's own answer, and p >= 0.5
for the logistic fits. (c)'s k minimises training log loss. 95% intervals
resample races (2000 rounds, seed 0). Writes runs/safety_car_decisions/
{rows.csv,events.csv,summary.json}.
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
from apex.ingestion import openf1
from apex.ingestion.jolpica import race_pit_stops, races
from apex.ingestion.openf1 import race_sessions, stints
from apex.ingestion.openf1_laps import track_status_segments
from apex.strategy.race_simulator import Assumptions, RaceState, candidates, evaluate
from apex.strategy.regulations import max_stint_laps
from apex.strategy.safety_car import (
    branch_rates, brier_rows, driver_windows, fit_age_threshold, fit_logistic, lap_starts, log_loss_rows,
    neutralised_periods, rule_probability, state_at, stopped_in_window,
)
from apex.strategy.validation import FUEL_KG_PER_LAP, actual_plans, match_sessions, race_setup, red_flag_race
from validate_strategy import bootstrap_interval

MIN_LAPS_LEFT = 5
BASE_PACE = 90.0       # as in validation.best_plan; times are compared within a driver
FEATURES = ["tyre_age", "stops_made", "fraction_left", "is_sc"]
METHODS = {
    "a_always_pit": "(a) always pit",
    "b_no_stop_yet": "(b) pit if no stop made yet",
    "c_set_age": "(c) pit if set age >= k",
    "d_logistic_state": "(d) logistic: set age, stops, race left, SC/VSC",
    "e_simulator_decision": "(e) simulator: pit if gain > 0",
    "f_logistic_gain": "(f) logistic on simulator gain",
    "g_logistic_gain_state": "(g) logistic on gain + (d) features",
}
BASELINES = ["a_always_pit", "b_no_stop_yet", "c_set_age", "d_logistic_state"]


def pits_of(race_id: str) -> pd.DataFrame | None:
    season, round_number = (int(part) for part in race_id.split("_"))
    try:
        return race_pit_stops(season, round_number)[1]
    except ValueError:
        return None


def decision_row(race_id, plan, window, k, total, pace, pit_loss, samples) -> tuple[dict | None, str | None]:
    """Simulator gain for one driver at the start of a period, or the reason it could not be computed."""
    lap = int(window["first_lap"])
    state_now = state_at(plan, lap)
    state = RaceState(lap, total, state_now["compound"], state_now["tyre_age"],
                      FUEL_KG_PER_LAP * (total - lap + 1), BASE_PACE,
                      compounds_used=state_now["compounds_used"], neutralised_laps=k)
    assumptions = Assumptions(pit_loss_mean=pit_loss, max_stint_laps=max_stint_laps(race_id))
    try:
        options = candidates(state, assumptions, step=2, max_stops=2)
    except ValueError:
        return None, "no legal plan under the stint limit"
    pit_now = [plan_ for plan_ in options if plan_.stops and plan_.stops[0][0] == lap]
    stay = [plan_ for plan_ in options if not any(lap <= stop < lap + k for stop, _ in plan_.stops)]
    if not pit_now or not stay:
        return None, "no legal plan pitting now or staying out"
    _, sims = evaluate(state, pace, assumptions, n=samples, seed=0, strategies=pit_now + stay)
    means = {label: float(values.mean()) for label, values in sims.items()}
    best_pit = min(pit_now, key=lambda plan_: means[plan_.label(state)])
    best_stay = min(stay, key=lambda plan_: means[plan_.label(state)])
    total_laps_left = total - lap + 1
    return {
        **state_now,
        "compounds_used": "+".join(state_now["compounds_used"]),
        # Rounded as stored in rows.csv, so --from-rows re-scores exactly the same numbers.
        "fraction_left": round(total_laps_left / total, 4),
        "gain_s": round(means[best_stay.label(state)] - means[best_pit.label(state)], 4),
        "best_pit_plan": best_pit.label(state),
        "best_stay_plan": best_stay.label(state),
    }, None


def build(args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    measured = pd.read_csv(args.race_pace)
    measured["_order"] = race_order(measured["race_id"])
    compounds = pd.read_csv(args.compound_pace)
    compounds["_order"] = race_order(compounds["race_id"])
    sessions: dict[str, int] = {}
    for season in args.seasons:
        sessions.update(match_sessions(races(f"{season}"), race_sessions(season)))

    rows, events, skipped, dropped = [], [], {}, Counter()
    lengths: dict[str, list[int]] = {"SC": [], "VSC": []}   # leader laps of earlier periods
    targets = measured[measured["season"].isin(args.seasons)].sort_values("_order")
    for _, target in targets.iterrows():
        race_id, circuit = target["race_id"], target["circuit"]
        season, round_number = (int(part) for part in race_id.split("_"))
        if bool(target["mixed_conditions"]):
            skipped[race_id] = "wet or mixed conditions"
            continue
        key = sessions.get(race_id)
        try:
            classification, pits = race_pit_stops(season, round_number)
        except ValueError:
            classification = None
        if key is None or classification is None or classification.empty:
            skipped[race_id] = "no classification or no OpenF1 session"
            continue
        stint_table = stints(key)
        if stint_table["compound"].isin(["INTERMEDIATE", "WET"]).any():
            skipped[race_id] = "wet tyres used"
            continue
        if red_flag_race(pits):
            skipped[race_id] = "red flag (tyres changed during the stoppage)"
            continue
        classified = classification.loc[classification["classified"], "driver"].tolist()
        plans = {plan.driver: plan for plan in actual_plans(stint_table, pits, classified)}
        if not plans:
            skipped[race_id] = "no usable driver plans"
            continue
        total = int(classification["laps"].max())
        pace, pit_loss, _ = race_setup(measured, compounds, target["_order"], circuit, pits_of)
        codes = {int(row["driver_number"]): row["name_acronym"]
                 for row in openf1.fetch("drivers", session_key=key) if row.get("name_acronym")}
        starts = lap_starts(openf1.fetch("laps", session_key=key), codes)
        periods = neutralised_periods(track_status_segments(openf1.fetch("race_control", session_key=key)))
        new_lengths: dict[str, list[int]] = {"SC": [], "VSC": []}
        for number, period in enumerate(periods, start=1):
            windows = driver_windows(period, starts)
            event = {"race_id": race_id, "season": season, "circuit": circuit, "event_id": f"{race_id}_{number}",
                     "kind": period.kind, "start_utc": period.start.isoformat(),
                     "ended_by": period.followed_by or "end of messages"}
            leader = windows[windows["leader"]] if not windows.empty else windows
            if leader.empty:
                events.append({**event, "excluded": "no lap timing at the start"})
                continue
            first, last = int(leader["first_lap"].iloc[0]), int(leader["last_lap"].iloc[0])
            length = last - first + 1
            earlier = lengths[period.kind]
            k = int(round(float(np.median(earlier)))) if earlier else Assumptions().sc_laps
            event.update({"leader_first_lap": first, "leader_last_lap": last, "leader_laps": length,
                          "k_laps": k, "k_from_earlier_periods": len(earlier)})
            if period.followed_by == "5":
                events.append({**event, "excluded": "ended by a red flag"})
                continue
            if first <= 1:
                events.append({**event, "excluded": "began on the opening lap"})
                continue
            if first > total:
                events.append({**event, "excluded": "after the finish"})
                continue
            new_lengths[period.kind].append(length)
            kept = 0
            for _, window in windows.iterrows():
                driver = window["driver"]
                if driver not in classified:
                    dropped["not classified"] += 1
                    continue
                if pd.isna(window["on_lead_lap"]):
                    dropped["lead lap unknown (start time missing)"] += 1
                    continue
                if not bool(window["on_lead_lap"]):
                    dropped["lapped when the period started"] += 1
                    continue
                if total - int(window["first_lap"]) < MIN_LAPS_LEFT:
                    dropped["fewer than 5 laps left"] += 1
                    continue
                if driver not in plans:
                    dropped["no matched plan (left out by actual_plans)"] += 1
                    continue
                row, reason = decision_row(race_id, plans[driver], window, k, total, pace, pit_loss, args.samples)
                if row is None:
                    dropped[reason] += 1
                    continue
                kept += 1
                rows.append({
                    "race_id": race_id, "season": season, "circuit": circuit, "event_id": event["event_id"],
                    "kind": period.kind, "is_sc": int(period.kind == "SC"), "driver": driver,
                    "first_lap": int(window["first_lap"]), "last_lap": int(window["last_lap"]),
                    "k_laps": k, "total_laps": total, "laps_left": total - int(window["first_lap"]),
                    **row,
                    "pitted": int(stopped_in_window(plans[driver], int(window["first_lap"]), int(window["last_lap"]))),
                    "pit_loss_s": pit_loss, "pace_model": pace.fit_provenance,
                })
            events.append({**event, "excluded": "" if kept else "no eligible driver", "drivers": kept})
        for kind, found in new_lengths.items():
            lengths[kind].extend(found)
        print(f"{race_id} {circuit}: {len(periods)} periods, {sum(1 for row in rows if row['race_id'] == race_id)} "
              f"driver decisions", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(events), {"skipped_races": skipped, "dropped_drivers": dict(dropped)}


def score(rows: pd.DataFrame, train_seasons: list[int]) -> tuple[dict, pd.DataFrame]:
    """Fit on the training seasons, score every method on the rest (see the module docstring)."""
    rows = rows.copy()
    train_mask = rows["season"].isin(train_seasons).to_numpy()
    train, y = rows[train_mask], rows["pitted"].to_numpy()
    y_train = y[train_mask]
    probability, decision = {}, {}
    k_age = fit_age_threshold(train["tyre_age"].to_numpy(), y_train)
    rules = {
        "a_always_pit": np.ones(len(rows), bool),
        "b_no_stop_yet": rows["stops_made"].eq(0).to_numpy(),
        "c_set_age": rows["tyre_age"].ge(k_age).to_numpy(),
        "e_simulator_decision": rows["gain_s"].gt(0).to_numpy(),
    }
    for name, answer in rules.items():
        probability[name] = rule_probability(answer, branch_rates(answer[train_mask], y_train))
        decision[name] = answer
    coefficients = {}
    for name, columns in {"d_logistic_state": FEATURES, "f_logistic_gain": ["gain_s"],
                          "g_logistic_gain_state": ["gain_s", *FEATURES]}.items():
        model = fit_logistic(train[columns].to_numpy(float), y_train)
        probability[name] = model.predict_proba(rows[columns].to_numpy(float))
        decision[name] = probability[name] >= 0.5
        coefficients[name] = {"intercept": model.intercept, **dict(zip(columns, model.coef))}
    for name in METHODS:
        rows[f"p_{name}"] = probability[name]

    test = rows[~train_mask]
    groups = test["race_id"].to_numpy()
    y_test = y[~train_mask]

    def losses(name: str) -> dict[str, np.ndarray]:
        p = probability[name][~train_mask]
        return {"log_loss": log_loss_rows(y_test, p), "brier": brier_rows(y_test, p),
                "accuracy": (decision[name][~train_mask] == y_test.astype(bool)).astype(float)}

    def interval(values: np.ndarray) -> dict:
        low, high = bootstrap_interval(values, groups)
        return {"mean": float(values.mean()), "ci95_low": low, "ci95_high": high}

    per_method = {name: losses(name) for name in METHODS}
    results = {name: {"label": METHODS[name], **{metric: interval(values) for metric, values in scores.items()}}
               for name, scores in per_method.items()}
    best = min(BASELINES, key=lambda name: results[name]["log_loss"]["mean"])

    def paired(name: str, other: str) -> dict:
        return {metric: interval(per_method[name][metric] - per_method[other][metric])
                for metric in ("log_loss", "brier", "accuracy")}

    vs_best = {name: paired(name, best) for name in METHODS if name != best}
    g_vs_d = paired("g_logistic_gain_state", "d_logistic_state")
    f_vs_best = vs_best.get("f_logistic_gain") if best != "f_logistic_gain" else None
    adds = g_vs_d["log_loss"]["ci95_high"] < 0
    better = f_vs_best is not None and f_vs_best["log_loss"]["ci95_high"] < 0

    def counts(frame: pd.DataFrame) -> dict:
        return {
            "rows": int(len(frame)), "races": int(frame["race_id"].nunique()),
            "events": int(frame["event_id"].nunique()),
            "sc_events": int(frame.loc[frame["kind"].eq("SC"), "event_id"].nunique()),
            "vsc_events": int(frame.loc[frame["kind"].eq("VSC"), "event_id"].nunique()),
            "sc_rows": int(frame["kind"].eq("SC").sum()), "vsc_rows": int(frame["kind"].eq("VSC").sum()),
            "drivers": int(frame["driver"].nunique()),
            "pit_rate": float(frame["pitted"].mean()),
            "pit_rate_sc": float(frame.loc[frame["kind"].eq("SC"), "pitted"].mean()),
            "pit_rate_vsc": float(frame.loc[frame["kind"].eq("VSC"), "pitted"].mean()),
            "simulator_says_pit_rate": float(frame["gain_s"].gt(0).mean()),
        }

    summary = {
        "train_seasons": list(train_seasons),
        "train": counts(train),
        "test": counts(test),
        "fitted": {"c_set_age_k": int(k_age), "logistic_coefficients": coefficients},
        "test_scores": results,
        "best_baseline_by_test_log_loss": best,
        "paired_minus_best_baseline": vs_best,
        "paired_g_minus_d": g_vs_d,
        "verdicts": {
            "adds_information": (
                "The simulator adds information: (g) beats (d) on test log loss with the paired 95% interval "
                "entirely below zero." if adds else
                "That the simulator adds information is not established: the paired 95% interval of (g) minus "
                "(d) test log loss is not entirely below zero."),
            "better_than_simple_rules": (
                f"The simulator is better than simple rules: (f) beats the best of (a)-(d), {METHODS[best]}, on "
                "test log loss with the paired 95% interval entirely below zero." if better else
                f"That the simulator is better than simple rules is not established: the paired 95% interval of "
                f"(f) minus the best of (a)-(d), {METHODS[best]}, test log loss is not entirely below zero."),
            "adds_information_established": bool(adds),
            "better_than_simple_rules_established": bool(better),
        },
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--train-seasons", type=int, nargs="+", default=[2023, 2024])
    parser.add_argument("--race-pace", default="runs/race_pace/races.csv")
    parser.add_argument("--compound-pace", default="runs/compound_pace/races.csv")
    parser.add_argument("--samples", type=int, default=300, help="simulator draws per decision (as validate_strategy.py)")
    parser.add_argument("--out", default="runs/safety_car_decisions")
    parser.add_argument("--from-rows", action="store_true", help="re-score the stored rows.csv without simulating")
    args = parser.parse_args()
    out = Path(args.out)
    if args.from_rows:
        rows = pd.read_csv(out / "rows.csv")
        rows = rows.drop(columns=[c for c in rows.columns if c.startswith("p_")])
        extraction = json.loads((out / "summary.json").read_text(encoding="utf-8"))["extraction"]
    else:
        rows, events, extraction_counts = build(args)
        out.mkdir(parents=True, exist_ok=True)
        events.to_csv(out / "events.csv", index=False)
        excluded = events.loc[events["excluded"].fillna("").ne(""), "excluded"].value_counts()
        extraction = {
            **extraction_counts,
            "periods": int(len(events)),
            "periods_used": int(events["excluded"].fillna("").eq("").sum()),
            "periods_excluded": {str(reason): int(count) for reason, count in excluded.items()},
            "vsc_turned_into_sc": int((events["kind"].eq("VSC") & events["ended_by"].eq("4")).sum()),
            "periods_used_with_default_k": int(
                (events["excluded"].fillna("").eq("") & events["k_from_earlier_periods"].eq(0)).sum()),
        }
    summary, scored = score(rows, args.train_seasons)
    summary = {
        "protocol": "\n\n".join(__doc__.split("Scoring rule")[0].strip().split("\n\n")[2:]),
        "scoring_rule": "Scoring rule" + __doc__.split("Scoring rule")[1].split("Writes")[0].rstrip(),
        "extraction": extraction,
        **summary,
    }
    scored.to_csv(out / "rows.csv", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("train", "test", "best_baseline_by_test_log_loss", "verdicts")},
                     indent=2))
    for name, result in summary["test_scores"].items():
        print(f"{result['label']:<52} " + "  ".join(
            f"{metric} {result[metric]['mean']:.3f} [{result[metric]['ci95_low']:.3f}, {result[metric]['ci95_high']:.3f}]"
            for metric in ("log_loss", "brier", "accuracy")))


if __name__ == "__main__":
    main()

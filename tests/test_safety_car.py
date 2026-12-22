"""Safety-car pit decisions: periods, driver windows, state and outcome matching, scoring helpers."""
import numpy as np
import pandas as pd
import pytest

from apex.ingestion.openf1_laps import track_status_segments
from apex.strategy.safety_car import (
    branch_rates, driver_windows, fit_age_threshold, lap_starts, neutralised_periods, rule_probability,
    state_at, stopped_in_window, log_loss_rows,
)
from apex.strategy.validation import ActualPlan, actual_plans

T0 = pd.Timestamp("2025-03-16T04:00:00Z")


def at(seconds: float) -> str:
    return (T0 + pd.Timedelta(seconds=seconds)).isoformat()


def message(seconds, text, flag=None, scope="Track"):
    return {"date": at(seconds), "message": text, "flag": flag, "scope": scope}


def test_periods_from_race_control_split_vsc_and_safety_car():
    segments = track_status_segments([
        message(500, "VIRTUAL SAFETY CAR DEPLOYED"),
        message(600, "VIRTUAL SAFETY CAR ENDING"),
        message(620, "GREEN LIGHT", flag="GREEN"),
        message(1000, "VIRTUAL SAFETY CAR DEPLOYED"),
        message(1050, "SAFETY CAR DEPLOYED"),
        message(1400, "TRACK CLEAR", flag="CLEAR"),
        message(2000, "SAFETY CAR DEPLOYED"),
        message(2300, "RED FLAG", flag="RED"),
    ])
    periods = neutralised_periods(segments)
    assert [(p.kind, (p.start - T0).seconds, None if p.end is None else (p.end - T0).seconds, p.followed_by)
            for p in periods] == [
        ("VSC", 500, 620, "1"), ("VSC", 1000, 1050, "4"), ("SC", 1050, 1400, "1"), ("SC", 2000, 2300, "5")]


def test_period_still_out_at_the_end_has_no_end():
    periods = neutralised_periods(track_status_segments([message(100, "SAFETY CAR DEPLOYED")]))
    assert len(periods) == 1 and periods[0].end is None and periods[0].followed_by is None


def laps_for(driver_number, lap_times, offset=0.0):
    """OpenF1 lap records with the given lap durations, starting ``offset`` seconds after T0."""
    rows, clock = [], offset
    for number, duration in enumerate(lap_times, start=1):
        rows.append({"driver_number": driver_number, "lap_number": number, "date_start": at(clock)})
        clock += duration
    return rows


def test_driver_windows_and_lead_lap():
    codes = {1: "LEA", 2: "SEC", 3: "LAP"}
    # Leader on 100 s laps; SEC 30 s behind; LAP is a lap down (110 s laps, falls a lap behind by lap 10).
    records = laps_for(1, [100] * 20) + laps_for(2, [100] * 20, offset=30) + laps_for(3, [110] * 18, offset=5)
    starts = lap_starts(records, codes)
    period = neutralised_periods(track_status_segments([
        message(1010, "SAFETY CAR DEPLOYED"), message(1350, "TRACK CLEAR", flag="CLEAR")]))[0]
    windows = driver_windows(period, starts).set_index("driver")
    # Leader started lap 11 at 1000 s; SEC is still on lap 10 (started 930 s); LAP on lap 10 (started 995 s).
    assert windows.loc["LEA", ["first_lap", "last_lap"]].tolist() == [11, 14]
    assert windows.loc["SEC", ["first_lap", "last_lap"]].tolist() == [10, 14]
    assert windows.loc["LAP", "first_lap"] == 10
    assert windows.loc["LEA", "leader"] and not windows.loc["SEC", "leader"]
    # SEC finishes lap 10 at 1030 s, before the leader finishes lap 11 (1100 s): lead lap.
    assert windows.loc["SEC", "on_lead_lap"] and windows.loc["LEA", "on_lead_lap"]
    # LAP finishes lap 10 at 1105 s, after the leader finished lap 11: lapped.
    assert not windows.loc["LAP", "on_lead_lap"]


def test_driver_who_stopped_before_the_period_has_unknown_lead_lap():
    codes = {1: "LEA", 2: "OUT"}
    records = laps_for(1, [100] * 20) + laps_for(2, [100] * 5, offset=10)
    period = neutralised_periods(track_status_segments([message(1010, "SAFETY CAR DEPLOYED")]))[0]
    windows = driver_windows(period, lap_starts(records, codes)).set_index("driver")
    assert pd.isna(windows.loc["OUT", "on_lead_lap"]) and windows.loc["LEA", "last_lap"] == 20


PLAN = ActualPlan("VER", "MEDIUM", 2, ((18, "HARD"), (40, "HARD")))


def test_state_at_a_lap():
    assert state_at(PLAN, 10) == {"compound": "MEDIUM", "tyre_age": 11, "stops_made": 0, "compounds_used": ()}
    assert state_at(PLAN, 18) == {"compound": "MEDIUM", "tyre_age": 19, "stops_made": 0, "compounds_used": ()}
    # In-lap 18: the hard set runs from lap 19, with one lap on it at the start of lap 20.
    assert state_at(PLAN, 20) == {"compound": "HARD", "tyre_age": 1, "stops_made": 1, "compounds_used": ("MEDIUM",)}
    assert state_at(PLAN, 45) == {"compound": "HARD", "tyre_age": 4, "stops_made": 2, "compounds_used": ("MEDIUM",)}


def test_outcome_matching_uses_in_laps_inside_the_window():
    assert stopped_in_window(PLAN, 16, 18) and stopped_in_window(PLAN, 40, 43)
    assert not stopped_in_window(PLAN, 19, 22) and not stopped_in_window(PLAN, 41, 45)


def test_outcome_from_stints_and_pit_laps_ignores_a_drive_through():
    stints = pd.DataFrame([
        {"driver": "VER", "stint": 1, "lap_start": 1, "lap_end": 21, "compound": "MEDIUM", "tyre_age_at_start": 0},
        {"driver": "VER", "stint": 2, "lap_start": 22, "lap_end": 57, "compound": "HARD", "tyre_age_at_start": 0},
    ])
    pits = pd.DataFrame([{"driver": "VER", "lap_no": 12, "pit_lane_s": 40.0},    # drive-through, no new tyres
                         {"driver": "VER", "lap_no": 21, "pit_lane_s": 22.0}])
    plan = actual_plans(stints, pits, ["VER"])[0]
    assert plan.stops == ((21, "HARD"),)
    assert stopped_in_window(plan, 20, 23) and not stopped_in_window(plan, 10, 13)


def test_rule_probabilities_are_smoothed_training_rates():
    rates = branch_rates(np.array([True, True, False, False, False]), np.array([1, 1, 0, 0, 1]))
    assert rates[True] == pytest.approx(3 / 4) and rates[False] == pytest.approx(2 / 5)
    assert rule_probability(np.array([True, False]), rates).tolist() == pytest.approx([0.75, 0.4])
    # No branch is certain, so the log loss stays finite.
    assert np.isfinite(log_loss_rows(np.array([0, 1]), rule_probability(np.array([True, False]), rates))).all()


def test_age_threshold_fit_separates_old_sets():
    age = np.array([2, 4, 6, 15, 18, 22, 3, 20])
    pitted = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    k = fit_age_threshold(age, pitted)
    assert 7 <= k <= 15


def test_logistic_fit_recovers_known_coefficients():
    from apex.strategy.safety_car import fit_logistic
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(10, 5, 4000), rng.integers(0, 2, 4000)])
    p = 1 / (1 + np.exp(-(-2.0 + 0.2 * x[:, 0] - 1.0 * x[:, 1])))
    model = fit_logistic(x, rng.random(4000) < p)
    assert model.intercept == pytest.approx(-2.0, abs=0.3)
    assert model.coef == pytest.approx((0.2, -1.0), abs=0.15)
    assert ((model.predict_proba(x) > 0) & (model.predict_proba(x) < 1)).all()


def _score_module():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    import sys
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("safety_car_decisions", root / "scripts" / "safety_car_decisions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(gain_signal: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1600
    rows = pd.DataFrame({
        "season": rng.choice([2023, 2024, 2025, 2026], n), "race_id": [f"r{i}" for i in rng.integers(0, 80, n)],
        "event_id": [f"e{i}" for i in rng.integers(0, 120, n)], "kind": rng.choice(["SC", "VSC"], n),
        "driver": rng.choice(list("ABCDEFGHIJ"), n), "tyre_age": rng.integers(0, 30, n),
        "stops_made": rng.integers(0, 3, n), "fraction_left": rng.random(n), "gain_s": rng.normal(0, 5, n),
    })
    rows["is_sc"] = rows["kind"].eq("SC").astype(int)
    z = gain_signal * rows["gain_s"] + 0.05 * rows["tyre_age"] - 1.0
    rows["pitted"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return rows


def test_scoring_verdicts_follow_the_pre_registered_rule():
    module = _score_module()
    informative, _ = module.score(_rows(gain_signal=1.0), [2023, 2024])
    assert informative["verdicts"]["adds_information_established"]
    assert informative["verdicts"]["better_than_simple_rules_established"]
    assert informative["test"]["rows"] + informative["train"]["rows"] == 1600
    useless, scored = module.score(_rows(gain_signal=0.0), [2023, 2024])
    assert not useless["verdicts"]["better_than_simple_rules_established"]
    assert "not established" in useless["verdicts"]["better_than_simple_rules"]
    assert {f"p_{name}" for name in module.METHODS} <= set(scored.columns)
    assert useless["best_baseline_by_test_log_loss"] in module.BASELINES

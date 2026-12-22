import pandas as pd
import pytest

from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions, Strategy
from apex.strategy.validation import actual_plans, best_plan, match_sessions, pit_loss_estimate


def _stints(rows):
    return pd.DataFrame(rows, columns=["driver", "stint", "lap_start", "lap_end", "compound", "tyre_age_at_start"])


def _pits(rows):
    return pd.DataFrame(rows, columns=["race_id", "driver", "lap_no", "stop", "pit_lane_s"])


def test_match_sessions_takes_nearest_race_within_two_days():
    schedule = [
        {"season": "2024", "round": "22", "date": "2024-11-23", "time": "06:00:00Z"},  # Las Vegas: local date, UTC time
        {"season": "2024", "round": "23", "date": "2024-12-01", "time": "16:00:00Z"},
        {"season": "2024", "round": "24", "date": "2024-12-30", "time": "13:00:00Z"},  # no session
    ]
    sessions = pd.DataFrame({
        "session_key": [9644, 9655],
        "date_start": pd.to_datetime(["2024-11-24T06:00:00Z", "2024-12-01T16:00:00Z"], utc=True),
    })
    assert match_sessions(schedule, sessions) == {"2024_22": 9644, "2024_23": 9655}


def test_actual_plans_reads_stops_and_drops_unusable_drivers():
    stints = _stints([
        ("AAA", 1, 1, 20, "MEDIUM", 0), ("AAA", 2, 21, 57, "HARD", 0),
        ("BBB", 1, 1, 15, "SOFT", 3), ("BBB", 2, 16, 35, "HARD", 0), ("BBB", 3, 36, 57, "MEDIUM", 0),
        ("CCC", 1, 1, 10, "INTERMEDIATE", 0), ("CCC", 2, 11, 57, "HARD", 0),   # wet tyre
        ("DDD", 1, 1, 30, "MEDIUM", 0), ("DDD", 2, 31, 57, "HARD", 0),          # stint without a stop
        ("EEE", 1, 1, 25, "MEDIUM", 0), ("EEE", 2, 26, 57, "HARD", 0),          # red-flag pit entry
    ])
    pits = _pits([
        ("r", "AAA", 20, 1, 22.1), ("r", "BBB", 15, 1, 22.0), ("r", "BBB", 35, 2, 23.0),
        ("r", "CCC", 10, 1, 22.0), ("r", "EEE", 25, 1, 1500.0),
    ])
    plans = {plan.driver: plan for plan in actual_plans(stints, pits, ["AAA", "BBB", "CCC", "DDD", "EEE"])}
    assert set(plans) == {"AAA", "BBB"}
    assert plans["AAA"].stops == ((20, "HARD"),) and plans["AAA"].start_compound == "MEDIUM"
    assert plans["BBB"].stops == ((15, "HARD"), (35, "MEDIUM"))
    assert plans["BBB"].start_tyre_age == 3 and plans["BBB"].first_stop == 15 and plans["BBB"].n_stops == 2


def test_pit_loss_ignores_red_flag_waits():
    pits = _pits([("r", "A", 10, 1, 21.0), ("r", "B", 11, 1, 23.0), ("r", "C", 12, 1, 900.0)])
    assert pit_loss_estimate(pits) == pytest.approx(22.0)
    assert pit_loss_estimate(pits.iloc[:0]) == pytest.approx(22.0)


def test_best_plan_scores_extra_plans_and_follows_pit_loss():
    extra = Strategy(((20, "HARD"), (30, "MEDIUM"), (40, "HARD"), (50, "SOFT")))
    cheap, means = best_plan(ParametricPace(), 57, "MEDIUM", 0, Assumptions(pit_loss_mean=5.0), n=100, extra=[extra])
    assert extra in means
    dear, _ = best_plan(ParametricPace(), 57, "MEDIUM", 0, Assumptions(pit_loss_mean=60.0), n=100)
    assert len(cheap.stops) > len(dear.stops)


def test_same_set_through_the_pit_lane_is_not_a_stop():
    # Canada 2025: finished behind the safety car through the pit lane on the same tyres.
    stints = _stints([
        ("RUS", 1, 1, 12, "MEDIUM", 3), ("RUS", 2, 13, 41, "HARD", 1), ("RUS", 3, 42, 66, "HARD", 0),
        ("RUS", 4, 67, 67, "HARD", 25), ("RUS", 5, 68, 68, "HARD", 26), ("RUS", 6, 69, 70, "HARD", 27),
    ])
    pits = _pits([("r", "RUS", lap, n, 20.0) for n, lap in enumerate([13, 42, 67, 68, 69], start=1)])
    (plan,) = actual_plans(stints, pits, ["RUS"])
    assert plan.stops == ((13, "HARD"), (42, "HARD"))


def test_drive_through_without_tyre_change_is_ignored():
    stints = _stints([("AAA", 1, 1, 25, "MEDIUM", 0), ("AAA", 2, 26, 57, "HARD", 0)])
    pits = _pits([("r", "AAA", 10, 1, 20.0), ("r", "AAA", 25, 2, 22.0)])
    (plan,) = actual_plans(stints, pits, ["AAA"])
    assert plan.stops == ((25, "HARD"),)


def test_one_long_pit_visit_is_not_a_red_flag():
    from apex.strategy.validation import red_flag_race
    repair = _pits([("r", "AAA", 30, 1, 75.0), ("r", "BBB", 20, 1, 22.0)])
    assert not red_flag_race(repair)
    stopped = _pits([("r", f"D{i}", 2, 1, 1600.0) for i in range(18)])
    assert red_flag_race(stopped)


def test_new_set_of_same_compound_after_a_stop_is_a_stop():
    # Albon, Baku 2025: one lap on mediums, pitted for new mediums, later hards.
    stints = _stints([
        ("ALB", 1, 1, 1, "MEDIUM", 0), ("ALB", 2, 2, 15, "MEDIUM", 0), ("ALB", 3, 16, 51, "HARD", 0),
    ])
    pits = _pits([("r", "ALB", 1, 1, 20.8), ("r", "ALB", 15, 2, 20.5)])
    (plan,) = actual_plans(stints, pits, ["ALB"])
    assert plan.stops == ((1, "MEDIUM"), (15, "HARD"))


def test_missing_tyre_age_and_lap_do_not_crash():
    stints = _stints([("AAA", 1, 1, 20, "MEDIUM", float("nan")), ("AAA", 2, 21, 57, "HARD", float("nan"))])
    pits = _pits([("r", "AAA", 20, 1, 22.0)])
    (plan,) = actual_plans(stints, pits, ["AAA"])
    assert plan.start_tyre_age == 0 and plan.stops == ((20, "HARD"),)
    broken = _stints([("BBB", 1, 1, 20, "MEDIUM", 0), ("BBB", 2, float("nan"), 57, "HARD", 0)])
    assert actual_plans(broken, _pits([("r", "BBB", 20, 1, 22.0)]), ["BBB"]) == []


def test_illegal_extra_plans_are_not_offered():
    soft_only = Strategy(((20, "SOFT"),))
    _, means = best_plan(ParametricPace(), 57, "SOFT", 0, Assumptions(), n=50, extra=[soft_only])
    assert soft_only not in means


def test_best_plan_respects_stint_limit():
    plan, means = best_plan(ParametricPace(), 57, "MEDIUM", 0, Assumptions(max_stint_laps=27), n=50, max_stops=2)
    assert len(plan.stops) == 2 and all(len(option.stops) == 2 for option in means)


def test_known_stint_limits():
    from apex.strategy.regulations import max_stint_laps
    assert max_stint_laps("2026_22") == 27 and max_stint_laps("2025_23") == 25 and max_stint_laps("2026_21") is None


def test_summary_reports_first_stop_error_against_last_year_paired():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_strategy import summarise

    # Three races, two drivers each. Real first stop 20; errors are |stop - 20|.
    rows = []
    for race, (tuned, untuned, last_year) in enumerate([(18, 15, 25), (21, 22, 22), (20, None, 14)]):
        for driver in ("A", "B"):
            rows.append(dict(
                race_id=f"2025_{race + 1}", driver=driver, actual_stops=1, last_year_stops=1,
                tuned_stops=1, untuned_stops=1, actual_first_stop=20, last_year_first_stop=last_year,
                tuned_first_stop=tuned, untuned_first_stop=untuned, actual_plan="L20 HARD",
                tuned_plan="L18 HARD", untuned_plan="L18 HARD", last_year_first_compound="HARD"))
    block = summarise(pd.DataFrame(rows))["first_stop_laps_closer_than_last_year"]
    # last-year error minus simulator error: positive means the simulator is closer.
    # Tuned per race: 5-2=3, 2-1=1, 6-0=6 -> mean 3.333. Untuned: 5-5=0, 2-2=0, race 3 has no untuned stop.
    assert block["simulator_tuned"]["mean"] == pytest.approx(10 / 3)
    assert block["simulator_tuned"]["drivers"] == 6 and block["simulator_tuned"]["races"] == 3
    assert block["simulator_untuned"]["mean"] == pytest.approx(0.0)
    assert block["simulator_untuned"]["drivers"] == 4 and block["simulator_untuned"]["races"] == 2
    assert block["simulator_tuned"]["ci95_low"] <= block["simulator_tuned"]["mean"] <= block["simulator_tuned"]["ci95_high"]


def test_race_setup_uses_earlier_races_only():
    from pathlib import Path
    from apex.features.form_features import race_order
    from apex.strategy.validation import race_setup

    root = Path(__file__).resolve().parents[1]
    measured = pd.read_csv(root / "runs/race_pace/races.csv")
    measured["_order"] = race_order(measured["race_id"])
    target = measured[measured["race_id"].eq("2025_1")].iloc[0]
    asked = []

    def pits_of(race_id):
        asked.append(race_id)
        return pd.DataFrame({"pit_lane_s": [30.0, 32.0, 34.0, 90.0]})

    pace, pit_loss, same = race_setup(measured, None, target["_order"], target["circuit"], pits_of)
    assert pit_loss == 32.0   # the red-flag wait is left out
    assert asked == same["race_id"].tolist() and asked and all(measured.set_index("race_id").loc[asked, "_order"] < target["_order"])
    assert (same["circuit"] == target["circuit"]).all()
    # Changing later races changes nothing.
    later = measured["_order"].ge(target["_order"])
    shifted = measured.copy()
    shifted.loc[later, "deg_s_per_lap"] += 1.0
    pace2, _, _ = race_setup(shifted, None, target["_order"], target["circuit"], pits_of)
    assert pace2.deg == pace.deg and pace2.fit_provenance == pace.fit_provenance
    # No earlier race at the circuit and no pit stops: the default pit loss.
    _, default_loss, _ = race_setup(measured, None, target["_order"], "nowhere", lambda race_id: None)
    assert default_loss == 22.0

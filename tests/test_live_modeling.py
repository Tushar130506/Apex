from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from apex.features.tyre_degradation import CompoundDegradation
from apex.ingestion.live_timing import LiveRaceState, TimingEvent
from apex.models.race_monte_carlo import monte_carlo_race_probabilities
from apex.models.safety_hazard import sample_safety_car_starts


def test_compound_degradation_is_age_sensitive():
    model = CompoundDegradation({"SOFT": (0.1, 0.01), "HARD": (0.03, 0.001)})
    assert model.loss("SOFT", 10) > model.loss("HARD", 10)


def test_monte_carlo_probabilities_sum_to_one():
    data = pd.DataFrame(
        {
            "race_id": ["r", "r", "r"],
            "degradation_s_per_lap": [0.02, 0.05, 0.08],
        }
    )
    probabilities = monte_carlo_race_probabilities(
        data, np.array([0.6, 0.3, 0.1]), simulations=300, seed=2
    )
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[0] > probabilities[2]


def test_safety_hazard_sampling_is_bounded():
    starts = sample_safety_car_starts(
        np.random.default_rng(1), 20, {1: 1.0}, 100
    )
    assert (starts == 1).all()


def test_live_timing_events_update_state():
    state = LiveRaceState("race")
    state.apply(TimingEvent(datetime.now(), "race", 5, "pit_stop", "VER", "HARD", 0))
    state.apply(TimingEvent(datetime.now(), "race", 5, "safety_car_started"))
    assert state.pit_stops == 1
    assert state.safety_car_active
    assert state.driver_compounds["VER"] == "HARD"


def test_one_race_cannot_change_how_another_is_read():
    data = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 3})
    first = monte_carlo_race_probabilities(data, np.log([0.6, 0.3, 0.1, 0.6, 0.3, 0.1]), simulations=4000, seed=1)
    second = monte_carlo_race_probabilities(data, np.log([0.6, 0.3, 0.1, 0.6, 0.4, 1e-9]), simulations=4000, seed=1)
    assert np.allclose(first[:3], second[:3])


def test_win_probabilities_come_back_as_given():
    data = pd.DataFrame({"race_id": ["r"] * 3})
    probabilities = monte_carlo_race_probabilities(
        data, np.array([0.5, 0.3, 0.2]), simulations=40000, seed=0, score_type="win_probability")
    assert probabilities == pytest.approx([0.5, 0.3, 0.2], abs=0.01)
    with pytest.raises(ValueError):
        monte_carlo_race_probabilities(data, np.array([0.5, 0.3, 0.2]), score_type="logit")


def test_compound_degradation_fit_recovers_wear_within_stints():
    rows = []
    for stint, (base, laps) in enumerate(((75.0, 12), (105.0, 30), (90.0, 25))):
        for age in range(1, laps + 1):
            rows.append({"session_id": "s", "driver": "D", "stint_id": stint, "compound": "HARD", "valid": True,
                         "is_pit_lap": False, "tyre_age": age, "fuel_kg": 0.0,
                         "lap_time_s": base + 0.02 * age + 0.001 * age**2})
    fitted = CompoundDegradation.fit(pd.DataFrame(rows))
    linear, quadratic = fitted.coefficients["HARD"]
    assert linear == pytest.approx(0.02, abs=1e-6) and quadratic == pytest.approx(0.001, abs=1e-7)
    assert fitted.loss("HARD", 30) == pytest.approx(0.02 * 30 + 0.9, abs=1e-4)


def test_hazard_estimate_shrinks_towards_the_base_rate():
    from apex.models.safety_hazard import historical_lap_hazard
    rows = [{"session_id": f"s{n}", "lap_no": lap, "track_status": "4" if (lap == 10 and n < 5) else "1"}
            for n in range(20) for lap in range(1, 58)]
    rates = historical_lap_hazard(pd.DataFrame(rows))
    assert rates[3] < 0.01 and 0.1 < rates[10] < 0.25
    none = historical_lap_hazard(pd.DataFrame([{**row, "track_status": "1"} for row in rows]))
    assert max(none.values()) == 0


def test_a_track_without_safety_cars_is_shrunk_to_the_field_rate_not_zero():
    from apex.models.safety_hazard import historical_lap_hazard
    rows = [{"session_id": f"{track}{n}", "track": track, "lap_no": lap,
             "track_status": "4" if (track == "busy" and lap == 10) else "1"}
            for track in ("busy", "calm") for n in range(10) for lap in range(1, 58)]
    calm = historical_lap_hazard(pd.DataFrame(rows), track="calm")
    assert 0 < min(calm.values()) < 0.01


def test_compound_degradation_fit_without_stint_columns_keeps_an_intercept():
    age = np.tile(np.arange(0, 31), 4).astype(float)
    laps = pd.DataFrame(dict(valid=True, is_pit_lap=False, compound="MEDIUM", tyre_age=age, fuel_kg=0.0,
                             lap_time_s=90 + 0.001 * age**2))
    fitted = CompoundDegradation.fit(laps)
    assert fitted.loss("MEDIUM", 30) == pytest.approx(0.9, abs=1e-6)

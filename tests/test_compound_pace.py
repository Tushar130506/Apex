import numpy as np
import pandas as pd
import pytest

from apex.features.compound_pace import add_compounds, compound_table, fit_compound_pace
from apex.features.race_pace import clean_race_laps
from apex.strategy.pace_model import ParametricPace


def _race(seed=0, soft=-0.4, hard=0.3, deg=None):
    """Synthetic one-stop race: SOFT or HARD first, MEDIUM second, known effects."""
    deg = deg or {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}
    offset = {"SOFT": soft, "MEDIUM": 0.0, "HARD": hard}
    rng = np.random.default_rng(seed)
    laps, stints, pits = [], [], []
    for n in range(12):
        driver = f"D{n:02d}"
        first = "SOFT" if n % 2 else "HARD"
        stop = 18 + n
        start_age = 3 if first == "SOFT" else 0
        stints += [(driver, 1, 1, stop, first, start_age), (driver, 2, stop + 1, 50, "MEDIUM", 0)]
        pits.append((driver, stop))
        for lap in range(1, 51):
            compound, age = (first, start_age + lap - 1) if lap <= stop else ("MEDIUM", lap - stop - 1)
            time = 90 + 0.1 * n - 0.06 * lap + offset[compound] + deg[compound] * age + rng.normal(0, 0.05)
            laps.append(("r", driver, lap, time))
    laps = pd.DataFrame(laps, columns=["race_id", "driver", "lap_no", "lap_time_s"])
    stints = pd.DataFrame(stints, columns=["driver", "stint", "lap_start", "lap_end", "compound", "tyre_age_at_start"])
    pits = pd.DataFrame(pits, columns=["driver", "lap_no"])
    return laps, pits, stints


def test_fit_recovers_compound_offsets_and_wear():
    laps, pits, stints = _race()
    result = fit_compound_pace(add_compounds(clean_race_laps(laps, pits), stints))
    assert result["offset_SOFT"] == pytest.approx(-0.4, abs=0.08)
    assert result["offset_HARD"] == pytest.approx(0.3, abs=0.08)
    assert result["deg_SOFT"] == pytest.approx(0.08, abs=0.01)
    assert result["deg_MEDIUM"] == pytest.approx(0.05, abs=0.01)
    assert result["deg_HARD"] == pytest.approx(0.03, abs=0.01)
    assert result["progress_s_per_lap"] == pytest.approx(-0.06, abs=0.01)


def test_used_set_age_comes_from_openf1():
    laps, pits, stints = _race()
    tagged = add_compounds(clean_race_laps(laps, pits), stints)
    row = tagged[(tagged["driver"] == "D01") & (tagged["lap_no"] == 5)].iloc[0]
    assert row["compound"] == "SOFT" and row["tyre_age"] == 7


def test_medium_is_required():
    laps, pits, stints = _race()
    stints = stints.assign(compound=stints["compound"].replace("MEDIUM", "HARD"))
    with pytest.raises(ValueError):
        fit_compound_pace(add_compounds(clean_race_laps(laps, pits), stints))


def test_compound_table_shrinks_towards_the_circuit():
    rows = pd.DataFrame({
        "circuit": ["a", "b", "b", "c"],
        "offset_SOFT": [-0.4, 0.0, 0.0, -0.4], "offset_HARD": [0.2, 0.2, 0.2, 0.2],
        "deg_SOFT": [0.06, 0.06, 0.06, 0.06], "deg_MEDIUM": [0.05] * 4, "deg_HARD": [0.04, 0.04, 0.04, np.nan],
    })
    overall = compound_table(rows)
    assert overall["offset_SOFT"] == pytest.approx(-0.2)
    at_b = compound_table(rows, "b")   # two races at b: weight 2 / (2 + 2)
    assert at_b["offset_SOFT"] == pytest.approx(0.5 * -0.2 + 0.5 * 0.0)
    assert at_b["deg_diff_HARD"] == pytest.approx(-0.01)


def test_with_compounds_replaces_offsets_and_floors_wear():
    pace = ParametricPace().with_compounds({"SOFT": -0.1, "HARD": np.nan}, {"SOFT": 0.01, "HARD": -1.0})
    assert pace.offset["SOFT"] == -0.1 and pace.offset["HARD"] == ParametricPace().offset["HARD"]
    assert pace.deg["SOFT"] == pytest.approx(ParametricPace().deg["MEDIUM"] + 0.01)
    assert pace.deg["HARD"] == 0.0
    assert "compounds" in pace.fit_provenance


def test_driver_whose_sources_disagree_on_the_stop_is_left_out():
    laps, pits, stints = _race()
    # OpenF1 says D03 changed tyres 6 laps after the timing data's pit stop.
    row = stints.index[(stints["driver"] == "D03") & (stints["stint"] == 2)][0]
    stints.loc[row, "lap_start"] += 6
    stints.loc[stints.index[(stints["driver"] == "D03") & (stints["stint"] == 1)][0], "lap_end"] += 6
    tagged = add_compounds(clean_race_laps(laps, pits), stints)
    assert not tagged.loc[tagged["driver"] == "D03", "valid"].any()
    assert tagged.loc[tagged["driver"] == "D04", "valid"].any()
    result = fit_compound_pace(tagged)
    assert result["drivers_dropped_stint_mismatch"] == 1 and result["first_stop_iqr_laps"] > 0

"""Practice long-run pace on made-up sessions with known answers."""
import numpy as np
import pandas as pd
import pytest

from apex.features.form_features import GAP_CAP_PCT
from apex.features.long_run_pace import (
    FUEL_GAIN_S_PER_LAP, MIN_OFFSET_RACES, add_long_run_pace, compound_offsets_before, long_run_pace,
)
from apex.models.plackett_luce import LinearPlackettLuce, build_layout


def _stint(driver, times, *, race="2025_5", session="Practice 2", stint=1, compound="MEDIUM", first_lap=2):
    """An out-lap followed by ``times``."""
    season, round_number = race.split("_")
    laps = [100.0, *times]
    return pd.DataFrame({
        "session_id": f"openf1_{season}_{round_number}_{session}", "season": int(season), "driver": driver,
        "lap_no": np.arange(first_lap - 1, first_lap - 1 + len(laps)), "lap_time_s": laps,
        "valid": [False] + [True] * len(times), "is_pit_lap": [True] + [False] * len(times),
        "compound": compound, "stint_id": stint,
    })


def _run(pace, laps=6):
    """Constant pace once the fuel burnt since the out-lap is put back."""
    return [pace - FUEL_GAIN_S_PER_LAP * lap for lap in range(1, laps + 1)]


def _gaps(*stints, compounds=None):
    return long_run_pace(pd.concat(stints, ignore_index=True), compounds).set_index("driver")


def test_gap_is_percentage_to_best_after_fuel_correction():
    # Same pace over different run lengths is the same gap: the fuel burn is put back.
    result = _gaps(_stint("AAA", _run(90.0, 5)), _stint("BBB", _run(90.0, 15)), _stint("CCC", _run(90.9)),
                   _stint("DDD", _run(99.0)))
    assert result.loc["AAA", "long_run_gap_pct"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc["BBB", "long_run_gap_pct"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc["CCC", "long_run_gap_pct"] == pytest.approx(1.0)
    assert result.loc["DDD", "long_run_gap_pct"] == GAP_CAP_PCT
    assert result["long_run_laps"].to_dict() == {"AAA": 5, "BBB": 15, "CCC": 6, "DDD": 6}


def test_short_stints_and_stints_split_over_sessions_are_ignored():
    result = _gaps(
        _stint("AAA", _run(90.0)),
        _stint("AAA", _run(80.0, 4), stint=2, first_lap=20),
        _stint("BBB", _run(90.0, 3)), _stint("BBB", _run(90.0, 3), session="Practice 3"),
    )
    assert list(result.index) == ["AAA"] and result.loc["AAA", "long_run_laps"] == 6


def test_wet_and_unknown_tyres_are_ignored():
    result = _gaps(_stint("AAA", _run(90.0)), _stint("BBB", _run(80.0), compound="INTERMEDIATE"),
                   _stint("CCC", _run(80.0), compound="WET"), _stint("DDD", _run(80.0), compound="UNKNOWN"))
    assert list(result.index) == ["AAA"]


def test_only_practice_laps_are_used():
    practice = [_stint("AAA", _run(90.0)), _stint("BBB", _run(90.9))]
    others = [_stint("BBB", _run(80.0), session=name) for name in ("Race", "Sprint", "Qualifying", "Sprint Qualifying")]
    pd.testing.assert_frame_equal(_gaps(*practice), _gaps(*practice, *others))
    assert long_run_pace(others[0]).empty


def test_slow_laps_are_dropped_before_counting():
    slow = _run(90.0, 7)
    slow[3] = 110.0
    push_and_cool = [90.0, 120.0, 119.0, 90.1, 121.0, 118.0, 90.2, 119.0]   # median is a cool-down lap
    result = _gaps(_stint("AAA", slow), _stint("BBB", push_and_cool))
    assert list(result.index) == ["AAA"]
    assert result.loc["AAA", "long_run_laps"] == 6


def _measured(races, soft):
    return pd.DataFrame({"race_id": races, "offset_SOFT": soft, "offset_HARD": np.nan})


def test_compound_offset_uses_enough_strictly_earlier_races():
    earlier = [f"2024_{number}" for number in range(1, MIN_OFFSET_RACES + 1)]
    measured = _measured(earlier + ["2025_5", "2025_6"], [-0.9] * MIN_OFFSET_RACES + [50.0, 50.0])
    assert compound_offsets_before("2025_5", measured) == {"SOFT": -0.9, "MEDIUM": 0.0, "HARD": 0.0}
    assert compound_offsets_before("2024_5", measured)["SOFT"] == 0.0   # four earlier races are too few
    result = _gaps(_stint("AAA", _run(90.0)), _stint("BBB", _run(89.1), compound="SOFT"), compounds=measured)
    assert result["long_run_gap_pct"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-9)


def test_later_races_do_not_change_earlier_values():
    first = [_stint("AAA", _run(90.0)), _stint("BBB", _run(90.5), compound="SOFT")]
    later = [_stint(driver, _run(70.0 + n), race="2025_10") for n, driver in enumerate(("AAA", "BBB"))]
    measured = _measured([f"2024_{n}" for n in range(1, 7)], [-0.3] * 6)
    alone = long_run_pace(pd.concat(first), measured)
    together = long_run_pace(pd.concat(later + first), pd.concat([measured, _measured(["2025_5", "2025_9"], [9.0, 9.0])]))
    assert list(together["race_id"]) == ["2025_5", "2025_5", "2025_10", "2025_10"]
    pd.testing.assert_frame_equal(alone, together.head(2))


def test_join_keeps_rows_and_leaves_missing_values():
    features = pd.DataFrame({"race_id": ["2022_1", "2025_5", "2025_5"], "driver": ["AAA", "BBB", "AAA"]}, index=[7, 3, 5])
    table = pd.DataFrame({"race_id": ["2025_5"], "driver": ["AAA"], "long_run_gap_pct": [0.4], "long_run_laps": [9]})
    joined = add_long_run_pace(features, table)
    assert list(joined.index) == [7, 3, 5] and list(joined["driver"]) == ["AAA", "BBB", "AAA"]
    assert joined["long_run_gap_pct"].isna().tolist() == [True, True, False]


def test_column_without_training_values_has_no_effect():
    """The first race with long runs is predicted by a model that has never seen one."""
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"race": np.repeat(np.arange(8), 5), "finish": np.tile(np.arange(1, 6), 8)})
    train = pd.DataFrame({"grid": rows["finish"] + rng.normal(0, 1, 40), "long_run_gap_pct": np.nan})
    model = LinearPlackettLuce().fit(train, build_layout(rows["race"], rows["finish"]))
    race = pd.DataFrame({"grid": [1.0, 2.0, 3.0], "long_run_gap_pct": [3.0, 0.0, np.nan]})
    without = model.strengths(race.assign(long_run_gap_pct=np.nan))
    assert model.strengths(race) == pytest.approx(without)

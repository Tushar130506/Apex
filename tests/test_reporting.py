"""The dashboard's season hub reads committed runs/ files without lap data."""
import json
from pathlib import Path

import pandas as pd
import pytest

from apex import reporting

ROOT = Path(__file__).resolve().parents[1]


def test_committed_results_load():
    forecasts = reporting.race_forecasts()
    assert forecasts and forecasts[0].race_id >= "2026_22"
    assert forecasts[0].table["race_probability"].is_monotonic_decreasing
    assert forecasts[0].table["race_probability"].sum() == pytest.approx(1.0, abs=1e-3)   # CSV rounds to 4 dp
    season = reporting.season_forecast()
    assert season is not None and season.season == 2026 and not season.drivers.empty
    accuracy = reporting.model_accuracy()
    table = pd.read_parquet(ROOT / "runs" / "walk_forward_championship" / "input_features.parquet")
    scored = table.loc[table["season"].ge(2021), "race_id"].nunique()   # grows with every appended round
    assert accuracy is not None and accuracy.overall["races"] == scored >= 137
    low, high = accuracy.versus_pole_interval_points
    assert low < accuracy.versus_pole_accuracy_points < high
    assert not reporting.feature_tests().empty
    circuits, teams = reporting.race_pace_tables()
    assert not circuits.empty and not teams.empty


def test_after_qualifying_forecast_comes_before_pre_weekend(tmp_path):
    for name, mode, favourite in (("forecast_2026_22", "pre-weekend", "VER"),
                                  ("forecast_2026_22_post_qualifying", "post-qualifying", "NOR"),
                                  ("forecast_2026_9", "pre-weekend", "ANT")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(
            {"race_id": name.split("_")[1] + "_" + name.split("_")[2], "track": "T", "forecast_mode": mode,
             "trained_through_race": 202621}))
        pd.DataFrame({"driver": [favourite, "X"], "race_probability": [0.6, 0.4]}).to_csv(
            folder / "race_forecast.csv", index=False)
    found = reporting.race_forecasts(tmp_path)
    assert [(item.race_id, item.mode) for item in found] == [
        ("2026_22", "after qualifying"), ("2026_22", "pre-weekend"), ("2026_9", "pre-weekend")]
    assert found[0].table["driver"].iloc[0] == "NOR" and found[0].trained_through == "2026_21"


def test_missing_files_give_empty_results(tmp_path):
    assert reporting.race_forecasts(tmp_path) == []
    assert reporting.season_forecast(tmp_path) is None and reporting.model_accuracy(tmp_path) is None
    assert reporting.feature_tests(tmp_path).empty
    assert reporting.strategy_validation(tmp_path) is None
    circuits, teams = reporting.race_pace_tables(tmp_path)
    assert circuits.empty and teams.empty


def test_dashboard_shows_the_season_hub_without_lap_data():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    if list((ROOT / "data" / "processed").glob("laps_*.parquet")):
        pytest.skip("lap data present; this test covers the no-lap mode")
    app = AppTest.from_file(str(ROOT / "streamlit_dashboard.py"), default_timeout=120).run()
    assert not app.exception, [error.value for error in app.exception]
    headers = [element.value for element in app.subheader]
    assert {"Race forecast", "Championship", "How good is the model?",
            "Does the strategy simulator match real races?"} <= set(headers)
    assert len(app.dataframe) >= 5


def test_strategy_validation_reads_the_test_seasons():
    validation = reporting.strategy_validation()
    assert validation is not None and validation.races > 0 and validation.drivers > 0
    assert list(validation.methods["method"])[0] == "Simulator (tuned on 2024)"
    assert validation.methods["stop_accuracy_pct"].dropna().between(0, 100).all()
    assert validation.methods["compound_accuracy_pct"].dropna().between(0, 100).all()
    assert {"actual_plan", "tuned_plan"} <= set(validation.examples.columns)


def test_championship_forecast_takes_the_latest_checkpoint_not_the_newest_file(tmp_path):
    # The dashboard used to take whichever driver_forecast.parquet had the newest
    # file time; on a fresh clone that is checkout order, so a stale mid-season
    # checkpoint could replace the current outlook.
    import os
    for name, summary, favourite in (("season_forecast_2026", {"season": 2026, "completed_races": 21}, "NOR"),
                                     ("championship_forecast_2026_as_of_9", {"completed_races": 9}, "RUS")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(summary))
        pd.DataFrame({"driver": [favourite]}).to_parquet(folder / "driver_forecast.parquet")
        pd.DataFrame({"team": ["T"]}).to_parquet(folder / "constructor_forecast.parquet")
    stale = tmp_path / "championship_forecast_2026_as_of_9" / "driver_forecast.parquet"
    os.utime(stale, (2_000_000_000, 2_000_000_000))   # newest file on disk
    drivers, constructors, source = reporting.championship_forecast(tmp_path)
    assert list(drivers["driver"]) == ["NOR"] and Path(source).name == "season_forecast_2026"
    assert reporting.championship_forecast(tmp_path / "missing")[2] == ""
    drivers, _, source = reporting.championship_forecast()
    assert Path(source).name == "season_forecast_2026" and not drivers.empty


def test_dashboard_strategy_caption_matches_the_stored_validation():
    # The caption spoke of the simulator's "compound lead"; the stored test
    # seasons have it behind "always hard" and "repeat last year" on compound.
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    if list((ROOT / "data" / "processed").glob("laps_*.parquet")):
        pytest.skip("lap data present; this test covers the no-lap mode")
    methods = reporting.strategy_validation().methods.set_index("method")["compound_accuracy_pct"]
    assert methods["Simulator (tuned on 2024)"] < methods["Always hard at the first stop"]
    app = AppTest.from_file(str(ROOT / "streamlit_dashboard.py"), default_timeout=120).run()
    caption = next(c.value for c in app.caption if "dry races" in c.value and "lead-lap" in c.value)
    assert "compound leads" not in caption and "no better than always hard" in caption


def test_race_forecast_carries_its_later_calibration(tmp_path):
    for name, extra in (("forecast_2026_22", {}), ("forecast_2026_23", {"later_calibration": "beta"})):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(
            {"race_id": name.removeprefix("forecast_"), "forecast_mode": "pre-weekend", **extra}))
        pd.DataFrame({"driver": ["A", "B"], "race_probability": [0.6, 0.4]}).to_csv(
            folder / "race_forecast.csv", index=False)
    found = {item.race_id: item.later_calibration for item in reporting.race_forecasts(tmp_path)}
    assert found == {"2026_23": "beta", "2026_22": ""}


BETA_NOTE = "Made before the podium calibration change (beta map)"


def test_dashboard_flags_forecasts_made_before_the_beta_map():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    if list((ROOT / "data" / "processed").glob("laps_*.parquet")):
        pytest.skip("lap data present; this test covers the no-lap mode")
    shown = reporting.race_forecasts()[0]
    app = AppTest.from_file(str(ROOT / "streamlit_dashboard.py"), default_timeout=120).run()
    notes = [c.value for c in app.caption if BETA_NOTE in c.value]
    if shown.later_calibration == "beta":
        assert not notes
    else:
        assert notes == [BETA_NOTE + "; win probabilities are unaffected, podium figures may differ by up to a few points."]

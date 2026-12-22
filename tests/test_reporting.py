"""The dashboard's season hub reads committed runs/ files without lap data."""
import json
from pathlib import Path

import pandas as pd
import pytest

from apex import reporting

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dashboard(monkeypatch):
    """Runs the dashboard on a folder of lap files; no laps are read from the working copy."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def run(folder):
        monkeypatch.setenv("APEX_PROCESSED", str(folder))
        app = AppTest.from_file(str(ROOT / "streamlit_dashboard.py"), default_timeout=120).run()
        assert not app.exception, [error.value for error in app.exception]
        return app
    return run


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


def test_dashboard_shows_the_season_hub_without_lap_data(dashboard, tmp_path):
    pytest.importorskip("streamlit")
    app = dashboard(tmp_path)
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


def test_dashboard_strategy_caption_matches_the_stored_validation(dashboard, tmp_path):
    # The caption spoke of the simulator's "compound lead"; the stored test
    # seasons have it behind "always hard" and "repeat last year" on compound.
    pytest.importorskip("streamlit")
    methods = reporting.strategy_validation().methods.set_index("method")["compound_accuracy_pct"]
    assert methods["Simulator (tuned on 2024)"] < methods["Always hard at the first stop"]
    app = dashboard(tmp_path)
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


def test_dashboard_flags_forecasts_made_before_the_beta_map(dashboard, tmp_path):
    pytest.importorskip("streamlit")
    shown = reporting.race_forecasts()[0]
    app = dashboard(tmp_path)
    notes = [c.value for c in app.caption if BETA_NOTE in c.value]
    if shown.later_calibration == "beta":
        assert not notes
    else:
        assert notes == [BETA_NOTE + "; win probabilities are unaffected, podium figures may differ by up to a few points."]


def race_laps(session_id, track, drivers, n=12):
    rows = []
    for index, driver in enumerate(drivers):
        for lap_no in range(1, n + 1):
            stint = 1 if lap_no <= 6 else 2
            out = lap_no in (6, 7)
            rows.append(dict(
                source="openf1_real", season=int(session_id.split("_")[1]), session_id=session_id, track=track,
                driver=driver, lap_no=lap_no, lap_time_s=90.0 + index / 10 + lap_no / 100, valid=not out,
                exclusion_reason="pit_lap" if out else None, compound="SOFT" if stint == 1 else "HARD",
                tyre_age=lap_no if stint == 1 else lap_no - 6, stint_id=stint, fuel_kg=100.0 - lap_no,
                fuel_provenance="estimated", track_temp=30.0, air_temp=20.0,
                track_status="4" if lap_no == 3 else "1", is_pit_lap=out))
    return pd.DataFrame(rows)


@pytest.fixture
def lap_folder(tmp_path):
    drivers = ["VER", "NOR", "ANT", "XXX"]   # XXX ran practice only and has no result
    sessions = [("openf1_2026_1_Race", "Australian Grand Prix"), ("openf1_2026_2_Sprint", "Chinese Grand Prix"),
                ("openf1_2026_2_Race", "Chinese Grand Prix"), ("openf1_2026_2_Practice 1", "Chinese Grand Prix")]
    pd.concat([race_laps(sid, track, drivers if "Practice" in sid else drivers[:3]) for sid, track in sessions],
              ignore_index=True).to_parquet(tmp_path / "laps_2026.parquet")
    (tmp_path / "laps_2099.parquet").write_bytes(b"damaged")
    return tmp_path


def test_dashboard_works_in_every_season_without_lap_data(dashboard, tmp_path):
    app = dashboard(tmp_path)
    assert {"2026", "2025", "2021"} <= {str(option) for option in app.sidebar.selectbox[0].options}
    for season in (2025, 2021):
        app.sidebar.selectbox[0].select(season).run()
        assert not app.exception and any(str(season) in header.value for header in app.header)
    info = " ".join(item.value for item in app.info)
    assert "starts in 2023" in info
    app.sidebar.selectbox[0].select(2025).run()
    assert "--source openf1" in " ".join(item.value for item in app.info)


def test_dashboard_with_laps_compares_drivers_and_survives_a_damaged_file(dashboard, lap_folder):
    app = dashboard(lap_folder)
    app.sidebar.selectbox[1].select("2026_2").run()
    app.sidebar.selectbox[2].select("NOR").run()
    assert not app.exception, [error.value for error in app.exception]
    picked = app.multiselect[0]
    assert picked.value[0] == "NOR" and len(picked.value) == 3 and "XXX" not in picked.options
    picked.set_value(["VER", "NOR"]).run()
    assert not app.exception
    assert {"Race pace, driver against driver", "Tyre stints", "NOR, session by session"} <= {
        item.value for item in app.subheader}
    app.sidebar.selectbox[2].select("XXX").run()   # in the laps, not in the results
    assert not app.exception, [error.value for error in app.exception]
    app.sidebar.selectbox[1].select("2026_23").run()   # a round without laps in the file
    assert not app.exception and any("No laps for this event" in item.value for item in app.info)


def test_prediction_tab_shows_the_published_walk_forward(dashboard, tmp_path):
    app = dashboard(tmp_path)
    stored = pd.read_parquet(ROOT / "runs" / "race_order_walk_forward" / "race_predictions.parquet")
    race = stored[stored["race_id"].eq("2026_23")]
    favourite = race.loc[race["race_probability"].idxmax(), "driver"]
    winner = race.loc[race["finish_position"].eq(1), "driver"].iloc[0]
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Favourite"] == favourite and metrics["Actual winner"] == winner


def test_finished_season_shows_final_standings_and_which_forecasts_count(dashboard, tmp_path):
    app = dashboard(tmp_path)
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Drivers' champion"] == "ANT (Mercedes)" and metrics["Constructors' champion"] == "Mercedes"
    caption = " ".join(item.value for item in app.caption)
    assert "**São Paulo Grand Prix** does not count" in caption


def test_scorecard_separates_forecasts_not_shown_to_be_pre_race():
    scores = reporting.forecast_scorecard()
    saved = scores.set_index("forecast")["saved"]
    assert saved["forecast_2026_20"] == "Not shown to be pre-race" and not scores.set_index("forecast")["pre_race"]["forecast_2026_20"]
    assert saved["forecast_2026_21"] == "Before qualifying"
    assert saved["forecast_2026_22"] == "Between qualifying and the race"


def test_season_final_and_forecast_history(tmp_path):
    final = reporting.season_final(2026)
    assert final.races == 23 and final.matches_official and final.drivers["driver"].iloc[0] == "ANT"
    assert reporting.latest_season_final().season >= 2026
    history = reporting.outlook_against_final(reporting.season_forecast(), final)
    assert len(history) == len(final.drivers) and history["forecast_error"].notna().any()
    assert reporting.season_final(1999) is None and reporting.latest_season_final(tmp_path) is None


def test_benchmark_is_read_defensively(tmp_path):
    assert reporting.model_benchmark(tmp_path) is None
    folder = tmp_path / "model_benchmark"
    folder.mkdir()
    for text in ('{"apex": {', "{}", '{"models": [{"id": "a"}], "apex": {}}'):   # half written, empty, no scores
        (folder / "summary.json").write_text(text)
        assert reporting.model_benchmark(tmp_path) is None
    report = {"metrics": {"winner_log_loss": {"label": "Log loss", "higher_is_better": False}},
              "apex": {"name": "APEX", "overall": {"races": 5, "winner_log_loss": 1.0}},
              "models": [{"id": "pole", "name": "Pole", "overall": {"winner_log_loss": 1.5},
                          "versus_apex": {"winner_log_loss": {"verdict": "APEX better"}}}, {"id": "bare"}],
              "no_established_difference_on_any_metric": ["pole"]}
    (folder / "summary.json").write_text(json.dumps(report))
    bench = reporting.model_benchmark(tmp_path)
    assert bench.races == 5 and list(bench.scores["model"]) == ["APEX", "Pole", "bare"]
    assert list(bench.verdicts["winner_log_loss"]) == ["APEX better", ""]
    assert bench.lower_is_better == ["winner_log_loss"] and bench.level_with_apex == ["Pole"]


def test_new_readers_with_nothing_stored(tmp_path):
    assert reporting.forecast_scorecard(tmp_path).empty and reporting.title_odds(2026, tmp_path).empty
    empty = reporting.race_predictions(tmp_path)
    assert empty.empty and reporting.grand_prix_points(empty, 2026)[0].empty


def test_lap_tables(lap_folder):
    laps = reporting.with_session(pd.read_parquet(lap_folder / "laps_2026.parquet"))
    assert set(laps["session"]) == {"Race", "Sprint", "Practice 1"} and set(laps["race_id"]) == {"2026_1", "2026_2"}
    race = laps[laps["session_id"].eq("openf1_2026_2_Race")]
    stints = reporting.stints(race)
    ver = stints[stints["driver"].eq("VER")]
    assert ver[["compound", "first_lap", "last_lap", "laps"]].to_numpy().tolist() == [["SOFT", 1, 6, 6], ["HARD", 7, 12, 6]]
    assert ver["median_lap_s"].iloc[0] == pytest.approx(90.03)   # lap 6, the in-lap, is not counted
    assert reporting.stints(race.assign(stint_id=0)).empty
    rounds = reporting.round_summary(laps, reporting.race_predictions())
    assert rounds["round"].tolist() == [1, 2] and rounds["stops_per_driver"].tolist() == [1, 1]
    assert rounds["neutralised_pct"].tolist() == pytest.approx([100 / 12] * 2) and rounds["winner"].notna().all()

"""Appending finished rounds to the feature table: no network, made-up races."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from apex.models.forecast import append_missing_results, append_results
from apex.weekend import extra_result_files

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = {"AAA": "Red Bull", "BBB": "Ferrari", "CCC": "RB F1 Team"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return _script("append_rounds")


def _laps(race_id, session, neutral=0, track="Test Grand Prix", drivers=DRIVERS):
    """Twelve laps per driver; the first ``neutral`` of them behind the safety car."""
    rows = []
    for place, driver in enumerate(drivers):
        for lap in range(1, 13):
            slow = lap <= neutral
            rows.append({
                "source": "openf1_real", "season": int(race_id[:4]), "session_id": f"openf1_{race_id}_{session}",
                "track": track, "driver": driver, "lap_no": lap, "lap_time_s": 90.0 + place + 0.05 * lap,
                "valid": not slow, "exclusion_reason": "neutralised" if slow else None, "compound": "WET",
                "tyre_age": lap, "stint_id": 1, "fuel_kg": 50.0, "fuel_provenance": "estimated", "track_temp": 30.0,
                "air_temp": 20.0, "track_status": "4" if slow else "1", "is_pit_lap": False, "rainfall": True,
            })
    return pd.DataFrame(rows)


def _weekend(race_id, **options):
    return pd.concat([_laps(race_id, name, **options) for name in ("Practice 1", "Qualifying")], ignore_index=True)


def _race(race_id, order=("AAA", "BBB", "CCC"), last_text="R", key="Results"):
    season, number = race_id.split("_")
    points = {0: "25", 1: "18", 2: "0"}
    return {"season": season, "round": number, key: [
        {"Driver": {"code": driver, "driverId": driver.lower()}, "Constructor": {"name": DRIVERS[driver]},
         "grid": "0" if place == 2 else str(place + 1), "position": str(place + 1),
         "positionText": last_text if place == 2 else str(place + 1), "points": points[place],
         "status": "Retired" if place == 2 else "Finished"}
        for place, driver in enumerate(order)]}


@pytest.fixture()
def table(script):
    """Three races of one circuit built the way walk_forward_winner.py does."""
    from apex.features.winner_features import attach_prior_safety_features, attach_race_results, build_pre_race_features
    from apex.features.winner_features import build_race_safety_summary

    ids = ["2090_1", "2091_1", "2092_1"]
    laps = pd.concat([_weekend(race) for race in ids], ignore_index=True)
    races = pd.concat([_laps(race, "Race", neutral=count) for race, count in zip(ids, (3, 6, 0))], ignore_index=True)
    results = pd.concat([script.classification(_race(race), "Test Grand Prix") for race in ids], ignore_index=True)
    results = results.assign(classified=True, team=script.canonical_team(results["team"]))
    features = attach_prior_safety_features(build_pre_race_features(laps), build_race_safety_summary(races))
    features["practice_wet_lap_fraction"] = 0.0
    return attach_race_results(features, results[script.HISTORY_COLUMNS])


def test_new_race_is_added_without_touching_stored_rows(script, table):
    results = script.classification(_race("2093_1", order=("BBB", "AAA", "CCC")), "Test Grand Prix")
    before = table.copy(deep=True)
    rows = script.race_rows(table, _weekend("2093_1"), results, lambda race: _laps(race, "Race", neutral=0))
    combined = script.appended(table, rows)
    pd.testing.assert_frame_equal(combined.iloc[: len(before)], before, check_exact=True)
    assert (combined.dtypes == before.dtypes).all() and list(combined) == list(before)
    new = rows.set_index("driver")
    assert new.loc["BBB", "winner"] == 1 and new["winner"].sum() == 1
    assert new.loc["AAA", "points"] == 18.0 and new.loc["AAA", "team"] == "Red Bull Racing"
    assert new.loc["CCC", "team"] == "Racing Bulls" and new.loc["CCC", "status"] == "Retired"
    assert np.isnan(new.loc["CCC", "grid_position"])            # pit-lane start
    assert new["classified"].all()                              # as in every stored row
    assert new["practice_wet_lap_fraction"].eq(0.0).all()       # although the laps are wet
    assert new.loc["AAA", "driver_recent_mean_finish"] == 1.0   # earlier races only, not today's second place
    # Rates 0.25, 0.5 and 0.0 in the three earlier races.
    assert new["prior_track_safety_car_lap_rate"].iloc[0] == pytest.approx(0.25)


def test_verification_reproduces_a_stored_race(script, table):
    stored = table[table["race_id"].eq("2092_1")]
    before = table[~table["race_id"].eq("2092_1")]
    results = script.classification(_race("2092_1"), "Test Grand Prix")
    laps_of = {"2091_1": _laps("2091_1", "Race", neutral=6)}
    found = script.compare(stored, script.race_rows(before, _weekend("2092_1"), results, laps_of.get))
    assert (found["equal"] == found["rows"]).all() and found.attrs["unmatched"] == 0
    changed = stored.assign(best_lap_time_s=stored["best_lap_time_s"] + 1.0)
    found = script.compare(changed, stored).set_index("column")
    assert found.loc["best_lap_time_s", "equal"] == 0 and found.loc["best_lap_time_s", "max_difference"] == pytest.approx(1)


def test_safety_history_without_laps_is_carried_and_a_new_circuit_has_none(script, table):
    race = pd.DataFrame({"race_id": ["2093_1"], "track": ["Test Grand Prix"]})
    carried = script.prior_safety_rates(table, race, lambda _race: None)
    assert carried["prior_track_safety_car_lap_rate"] == pytest.approx(0.375)   # the value stored for 2092
    assert np.isnan(script.prior_safety_rates(table, race.assign(track="Elsewhere"), None)["prior_track_safety_car_lap_rate"])


def test_a_race_not_after_the_table_is_refused(script, table):
    results = script.classification(_race("2091_1"), "Test Grand Prix")
    with pytest.raises(ValueError, match="later than every race"):
        script.race_rows(table, _weekend("2091_1"), results, lambda _race: None)
    with pytest.raises(ValueError, match="already in the table"):
        script.appended(table, table.head(1))


def test_only_rounds_after_the_last_race_are_added(script, capsys):
    held = pd.DataFrame({"race_id": ["2026_1", "2026_3", "2026_9"]})
    calendar = pd.DataFrame({"round": [1, 1, 2, 3, 9, 10, 11]})
    assert script.rounds_to_add(held, calendar, 2026) == [10, 11]
    assert "[2]" in capsys.readouterr().out


@pytest.fixture()
def season(script, table, tmp_path, monkeypatch):
    """Season 2093: rounds 1 and 2 have been run, round 3 is in the future."""
    start = pd.to_datetime(["2093-03-01", "2093-03-08", "2200-01-01"], utc=True)
    calendar = pd.DataFrame([
        {"round": number, "track": "Test Grand Prix", "session_name": name, "date_end": when}
        for number, when in enumerate(start, 1) for name in ("Practice 1", "Qualifying", "Race")])
    monkeypatch.setattr(script.openf1_laps, "season_sessions", lambda _year: calendar)
    monkeypatch.setattr(script.openf1_laps, "_now", lambda: pd.Timestamp("2093-04-01", tz="UTC"))
    monkeypatch.setattr(script.openf1_laps, "session_laps",
                        lambda year, number, name: _laps(f"{year}_{number}", name))

    def races(path):
        parts = path.split("/")
        if len(parts) == 1:
            return [{"round": "1"}, {"round": "2", "Sprint": {}}, {"round": "3"}]
        return [_race(f"{parts[0]}_{parts[1]}", key="SprintResults" if parts[2] == "sprint" else "Results")]

    monkeypatch.setattr(script.jolpica, "races", races)
    monkeypatch.setattr(script.jolpica, "qualifying", lambda *_: pd.DataFrame(
        {"driver": list(DRIVERS), "qualifying_best_lap_s": [88.0, 89.0, 90.0]}))
    path = tmp_path / "features.parquet"
    table.to_parquet(path, index=False)

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["append_rounds.py", "--season", "2093", "--features", str(path),
                                          "--manual", str(tmp_path / "manual"), *extra])
        script.main()
        return pd.read_parquet(path)

    return run, tmp_path


def test_command_writes_once_and_dry_run_writes_nothing(season, table):
    run, folder = season
    assert len(run("--dry-run")) == len(table) and not (folder / "manual").exists()
    first = run()
    assert set(first["race_id"]) - set(table["race_id"]) == {"2093_1", "2093_2"}
    manual = pd.read_csv(folder / "manual" / "2093_2.csv")
    stored = pd.read_csv(ROOT / "data" / "manual" / "2026_20.csv")
    assert list(manual) == list(stored) and manual["finish_position"].tolist() == [1.0, 2.0, 3.0]
    sprint = pd.read_csv(folder / "manual" / "sprint_results_2093.csv")
    assert list(sprint) == list(pd.read_csv(ROOT / "data" / "manual" / "sprint_results_2026.csv"))
    assert sprint["race_id"].unique().tolist() == ["2093_2"] and sprint["points"].tolist() == [8.0, 7.0, 0.0]
    pd.testing.assert_frame_equal(run(), first)
    assert not list(folder.rglob("*.tmp"))


def test_a_round_without_laps_stops_the_rounds_after_it(season, script, table, monkeypatch, capsys):
    run, _ = season

    def no_laps(year, number, name):
        raise ValueError(f"OpenF1 has no laps for {name}")

    monkeypatch.setattr(script.openf1_laps, "session_laps", no_laps)
    assert len(run()) == len(table)
    assert "cannot be added" in capsys.readouterr().out


def test_result_files_of_races_in_the_table_are_skipped(tmp_path, capsys):
    table = pd.read_parquet(ROOT / "runs" / "walk_forward_championship" / "input_features.parquet")
    extra = pd.read_csv(ROOT / "data" / "manual" / "2026_21.csv")
    assert extra_result_files(table, "2027_1", ROOT / "data" / "manual") == []
    with pytest.raises(ValueError, match="already in the table"):
        append_results(table, extra)
    assert append_missing_results(table, extra) is table
    assert "2026_21" in capsys.readouterr().out
    assert not table.duplicated(["race_id", "driver"]).any()


def test_stored_table_holds_the_whole_2026_season():
    table = pd.read_parquet(ROOT / "runs" / "walk_forward_championship" / "input_features.parquet")
    season = table[table["season"].eq(2026)]
    assert set(season["race_id"]) == {f"2026_{number}" for number in range(1, 24)}
    assert season.groupby("race_id")["winner"].sum().eq(1).all() and len(season) == 23 * 22


def test_final_standings_scoring_and_countback():
    final = _script("final_standings")
    rows = [("2026_1", "A", "Red Bull", 1), ("2026_1", "B", "Ferrari", 3), ("2026_1", "C", "Ferrari", 2),
            ("2026_2", "A", "Red Bull", 12), ("2026_2", "B", "Ferrari", 5), ("2026_2", "C", "Ferrari", 13)]
    table = pd.DataFrame(rows, columns=["race_id", "driver", "team", "finish_position"])
    table = table.assign(season=2026, classified=True)
    sprint = table[table["race_id"].eq("2026_2") & table["driver"].eq("C")].assign(finish_position=2)
    results = final.season_results(table, sprint, 2026)
    drivers = final.standings(results, "driver")
    # A and B both have 25, C has 18 + 7: a win beats a second place, which beats a third.
    assert drivers["points"].tolist() == [25.0, 25.0, 25.0] and drivers["driver"].tolist() == ["A", "C", "B"]
    assert final.standings(results, "team")["team"].tolist() == ["Ferrari", "Red Bull Racing"]
    official = drivers.rename(columns={name: f"official_{name}" for name in ("position", "points", "wins")})
    assert final.check(drivers, official, "driver")[1] == []
    wrong = final.check(drivers, official.assign(official_points=[26.0, 25.0, 25.0]), "driver")[1]
    assert [row["driver"] for row in wrong] == ["A"]


def test_stored_final_standings_match_the_official_ones():
    folder = ROOT / "runs" / "season_final_2026"
    for name in ("drivers", "constructors"):
        frame = pd.read_csv(folder / f"{name}.csv")
        assert frame["points"].equals(frame["official_points"]) and frame["position"].equals(frame["official_position"])

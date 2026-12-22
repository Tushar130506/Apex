"""Jolpica parsing and the weekend grid, with hand-written API payloads."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from apex.ingestion.jolpica import lap_seconds, lap_table, pit_stop_table, qualifying_table

ROOT = Path(__file__).resolve().parents[1]
RACE = {"season": "2026", "round": "22", "raceName": "Qatar Grand Prix"}


def _driver(code, driver_id):
    return {"driverId": driver_id, "code": code}


def test_lap_seconds():
    assert lap_seconds("1:33.893") == 93.893 and lap_seconds("59.1") == 59.1
    assert pd.isna(lap_seconds("")) and pd.isna(lap_seconds(None)) and pd.isna(lap_seconds("DNF"))


def test_qualifying_uses_best_session_and_canonical_teams():
    race = {**RACE, "QualifyingResults": [
        {"position": "1", "Driver": _driver("VER", "max_verstappen"), "Constructor": {"name": "Red Bull"},
         "Q1": "1:21.5", "Q2": "1:20.9", "Q3": "1:20.7"},
        {"position": "2", "Driver": _driver("LAW", "lawson"), "Constructor": {"name": "RB F1 Team"},
         "Q1": "1:21.0", "Q2": "1:20.8", "Q3": ""},
        {"position": "20", "Driver": _driver("BOT", "bottas"), "Constructor": {"name": "Cadillac F1 Team"},
         "Q1": ""},
    ]}
    table = qualifying_table(race)
    assert table["qualifying_best_lap_s"].tolist()[:2] == [80.7, 80.8] and pd.isna(table["qualifying_best_lap_s"].iloc[2])
    assert table["team"].tolist() == ["Red Bull Racing", "Racing Bulls", "Cadillac"]
    assert set(table["race_id"]) == {"2026_22"}


def test_laps_and_pit_stops_use_driver_codes():
    codes = {"max_verstappen": "VER", "norris": "NOR"}
    laps = lap_table({**RACE, "Laps": [
        {"number": "1", "Timings": [{"driverId": "max_verstappen", "position": "1", "time": "1:30.1"},
                                    {"driverId": "norris", "position": "2", "time": "1:30.6"}]},
    ]}, codes)
    assert laps["driver"].tolist() == ["VER", "NOR"] and laps["lap_time_s"].tolist() == [90.1, 90.6]
    pits = pit_stop_table({**RACE, "PitStops": [
        {"driverId": "norris", "lap": "18", "stop": "1", "duration": "22.4"}]}, codes)
    assert pits.iloc[0].to_dict() == {"race_id": "2026_22", "driver": "NOR", "lap_no": 18, "stop": 1, "pit_lane_s": 22.4}
    assert list(pit_stop_table({}, codes).columns) == ["race_id", "driver", "lap_no", "stop", "pit_lane_s"]


def _weekend():
    spec = importlib.util.spec_from_file_location("fetch_weekend", ROOT / "scripts" / "fetch_weekend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grid_penalties_move_cars_and_the_rest_close_up():
    entries = pd.DataFrame({"driver": ["ANT", "VER", "RUS", "NOR", "HAD"], "qualifying_position": [1, 2, 3, 4, 5]})
    grid = _weekend().starting_grid(entries, {"ANT": 5})
    assert dict(zip(entries["driver"], grid)) == {"ANT": 5, "VER": 1, "RUS": 2, "NOR": 3, "HAD": 4}
    assert _weekend().starting_grid(entries, {}).tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        _weekend().starting_grid(entries, {"XXX": 2})
    with pytest.raises(ValueError):
        _weekend().starting_grid(entries, {"ANT": 2, "VER": 2})


def test_pit_lane_start_gets_grid_zero_and_the_field_closes_up():
    weekend = _weekend()
    entries = pd.DataFrame({"driver": ["ANT", "VER", "RUS", "NOR", "HAD"], "qualifying_position": [1, 2, 3, 4, 5]})
    overrides = weekend.parse_grid(["ver=pit", "NOR=4"])
    assert overrides == {"VER": 0, "NOR": 4}
    grid = dict(zip(entries["driver"], weekend.starting_grid(entries, overrides)))
    assert grid == {"ANT": 1, "VER": 0, "RUS": 2, "NOR": 4, "HAD": 3}
    with pytest.raises(ValueError):
        weekend.starting_grid(entries, {"VER": 0, "NOR": 5})      # only 4 slots left on the grid
    with pytest.raises(ValueError):
        weekend.parse_grid(["ANT"])


def test_grid_override_naming_a_driver_twice_is_refused():
    # "--grid ANT=3 ANT=PIT" used to keep only the last entry without a word.
    weekend = _weekend()
    with pytest.raises(ValueError, match="ANT"):
        weekend.parse_grid(["ANT=3", "ant=PIT"])


class _Response:
    def __init__(self, total):
        self.body = ('{"MRData": {"total": "%d", "limit": "100", "RaceTable": {"Races": []}}}' % total).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *args):
        body, self.body = self.body, b""
        return body


def _offline(monkeypatch, tmp_path, replies):
    import apex.ingestion.jolpica as jolpica
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Response(reply)

    monkeypatch.setattr(jolpica.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jolpica.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(jolpica, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(jolpica, "MIN_INTERVAL_S", 0.0)
    return jolpica, calls


def test_fetch_retries_timeouts_and_dropped_connections(monkeypatch, tmp_path):
    jolpica, calls = _offline(monkeypatch, tmp_path, [TimeoutError("read timed out"), ConnectionResetError(), 3])
    assert jolpica.fetch("2026/1/results")["total"] == "3"
    assert len(calls) == 3


def test_empty_pages_are_cached_only_when_final(monkeypatch, tmp_path):
    jolpica, calls = _offline(monkeypatch, tmp_path, [0, 0, 0])
    jolpica.fetch("2026/22/results")
    jolpica.fetch("2026/22/results")                    # not published yet: asked again
    jolpica.fetch("2021/12/pitstops", cache_empty=True)
    jolpica.fetch("2021/12/pitstops", cache_empty=True)  # a race without stops: from the cache
    assert len(calls) == 3


def test_race_without_published_laps_is_a_value_error(monkeypatch):
    import apex.ingestion.jolpica as jolpica
    result = {**RACE, "Results": [{"Driver": _driver("VER", "max_verstappen"), "Constructor": {"name": "Red Bull"}}]}
    monkeypatch.setattr(jolpica, "races", lambda path, cache_empty=False: [result] if path.endswith("results") else [])
    with pytest.raises(ValueError, match="no lap times"):
        jolpica.race_laps(2026, 22)


def test_red_flag_pit_lane_waits_are_not_counted_as_stops():
    from apex.features.race_pace import count_pit_stops
    # Five cars wait in the pit lane on laps 32-33 (a stoppage); a lapped car enters again a lap later.
    stops = pd.DataFrame({
        "driver": ["A", "B", "C", "D", "E", "E", "F", "G"],
        "lap_no": [32, 32, 33, 33, 32, 33, 20, 40],
        "pit_lane_s": [1500.0, 1501.0, 1620.0, 1622.0, 1499.0, 65.0, 22.1, float("nan")],
    })
    assert count_pit_stops(stops) == (2, 6)
    assert count_pit_stops(pd.DataFrame(columns=["driver", "lap_no", "pit_lane_s"])) == (0, 0)


def test_one_long_pit_stop_is_a_repair_not_a_red_flag():
    from apex.features.race_pace import count_pit_stops
    # Bahrain 2024: Bottas lost about 50 s with a stuck wheel on lap 30 (74.8 s in the
    # pit lane). The race was never stopped, so that is a pit stop like the others.
    stops = pd.DataFrame({
        "driver": ["VER", "BOT", "BOT", "HAM"],
        "lap_no": [17, 13, 30, 15],
        "pit_lane_s": [23.6, 24.1, 74.773, 23.9],
    })
    assert count_pit_stops(stops) == (4, 0)


def test_empty_pit_stops_are_cached_only_for_a_race_of_a_few_laps(monkeypatch):
    import apex.ingestion.jolpica as jolpica
    seen = []

    def fake_races(path, cache_empty=False):
        if path.endswith("results"):
            return [{**RACE, "Results": [{"Driver": _driver("VER", "max_verstappen"), "Constructor": {"name": "Red Bull"}}]}]
        if path.endswith("laps"):
            return [{**RACE, "Laps": [{"number": str(n), "Timings": [
                {"driverId": "max_verstappen", "position": "1", "time": "1:30.0"}]} for n in range(1, laps + 1)]}]
        seen.append(cache_empty)
        return []

    monkeypatch.setattr(jolpica, "races", fake_races)
    for laps in (57, 3):
        jolpica.race_laps(2026, 22)
    assert seen == [False, True]


def test_unlisted_races_take_the_circuit_of_the_same_event_name():
    from apex.features.form_features import circuit_key
    frame = pd.DataFrame({"race_id": ["2025_1", "2026_14", "2027_1", "2027_9"],
                          "track": ["Australian Grand Prix", "Spanish Grand Prix", "Australian Grand Prix",
                                    "Spanish Grand Prix"]})
    assert circuit_key(frame).tolist() == ["albert_park", "madring", "albert_park", "madring"]


def test_weekend_adds_completed_races_after_the_feature_table_only(tmp_path):
    from apex.weekend import extra_result_files
    for name in ("2026_19", "2026_20", "2026_21", "2026_22", "2026_22_grid", "sprint_results_2026"):
        (tmp_path / f"{name}.csv").write_text("x\n")
    features = pd.DataFrame({"race_id": ["2026_18", "2026_19"]})
    found = [path.stem for path in extra_result_files(features, "2026_22", tmp_path)]
    assert found == ["2026_20", "2026_21"]
    assert extra_result_files(features, "2026_20", tmp_path) == []


def test_race_weekend_script_parses():
    import subprocess, sys
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "race_weekend.py"), "--help"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0 and "--pre-weekend" in result.stdout


def test_race_weekend_rejects_grid_with_pre_weekend():
    import subprocess, sys
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "race_weekend.py"), "--race-id", "2026_22",
                             "--pre-weekend", "--grid", "ANT=6"], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 2 and "--pre-weekend" in result.stderr


def test_classification_and_pit_stops_without_lap_pages(monkeypatch):
    import apex.ingestion.jolpica as jolpica
    result = {**RACE, "Results": [
        {"position": "1", "positionText": "1", "laps": "57", "status": "Finished",
         "Driver": _driver("VER", "max_verstappen"), "Constructor": {"name": "Red Bull"}},
        {"position": "2", "positionText": "2", "laps": "56", "status": "+1 Lap",
         "Driver": _driver("NOR", "norris"), "Constructor": {"name": "McLaren"}},
        {"position": "3", "positionText": "R", "laps": "30", "status": "Retired",
         "Driver": _driver("LEC", "leclerc"), "Constructor": {"name": "Ferrari"}},
    ]}
    pits = {**RACE, "PitStops": [{"driverId": "norris", "lap": "18", "stop": "1", "duration": "22.4"}]}
    asked = []

    def fake_races(path, cache_empty=False):
        asked.append(path)
        return [result] if path.endswith("results") else [pits]

    monkeypatch.setattr(jolpica, "races", fake_races)
    table, stops = jolpica.race_pit_stops(2026, 22)
    assert table[["driver", "laps", "classified"]].values.tolist() == [["VER", 57, True], ["NOR", 56, True], ["LEC", 30, False]]
    assert stops["driver"].tolist() == ["NOR"] and stops["lap_no"].tolist() == [18]
    assert not any(path.endswith("laps") for path in asked)
    monkeypatch.setattr(jolpica, "races", lambda path, cache_empty=False: [])
    with pytest.raises(ValueError, match="no classification"):
        jolpica.race_pit_stops(2026, 22)

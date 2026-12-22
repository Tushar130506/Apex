"""OpenF1 lap tables: joins, exclusions, round matching. No network."""
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import urllib.error

import pandas as pd
import pytest

from apex.features.winner_features import SESSION_RE, add_session_identity, build_race_safety_summary
from apex.ingestion import jolpica, openf1, openf1_laps
from apex.schemas.contracts import validate_laps

START = datetime(2024, 3, 2, 15, 0, tzinfo=timezone.utc)
LAP_S = 90.0


def at(seconds):
    return (START + timedelta(seconds=seconds)).isoformat()


def lap(number, lap_no, *, out=False, time=LAP_S, start=None, **extra):
    third = None if time is None else time / 3
    return {"driver_number": number, "lap_number": lap_no, "is_pit_out_lap": out, "lap_duration": time,
            "date_start": at((lap_no - 1) * LAP_S if start is None else start),
            "duration_sector_1": third, "duration_sector_2": third, "duration_sector_3": third, **extra}


def stint(number, stint_no, first, last, compound="MEDIUM", age=0):
    return {"driver_number": number, "stint_number": stint_no, "lap_start": first, "lap_end": last,
            "compound": compound, "tyre_age_at_start": age}


def message(seconds, text="", flag=None, scope=None, sector=None):
    return {"date": at(seconds), "message": text, "flag": flag, "scope": scope, "sector": sector}


def contract(laps, session="Race", **kwargs):
    data = {"drivers": [{"driver_number": 1, "name_acronym": "VER"}], "stints": [], "weather": [],
            "race_control": [], "pits": [], **kwargs}
    return validate_laps(openf1_laps.to_contract(2024, 1, session, "Bahrain Grand Prix", laps=laps, **data))


def test_stint_join_and_identity():
    df = contract([lap(1, n) for n in range(1, 7)],
                  stints=[stint(1, 1, 1, 3, "SOFT", 4), stint(1, 2, 4, 5, "hard")])
    assert df["compound"].tolist() == ["SOFT"] * 3 + ["HARD"] * 2 + ["UNKNOWN"]
    assert df["tyre_age"].tolist() == [5, 6, 7, 1, 2, 0]
    assert df["stint_id"].tolist() == [1, 1, 1, 2, 2, 0]
    assert df["session_id"].unique().tolist() == ["openf1_2024_1_Race"]
    assert df["source"].eq("openf1_real").all() and df["valid"].all()
    assert df["fuel_kg"].iloc[0] == 105.0 and df["fuel_kg"].is_monotonic_decreasing


def test_overlapping_and_repeated_stints_use_the_later_one():
    rows = [stint(1, 1, 1, 4, "SOFT"), stint(1, 2, 3, 5, "HARD"), stint(1, 2, 3, 5, "HARD"),
            {**stint(1, 3, 1, 1), "lap_start": None}]
    df = contract([lap(1, n) for n in range(1, 6)], stints=rows)
    assert df["compound"].tolist() == ["SOFT", "SOFT", "HARD", "HARD", "HARD"]
    assert df["tyre_age"].tolist() == [1, 2, 1, 2, 3]


def test_race_in_and_out_laps():
    laps = [lap(1, 1), lap(1, 2), lap(1, 3, out=True), lap(1, 4), lap(1, 5)]
    df = contract(laps, pits=[{"driver_number": 1, "lap_number": 2}, {"driver_number": 1, "lap_number": 5}])
    assert df["is_pit_lap"].tolist() == [False, True, True, False, True]   # lap 5: retired in the pits
    assert df["exclusion_reason"].fillna("ok").tolist() == ["ok", "pit_lap", "pit_lap", "ok", "pit_lap"]


def test_practice_in_laps_do_not_trust_pit_lap_numbers():
    laps = [lap(1, 1, out=True), lap(1, 2), lap(1, 3), lap(1, 4, out=True), lap(1, 5), lap(1, 6, time=120.0)]
    df = contract(laps, "Practice 1", pits=[{"driver_number": 1, "lap_number": 2}])
    assert df["is_pit_lap"].tolist() == [True, False, True, True, False, True]


def test_last_practice_lap_is_kept_only_when_fast():
    fast = contract([lap(1, 1, out=True), lap(1, 2), lap(1, 3, time=89.7)], "Qualifying")
    assert fast["is_pit_lap"].tolist() == [True, False, False]
    # A single slow timed lap is judged against the field.
    drivers = [{"driver_number": 1, "name_acronym": "VER"}, {"driver_number": 4, "name_acronym": "NOR"}]
    df = contract([lap(1, 1, out=True), lap(1, 2), lap(1, 3), lap(4, 1, out=True), lap(4, 2, time=110.1)],
                  "Qualifying", drivers=drivers)
    assert df[df["driver"].eq("NOR")]["is_pit_lap"].tolist() == [True, True]


def test_safety_car_window_and_following_lap():
    control = [message(100, "SAFETY CAR DEPLOYED"), message(170, "GREEN LIGHT - PIT EXIT OPEN", "GREEN", "Track"),
               message(200, "SAFETY CAR IN THIS LAP"), message(265, "TRACK CLEAR", "CLEAR", "Track")]
    df = contract([lap(1, n) for n in range(1, 7)], race_control=control)
    assert df["track_status"].tolist() == ["1", "14", "41", "1", "1", "1"]
    assert df["exclusion_reason"].fillna("ok").tolist() == ["ok", "neutralised", "neutralised", "ok", "ok", "ok"]
    summary = build_race_safety_summary(df)
    assert summary["safety_car_lap_rate"].iloc[0] == pytest.approx(2 / 6)
    # The first lap after one run wholly behind the safety car is not trusted, as in FastF1.
    control = [message(90, "SAFETY CAR DEPLOYED"), message(180, "TRACK CLEAR", "CLEAR", "Track")]
    df = contract([lap(1, n) for n in range(1, 5)], race_control=control)
    assert df["exclusion_reason"].fillna("ok").tolist() == ["ok", "neutralised", "not_accurate", "ok"]


def test_status_codes():
    control = [message(1, "YELLOW IN TRACK SECTOR 2", "YELLOW", "Sector", 2),
               message(2, "DOUBLE YELLOW IN TRACK SECTOR 3", "DOUBLE YELLOW", "Sector", 3),
               message(3, "CLEAR IN TRACK SECTOR 2", "CLEAR", "Sector", 2),
               message(4, "CLEAR IN TRACK SECTOR 3", "CLEAR", "Sector", 3),
               message(5, "VSC DEPLOYED"), message(6, "VSC ENDING"), message(7, "TRACK CLEAR", "CLEAR", "Track"),
               message(8, "RED FLAG", "RED", "Track"), message(9, "GREEN LIGHT - PIT EXIT OPEN", "GREEN", "Track"),
               message(10, "VIRTUAL SAFETY CAR DEPLOYED"), message(11, "WAVED BLUE FLAG", "BLUE", "Driver"),
               message(12, "TURN 5 INCIDENT NOTED - SAFETY CAR INFRINGEMENT")]
    codes = [code for _, code in openf1_laps.track_status_segments(control)]
    assert codes == ["2", "1", "6", "7", "1", "5", "1", "6"]


def test_red_flag_text_without_a_flag_and_starts_behind_the_safety_car():
    # 2026 races send "RED FLAG - RACE SUSPENDED" with no flag; Belgium 2025
    # started behind the safety car without a "deployed" message.
    control = [message(1, "RACE WILL START BEHIND THE SAFETY CAR"),
               message(2, "GREEN LIGHT - PIT EXIT OPEN", "GREEN", "Track"), message(3, "ROLLING START"),
               message(4, "RED FLAG - RACE SUSPENDED"), message(5, "TRACK CLEAR", "CLEAR", "Track"),
               message(6, "SAFETY CAR LIGHTS ON"), message(7, "STANDING START PROCEDURE"), message(8, "STANDING START"),
               message(9, "FORMATION LAP WILL BE STARTED BEHIND THE SAFETY CAR"), message(10, "STANDING START")]
    codes = [code for _, code in openf1_laps.track_status_segments(control)]
    assert codes == ["4", "1", "5", "1", "4", "1", "4", "1"]


def test_slow_laps_to_the_grid_after_a_red_flag_are_left_out():
    times = [90, 90, 1500, 150, 140, 90, 90, 90, 150, 90]
    starts = [sum(times[:n]) for n in range(len(times))]
    laps = [lap(1, n + 1, time=float(t), start=s) for n, (t, s) in enumerate(zip(times, starts))]
    control = [message(200, "RED FLAG - RACE SUSPENDED"), message(1600, "TRACK CLEAR", "CLEAR", "Track")]
    df = contract(laps, race_control=control)
    # Laps 4 and 5 follow the stoppage; the slow lap 9 does not and stays (a spin, a slow puncture).
    assert df["exclusion_reason"].fillna("ok").tolist() == [
        "ok", "ok", "neutralised", "not_accurate", "not_accurate", "ok", "ok", "ok", "ok", "ok"]
    # A start delayed by a red flag: the slow first laps lead to the grid. Without one they are racing laps (rain).
    laps = [lap(1, n + 1, time=float(t), start=100 + n * 150) for n, t in enumerate([150, 170, 90, 90, 90, 90, 90])]
    delayed = [message(10, "RED FLAG", "RED", "Track"), message(50, "TRACK CLEAR", "CLEAR", "Track")]
    assert contract(laps, race_control=delayed)["valid"].tolist() == [False, False] + [True] * 5
    assert contract(laps)["valid"].all()


def test_missing_driver_time_and_sectors(capsys):
    laps = [lap(1, 1), lap(1, 2, time=None), {**lap(1, 3), "duration_sector_2": None},
            {**lap(1, 4), "duration_sector_2": 31.0}, lap(99, 1), {**lap(1, 5), "date_start": None}]
    df = contract(laps, drivers=[{"driver_number": 1, "name_acronym": "VER"},
                                 {"driver_number": 99, "name_acronym": None}])
    assert df["exclusion_reason"].fillna("ok").tolist() == ["ok", "no_time", "not_accurate", "not_accurate", "ok"]
    assert "dropped 1 laps" in capsys.readouterr().out


def test_weather_is_joined_by_time():
    sample = {"air_temperature": 20.0, "humidity": 50.0, "pressure": 1010.0, "wind_speed": 1.0, "wind_direction": 90}
    weather = [{**sample, "date": at(0), "track_temperature": 30.0, "rainfall": 0},
               {**sample, "date": at(90), "track_temperature": 31.0, "rainfall": 1}]
    df = contract([lap(1, n) for n in range(1, 4)], weather=weather)
    assert df["track_temp"].tolist() == [30.0, 31.0, 31.0]
    assert df["rainfall"].tolist() == [False, True, True]
    assert {"humidity_pct", "pressure_mbar", "wind_speed_ms", "wind_direction_deg"} <= set(df.columns)


# --- season calendar -------------------------------------------------------

def session(key, meeting, name, start, **extra):
    begins = pd.Timestamp(start)
    return {"session_key": key, "meeting_key": meeting, "session_name": name, "date_start": begins.isoformat(),
            "date_end": (begins + pd.Timedelta(hours=1)).isoformat(), **extra}


@pytest.fixture
def season(monkeypatch):
    """2023-like season: testing, round 1, a cancelled round, round 2 (after midnight UTC) with a sprint."""
    tables = {
        "sessions": [
            session(1, 10, "Day 1", "2023-02-23T07:00Z"),
            session(2, 11, "Race", "2023-03-05T15:00Z"),
            session(3, 12, "Race", "2023-05-21T13:00Z", is_cancelled=True),
            session(6, 14, "Race", "2023-05-14T13:00Z"),   # cancelled, not marked as such
            session(4, 13, "Sprint Qualifying", "2023-11-18T18:00Z"),
            session(5, 13, "Race", "2023-11-19T06:00Z"),
        ],
        "meetings": [{"meeting_key": 11, "meeting_name": "Bahrain Grand Prix"},
                     {"meeting_key": 13, "meeting_name": "Las Vegas Grand Prix"}],
    }
    by_session = {
        "drivers": [{"driver_number": 1, "name_acronym": "VER"}],
        "laps": [lap(1, 1), lap(1, 2)], "stints": [stint(1, 1, 1, 2)], "weather": [], "race_control": [], "pit": [],
    }
    calls = []

    def fetch(endpoint, **params):
        calls.append((endpoint, params))
        return tables[endpoint] if endpoint in tables else by_session[endpoint]

    place = {"circuitName": "x", "Location": {"locality": "Sakhir", "country": "Bahrain"}}
    monkeypatch.setattr(openf1, "fetch", fetch)
    monkeypatch.setattr(jolpica, "races", lambda path: [
        {"round": "1", "raceName": "Bahrain Grand Prix", "date": "2023-03-05", "time": "15:00:00Z", "Circuit": place},
        {"round": "2", "raceName": "Las Vegas Grand Prix", "date": "2023-11-18"},
    ])
    return {"tables": tables, "by_session": by_session, "calls": calls}


def test_rounds_skip_testing_and_cancelled_meetings(season):
    calendar = openf1_laps.season_sessions(2023)
    assert calendar[["round", "track", "session_name", "session_key"]].values.tolist() == [
        [1, "Bahrain Grand Prix", "Race", 2],
        [2, "Las Vegas Grand Prix", "Sprint Shootout", 4],
        [2, "Las Vegas Grand Prix", "Race", 5],
    ]


def test_load_season_and_session(season):
    df = openf1_laps.load_season(2023, openf1_laps.ALL_SESSIONS)
    assert df["session_id"].unique().tolist() == [
        "openf1_2023_1_Race", "openf1_2023_2_Sprint Shootout", "openf1_2023_2_Race"]
    assert openf1_laps.load_season(2023, max_events=1)["session_id"].nunique() == 1
    assert openf1_laps.session_laps(2023, 2, "SQ")["session_id"].iloc[0] == "openf1_2023_2_Sprint Shootout"
    assert ("laps", {"session_key": 5}) in season["calls"]
    with pytest.raises(ValueError, match="no session"):
        openf1_laps.session_laps(2023, 1, "Practice 3")
    with pytest.raises(ValueError, match="before 2023"):
        openf1_laps.load_season(2022)


def test_unfinished_and_empty_sessions(season, monkeypatch, capsys):
    monkeypatch.setattr(openf1_laps, "_now", lambda: datetime(2023, 11, 19, 8, tzinfo=timezone.utc))
    assert openf1_laps.load_season(2023)["session_id"].unique().tolist() == ["openf1_2023_1_Race"]
    with pytest.raises(ValueError, match="not finished"):
        openf1_laps.session_laps(2023, 2, "Race")
    season["by_session"]["laps"] = []
    assert openf1_laps.load_season(2023).empty
    assert "no laps" in capsys.readouterr().out


def test_resolve_round(season):
    assert openf1_laps.resolve_round(2023, "2") == 2
    assert openf1_laps.resolve_round(2023, "sakhir") == 1
    with pytest.raises(ValueError, match="matches 2"):
        openf1_laps.resolve_round(2023, "Grand Prix")


def test_stale_season_list_is_refreshed_but_kept_when_offline(tmp_path):
    import os
    year = datetime.now(timezone.utc).year
    cache = tmp_path / "year.json"
    cache.write_text("old")
    os.utime(cache, (0, 0))

    def offline():
        if cache.exists():
            return [{"kept": cache.read_text()}]
        raise urllib.error.URLError("offline")

    assert openf1_laps._listing(cache, year, offline) == [{"kept": "old"}]
    assert openf1_laps._listing(cache, year, lambda: [{"new": not cache.exists()}]) == [{"new": True}]


@pytest.mark.parametrize("prefix", ["fastf1", "openf1"])
def test_session_re_accepts_both_sources(prefix):
    match = SESSION_RE.match(f"{prefix}_2026_12_Sprint Qualifying")
    assert match.groupdict() == {"season": "2026", "round": "12", "session": "Sprint Qualifying"}
    row = add_session_identity(pd.DataFrame({"session_id": [f"{prefix}_2026_12_Race"]})).iloc[0]
    assert (row["race_id"], row["session_type"]) == ("2026_12", "Race")


# --- scripts/build_dataset.py ----------------------------------------------

@pytest.fixture
def build():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auto_falls_back_to_openf1_once(season, build, monkeypatch, tmp_path, capsys):
    from apex.ingestion import fastf1_loader
    asked = []

    def refused(year, *args, **kwargs):
        asked.append(year)
        return pd.DataFrame(), [f"{year} round 1 R: 401"], True

    monkeypatch.setattr(fastf1_loader, "season_laps", refused)
    assert build.main(["--out", str(tmp_path), "season", "2023", "2023", "--sessions", "all"]) == 0
    assert asked == [2023]
    assert pd.read_parquet(tmp_path / "laps_2023.parquet")["source"].eq("openf1_real").all()
    assert capsys.readouterr().out.count("using OpenF1") == 1
    assert build.main(["--out", str(tmp_path), "season", "2022"]) == 1
    assert "OpenF1 starts in 2023" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["laps_2023.parquet"]


def test_auto_keeps_fastf1_when_it_answers(build, monkeypatch, tmp_path):
    from apex.ingestion import fastf1_loader
    laps = contract([lap(1, 1), lap(1, 2)]).assign(source="fastf1_real", session_id="fastf1_2024_1_R")
    monkeypatch.setattr(fastf1_loader, "season_laps", lambda *a, **k: (laps, [], False))
    assert build.main(["--out", str(tmp_path), "season", "2024"]) == 0
    assert pd.read_parquet(tmp_path / "laps_2024.parquet")["source"].eq("fastf1_real").all()


def test_network_failure_leaves_the_old_table(season, build, monkeypatch, tmp_path, capsys):
    table = tmp_path / "laps_2023.parquet"
    table.write_bytes(b"previous")

    def offline(endpoint, **params):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(openf1, "fetch", offline)
    assert build.main(["--out", str(tmp_path), "season", "2023", "--source", "openf1"]) == 1
    assert "run the same command again" in capsys.readouterr().err
    assert table.read_bytes() == b"previous" and len(list(tmp_path.iterdir())) == 1


def test_restart_lap_that_only_part_of_the_field_drove_slowly():
    drivers = [{"driver_number": number, "name_acronym": name} for number, name in enumerate(["VER", "NOR", "ALO"], 1)]
    red = [message(10, "RED FLAG", "RED", "Track"), message(95, "TRACK CLEAR", "CLEAR", "Track")]

    def slow(times, race_control):
        laps = [lap(number, n + 1, time=float(t), start=100 + n * 150)
                for number, second in times.items() for n, t in enumerate([second, 90, 90, 90, 90])]
        df = contract(laps, drivers=drivers, race_control=race_control)
        return df.loc[df["exclusion_reason"].eq("not_accurate"), ["driver", "lap_no"]].to_numpy().tolist()

    assert slow({1: 130, 2: 91, 3: 91}, red) == [["VER", 1]]   # the others are racing laps and stay
    assert slow({1: 130, 2: 91, 3: 91}, []) == []              # no restart: an incident, not a lap to the grid

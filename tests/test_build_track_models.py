"""scripts/build_track_models.py: 2026 circuits as website track models (no network)."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_track_models  # noqa: E402

OUTPUT = ROOT / "website" / "data" / "track_models.json"


def _lap(number, duration, pit_out=False):
    return {
        "lap_number": number, "lap_duration": duration, "is_pit_out_lap": pit_out,
        "date_start": f"2026-07-19T13:{number:02d}:00+00:00", "driver_number": 12,
        "duration_sector_1": duration * 0.3, "duration_sector_2": duration * 0.4,
        "duration_sector_3": duration * 0.3,
    }


def test_clean_lap_skips_pit_and_slow_laps():
    laps = [_lap(1, 120.0), _lap(2, 100.0), _lap(3, 100.2), _lap(4, 100.1),
            _lap(5, 118.0, pit_out=True), _lap(6, 105.0), _lap(7, 100.3)]
    assert build_track_models.clean_lap(laps)["lap_number"] == 7


def test_clean_lap_none_without_usable_laps():
    assert build_track_models.clean_lap([]) is None
    assert build_track_models.clean_lap([_lap(1, 120.0)]) is None


def _write_inputs(tmp_path):
    circuits = tmp_path / "race_circuits.csv"
    circuits.write_text("race_id,circuit\n2025_1,spa\n2026_10,spa\n", encoding="utf-8")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "season,race_id,track,driver,team,finish_position,race_probability\n"
        "2026,2026_10,Belgian Grand Prix,AAA,Alpha,2,0.40\n"
        "2026,2026_10,Belgian Grand Prix,BBB,Beta,1,0.25\n"
        "2026,2026_10,Belgian Grand Prix,CCC,Gamma,4,0.20\n"
        "2026,2026_10,Belgian Grand Prix,DDD,Delta,3,0.10\n"
        "2026,2026_10,Belgian Grand Prix,EEE,Eps,5,0.05\n",
        encoding="utf-8",
    )
    return circuits, predictions


def test_forecast_picks_and_podium(tmp_path):
    _, predictions = _write_inputs(tmp_path)
    forecast = build_track_models.forecast(build_track_models.read_predictions(predictions), "2026_10")
    assert [pick["driver"] for pick in forecast["picks"]] == ["AAA", "BBB", "CCC"]
    assert forecast["picks"][0] == {"driver": "AAA", "team": "Alpha", "win": 0.4}
    assert forecast["podium"] == ["BBB", "AAA", "DDD"]


def test_build_skips_race_without_laps(tmp_path, monkeypatch):
    circuits, predictions = _write_inputs(tmp_path)

    def fake_fetch(endpoint, **params):
        if endpoint == "sessions":
            return [{"session_key": 11334, "circuit_short_name": "Spa-Francorchamps",
                     "date_start": "2026-07-19T13:00:00+00:00", "is_cancelled": False}]
        if endpoint == "drivers":
            return [{"driver_number": 12, "name_acronym": "BBB"}]
        return []

    monkeypatch.setattr(build_track_models, "fetch", fake_fetch)
    out = tmp_path / "track_models.json"
    code = build_track_models.main(
        ["--out", str(out), "--circuits", str(circuits), "--predictions", str(predictions)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["tracks"] == []
    assert data["skipped"][0]["race_id"] == "2026_10"
    assert "no laps" in data["skipped"][0]["reason"]


def test_every_calendar_circuit_has_an_openf1_name():
    import pandas as pd
    circuits = pd.read_csv(ROOT / "runs" / "track_layout" / "race_circuits.csv")
    season = circuits[circuits["race_id"].str.startswith("2026_")]["circuit"]
    assert set(season) <= set(build_track_models.CIRCUIT_SESSIONS)


@pytest.mark.skipif(not OUTPUT.exists(), reason="track_models.json not built")
def test_output_under_size_limit():
    assert OUTPUT.stat().st_size < 1_000_000
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert len(data["tracks"]) >= 20
    for track in data["tracks"]:
        assert len(track["points"]) >= 100
        assert track["sectors"][0] == 0 < track["sectors"][1] < track["sectors"][2] < len(track["points"])


def _circle_rows(count, hole=False, stale=False):
    import numpy as np
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    rows = []
    for k, angle in enumerate(angles):
        if hole and 50 <= k < 80:
            continue
        if stale and 10 <= k < 14:
            angle = angles[10]  # the position freezes for a few samples
        rows.append({"date": f"2026-07-19T13:02:{k * 50 // count:02d}.{(k * 50 % count) * 1000 // count:03d}+00:00",
                     "x": 10000 * np.cos(angle), "y": 10000 * np.sin(angle), "z": 0, "speed": 250})
    return rows


def test_lap_with_position_hole_falls_back_to_a_sound_lap(monkeypatch):
    laps = [_lap(1, 120.0), _lap(2, 100.0), _lap(3, 100.1)]

    def fake_fetch(endpoint, **params):
        if endpoint == "drivers":
            return [{"driver_number": 12, "name_acronym": "BBB"}]
        if endpoint == "laps":
            return laps
        if endpoint == "location":
            return _circle_rows(200, hole=params["date>"].startswith("2026-07-19T13:03"))
        if endpoint == "car_data":
            return _circle_rows(200)
        return []

    monkeypatch.setattr(build_track_models, "fetch", fake_fetch)
    predictions = build_track_models.pd.DataFrame(
        [{"race_id": "2026_10", "driver": "BBB", "team": "Beta", "finish_position": 1, "race_probability": 0.3}])
    model = build_track_models.build_track("2026_10", "spa", 1, predictions)
    assert model["lap"] == {"driver": "BBB", "lap": 2}
    # Sector 2 starts 30 s into the lap; positions cover 50 s of one loop.
    assert model["sectors"][1] == pytest.approx(0.6 * 400, abs=4)
    assert model["length_m"] == pytest.approx(2 * 3.14159 * 1000, rel=0.02)


def test_stale_positions_are_dropped(monkeypatch):
    monkeypatch.setattr(build_track_models, "fetch", lambda endpoint, **params: _circle_rows(200, stale=True))
    xyz, seconds = build_track_models.lap_positions(1, 12, _lap(2, 100.0))
    assert len(xyz) == len(seconds) == 197
    assert build_track_models.position_problem(xyz) is None


def _monaco_like_fetch(calls):
    """Sessions, drivers and laps answer; positions and speeds are empty, as at Monaco."""
    laps = [_lap(1, 120.0), _lap(2, 100.0), _lap(3, 100.1), _lap(4, 100.2)]

    def fake_fetch(endpoint, **params):
        calls.append((endpoint, params))
        if endpoint == "sessions":
            return [{"session_key": 11334, "circuit_short_name": "Spa-Francorchamps",
                     "date_start": "2026-07-19T13:00:00+00:00", "is_cancelled": False}]
        if endpoint == "drivers":
            return [{"driver_number": 12, "name_acronym": "BBB"}]
        if endpoint == "laps":
            return laps
        return []
    return fake_fetch


def test_empty_position_answers_are_cached_as_final(tmp_path, monkeypatch):
    """Finished sessions do not gain data, so an empty answer must be cached:
    otherwise a rebuild asks OpenF1 again (and fails offline)."""
    calls = []
    monkeypatch.setattr(build_track_models, "fetch", _monaco_like_fetch(calls))
    circuits, predictions = _write_inputs(tmp_path)
    build_track_models.main(
        ["--out", str(tmp_path / "out.json"), "--circuits", str(circuits), "--predictions", str(predictions)])
    location = [params for endpoint, params in calls if endpoint == "location"]
    assert location and all(params.get("cache_empty") is True for params in location)


def test_offline_rebuild_succeeds_from_cache(tmp_path, monkeypatch):
    """A second build with the network down reads every answer, empty ones too, from the cache."""
    import urllib.error
    from apex.ingestion import openf1

    monkeypatch.setattr(openf1, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(openf1, "MIN_INTERVAL_S", 0.0)
    answers = _monaco_like_fetch([])

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(self.body).encode("utf-8")

    def online(request, timeout=60):
        from urllib.parse import parse_qsl, urlparse
        url = urlparse(request.full_url)
        return Response(answers(url.path.rsplit("/", 1)[1], **dict(parse_qsl(url.query))))

    def offline(request, timeout=60):
        raise urllib.error.URLError("network is down")

    monkeypatch.setattr(build_track_models, "fetch", openf1.fetch)
    circuits, predictions = _write_inputs(tmp_path)
    args = ["--circuits", str(circuits), "--predictions", str(predictions)]
    monkeypatch.setattr(openf1.urllib.request, "urlopen", online)
    assert build_track_models.main(["--out", str(tmp_path / "first.json"), *args]) == 0
    monkeypatch.setattr(openf1.urllib.request, "urlopen", offline)
    monkeypatch.setattr(openf1.time, "sleep", lambda s: None)
    assert build_track_models.main(["--out", str(tmp_path / "second.json"), *args]) == 0
    assert (tmp_path / "first.json").read_text() == (tmp_path / "second.json").read_text()


def test_race_without_forecast_is_skipped_with_a_reason(tmp_path, monkeypatch):
    """Every built track carries a race name and a forecast; a race APEX did not forecast is skipped."""
    circuits, _ = _write_inputs(tmp_path)
    predictions = tmp_path / "empty.csv"
    predictions.write_text("season,race_id,track,driver,team,finish_position,race_probability\n", encoding="utf-8")
    monkeypatch.setattr(build_track_models, "fetch", _monaco_like_fetch([]))
    out = tmp_path / "track_models.json"
    assert build_track_models.main(
        ["--out", str(out), "--circuits", str(circuits), "--predictions", str(predictions)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["tracks"] == []
    assert data["skipped"] == [{"race_id": "2026_10", "reason": "no APEX pre-race forecast"}]


@pytest.mark.skipif(not OUTPUT.exists(), reason="track_models.json not built")
def test_output_tracks_have_race_name_and_forecast():
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    for track in data["tracks"]:
        assert isinstance(track["race_name"], str) and track["race_name"]
        assert track["forecast"]["picks"] and track["forecast"]["podium"]

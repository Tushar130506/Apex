"""Measured pace behind the strategy API, its fallbacks, and the read-only endpoints."""
import json

import pandas as pd
import pytest

from apex.strategy.measured_pace import measured_circuits, measured_pace
from apex.strategy.pace_model import ParametricPace

BODY = dict(lap=20, total_laps=57, compound="MEDIUM", tyre_age=10, fuel_kg=60, base_pace=88, n_samples=200)


@pytest.fixture
def api(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api import app as module
    monkeypatch.setattr(module, "RUN_PACE", None)
    return module, TestClient(module.app, raise_server_exceptions=False)


def test_circuit_pace_uses_measured_wear_and_compounds():
    table = pd.read_csv("runs/race_pace/circuits.csv").set_index("circuit")
    pace = measured_pace("suzuka")
    assert pace.deg["MEDIUM"] == pytest.approx(ParametricPace.for_circuit("runs/race_pace/circuits.csv", "suzuka").deg["MEDIUM"])
    assert pace.fuel_s_per_kg * pace.burn_kg_per_lap == pytest.approx(-table.loc["suzuka", "progress_s_per_lap"])
    # The measured soft is a few tenths a lap faster than the medium at most, not the assumed 0.7 s.
    assert -0.5 < pace.offset["SOFT"] < 0.3 and pace.offset["SOFT"] != ParametricPace().offset["SOFT"]
    assert pace.fit_provenance.startswith("race_pace:suzuka:") and "+compounds:" in pace.fit_provenance
    with pytest.raises(KeyError):
        measured_pace("nowhere")


def test_all_track_pace_is_the_median_race():
    races = pd.read_csv("runs/race_pace/races.csv")
    dry = races[~races["mixed_conditions"].astype(bool)]
    pace = measured_pace()
    lost = pace.deg["MEDIUM"] * 20 + pace.deg_quad["MEDIUM"] * 400
    assert lost == pytest.approx(dry["deg_at_20_laps_s"].median(), abs=0.02)
    assert pace.fit_provenance.startswith(f"race_pace:all_tracks:{len(dry)}races+compounds:")


def test_missing_files_fall_back_to_defaults(tmp_path):
    assert measured_circuits(tmp_path).empty
    for circuit in (None, "suzuka"):
        assert measured_pace(circuit, tmp_path) == ParametricPace()


def test_strategy_reports_which_pace_it_used(api):
    _, client = api
    general = client.post("/strategy", json=BODY).json()
    assert general["pace_provenance"].startswith("race_pace:all_tracks:") and general["circuit"] is None
    at_circuit = client.post("/strategy", json={**BODY, "circuit": " Suzuka "}).json()
    assert at_circuit["pace_provenance"].startswith("race_pace:suzuka:") and at_circuit["circuit"] == "suzuka"
    assert at_circuit["table"] != general["table"]
    unknown = client.post("/strategy", json={**BODY, "circuit": "nowhere"})
    assert unknown.status_code == 422 and "/circuits" in unknown.json()["detail"]
    assert client.get("/health").json()["pace_provenance"] == general["pace_provenance"]


def test_api_without_any_measurement(api, monkeypatch, tmp_path):
    module, client = api
    monkeypatch.setattr(module, "RUNS", tmp_path)
    answer = client.post("/strategy", json={**BODY, "circuit": "suzuka"})
    assert answer.status_code == 200 and answer.json()["pace_provenance"] == "default_assumptions"
    assert client.get("/circuits").json() == {"circuits": []}
    assert client.get("/forecast/latest").status_code == 404


def test_training_run_overrides_and_a_broken_one_does_not_stop_the_api(api, monkeypatch, tmp_path, caplog):
    import joblib
    module, client = api
    joblib.dump({"pace": ParametricPace(fit_provenance="fit:test")}, tmp_path / "model.joblib")
    monkeypatch.setenv("APEX_RUN", str(tmp_path))
    monkeypatch.setattr(module, "RUN_PACE", module._run_pace())
    assert client.post("/strategy", json={**BODY, "circuit": "suzuka"}).json()["pace_provenance"] == "fit:test"
    assert not caplog.records
    joblib.dump({"pace": ParametricPace(deg={"SOFT": -0.07, "MEDIUM": 0.03, "HARD": 0.04})}, tmp_path / "model.joblib")
    assert module._run_pace() is not None and "SOFT gets faster with age" in caplog.text
    (tmp_path / "model.joblib").write_bytes(b"not a pickle")
    assert module._run_pace() is None
    monkeypatch.setenv("APEX_RUN", str(tmp_path / "missing"))
    assert module._run_pace() is None


def test_circuits_lists_every_id_the_strategy_call_accepts(api):
    _, client = api
    rows = client.get("/circuits").json()["circuits"]
    assert {"suzuka", "losail"} <= {row["circuit"] for row in rows}
    for row in rows:
        assert measured_pace(row["circuit"]).fit_provenance.startswith("race_pace:")


def test_latest_forecast(api, monkeypatch, tmp_path):
    module, client = api
    answer = client.get("/forecast/latest").json()
    assert answer["race_id"] >= "2026_22" and answer["drivers"][0]["race_probability"] > 0
    folder = tmp_path / "forecast_2027_1"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"race_id": "2027_1", "track": "T", "forecast_mode": "pre-weekend"}))
    pd.DataFrame({"driver": ["A", "B"], "grid_position": [None, None], "race_probability": [0.6, 0.4]}).to_csv(
        folder / "race_forecast.csv", index=False)
    monkeypatch.setattr(module, "RUNS", tmp_path)
    answer = client.get("/forecast/latest").json()
    assert answer["race_id"] == "2027_1" and answer["result"] is None and answer["drivers"][0]["grid_position"] is None

"""Stored outputs record which later-place calibration produced them."""
import importlib.util
import json
import pathlib

import pandas as pd
import pytest


def _beta_predictions() -> pd.DataFrame:
    rows = []
    for race_id, a, b in (("2026_10", 0.9, 0.8), ("2026_2", 0.95, 1.0), ("2025_24", 0.85, 0.5)):
        for driver in ("A", "B"):
            rows.append({"race_id": race_id, "driver": driver, "temperature": 1.2,
                         "later_calibration": "beta", "beta_a": a, "beta_b": b})
    return pd.DataFrame(rows)


def _temperature_predictions() -> pd.DataFrame:
    return pd.DataFrame({"race_id": ["2026_1", "2026_1"], "driver": ["A", "B"],
                         "temperature": [1.2, 1.2], "order_temperature": [1.5, 1.5]})


def test_record_names_the_method_and_the_last_races_beta_map():
    from apex.models.race_order import later_calibration_record

    # Last race by calendar order (2026_10), not by row order or string order.
    assert later_calibration_record(_beta_predictions()) == {
        "later_calibration": "beta", "beta_a": 0.9, "beta_b": 0.8, "beta_race_id": "2026_10",
    }
    assert later_calibration_record(_temperature_predictions()) == {"later_calibration": "temperature"}


def _evaluate_module():
    path = pathlib.Path(__file__).parents[1] / "scripts" / "evaluate_race_model.py"
    spec = importlib.util.spec_from_file_location("evaluate_race_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("frame, expected", [
    (_beta_predictions(), "beta"),
    (_temperature_predictions(), "temperature"),
])
def test_evaluation_protocol_records_the_calibration(tmp_path, frame, expected):
    module = _evaluate_module()
    protocol = module.build_protocol(2021, 39, 0, frame)
    assert protocol["later_calibration"] == expected
    assert protocol["first_scored_season"] == 2021 and protocol["warmup_races_for_calibration"] == 39

    # Re-score path: only the protocol block changes, from the stored predictions.
    frame.to_parquet(tmp_path / "race_predictions.parquet", index=False)
    stored = {"protocol": {"first_scored_season": 2021, "warmup_races_for_calibration": 39,
                           "refit": "before every race, on all earlier races", "seed": 0},
              "overall": {"race_log_loss": 1.1}}
    (tmp_path / "metrics.json").write_text(json.dumps(stored), encoding="utf-8")
    module.refresh_protocol(tmp_path)
    updated = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert updated["overall"] == stored["overall"]
    assert updated["protocol"]["later_calibration"] == expected
    assert {k: updated["protocol"][k] for k in stored["protocol"]} == stored["protocol"]
    if expected == "beta":
        assert updated["protocol"]["beta_a"] == 0.9 and updated["protocol"]["beta_race_id"] == "2026_10"


def test_forecast_summary_records_the_calibration_next_to_the_temperature():
    from apex.weekend import forecast_summary

    forecast = _beta_predictions()[lambda f: f["race_id"].eq("2026_10")].assign(
        forecast_mode="post-qualifying", training_races=100, training_through_race=202609,
        race_probability=[0.6, 0.4], missing_weekend_inputs="",
    )
    summary = forecast_summary(forecast, "2026_10", "Monaco", [])
    keys = list(summary)
    assert summary["later_calibration"] == "beta"
    assert summary["beta_a"] == 0.9 and summary["beta_b"] == 0.8
    assert keys.index("later_calibration") == keys.index("win_temperature") + 1
    assert summary["win_temperature"] == 1.2 and summary["predicted_winner"] == "A"

"""The site-data exporter reproduces the README figures from runs/."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

_spec = importlib.util.spec_from_file_location("export_site_data", ROOT / "scripts" / "export_site_data.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
export_site_data = _module.export_site_data


def test_headline_matches_readme(tmp_path):
    h = export_site_data(RUNS, tmp_path)["headline"]
    assert h["races"] == 137
    assert (h["first_season"], h["last_season"]) == (2021, 2026)
    assert round(h["log_loss"]["model"], 3) == 1.124
    assert round(h["log_loss"]["grid_only"], 3) == 1.484
    d = h["log_loss"]["difference"]
    assert (round(d["mean"], 3), round(d["low"], 3), round(d["high"], 3)) == (-0.360, -0.544, -0.194)
    assert d["established"] is True
    assert round(h["winner_accuracy"]["model"] * 100, 1) == 62.0
    assert round(h["winner_in_top_three"] * 100, 1) == 92.0
    assert h["championship"]["checkpoints"] == 93
    assert h["championship"]["seasons"] == [2023, 2024, 2025, 2026]


def test_pole_sitter_difference_is_model_minus_pole(tmp_path):
    d = export_site_data(RUNS, tmp_path)["headline"]["winner_accuracy"]["difference"]
    assert (round(d["mean"]*100, 1), round(d["low"]*100, 1), round(d["high"]*100, 1)) == (5.8, -2.2, 13.9)
    assert d["established"] is False


def test_strategy_matches_readme(tmp_path):
    s = export_site_data(RUNS, tmp_path)["strategy"]
    assert (s["races"], s["drivers"]) == (27, 336)
    assert round(s["stop_count"]["simulator_tuned"]["mean"] * 100, 1) == 68.8
    assert round(s["first_stop_error_laps"]["simulator_tuned"]["mean"], 1) == 6.3
    assert s["first_stop_closer_than_last_year"]["established"] is True
    assert s["stop_count_vs_one_stop"]["established"] is False


def test_calibration_drops_small_bins(tmp_path):
    c = export_site_data(RUNS, tmp_path)["calibration"]
    assert c["win"] and all(b["rows"] >= 20 for b in c["win"] + c["podium"])


def test_race_season_and_fit_shapes(tmp_path):
    payloads = export_site_data(RUNS, tmp_path)
    race = payloads["race_forecast"]
    assert (race["race_id"], race["mode"]) == ("2026_22", "post-qualifying")
    assert [d["position"] for d in race["drivers"]] == sorted(d["position"] for d in race["drivers"])
    season = payloads["season"]
    status = {d["driver"]: d["title_status"] for d in season["drivers"]}
    assert status["ANT"] == "clinched"
    assert [r["race_id"] for r in season["remaining"]] == ["2026_22", "2026_23"]
    fit = payloads["fit"]["variants"]
    published = next(v for v in fit if v["minus_published"] == {"mean": 0.0, "low": 0.0, "high": 0.0, "established": False})
    assert published["minus_published"]["established"] is False
    assert any(v["minus_published"]["established"] for v in fit)


def test_files_written_and_parse(tmp_path):
    export_site_data(RUNS, tmp_path)
    for stem in ["headline", "calibration", "race_forecast", "season", "strategy", "fit"]:
        json.loads((tmp_path / f"{stem}.json").read_text())


def test_missing_input_names_the_path(tmp_path):
    runs = tmp_path / "runs"; shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("*.parquet"))
    (runs / "strategy_validation" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="strategy_validation/summary.json"):
        export_site_data(runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _copy_runs(tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("*.parquet"))
    return runs


def test_pit_lane_grid_nan_is_null_and_na_driver_survives(tmp_path):
    runs = _copy_runs(tmp_path)
    forecast = runs / "forecast_2026_22_post_qualifying" / "race_forecast.csv"
    lines = forecast.read_text().splitlines()
    first = lines[1].split(",")  # predicted_position,driver,team,grid_position,...
    first[1], first[3] = "NA", ""
    lines[1] = ",".join(first)
    forecast.write_text("\n".join(lines) + "\n")
    season = runs / "season_forecast_2026" / "driver_forecast.csv"
    lines = season.read_text().splitlines()
    row = lines[1].split(",")
    row[0], row[-1] = "NA", "NA"
    lines[1] = ",".join(row)
    season.write_text("\n".join(lines) + "\n")

    payloads = export_site_data(runs, tmp_path / "out")
    first_driver = payloads["race_forecast"]["drivers"][0]
    assert first_driver["driver"] == "NA"
    assert first_driver["grid"] is None
    assert all(d["grid"] is not None for d in payloads["race_forecast"]["drivers"][1:])
    assert any(d["driver"] == "NA" and d["title_status"] == "NA" for d in payloads["season"]["drivers"])
    json.loads((tmp_path / "out" / "race_forecast.json").read_text())  # strict JSON: null, never NaN


def test_season_drivers_sorted_by_expected_points(tmp_path):
    drivers = export_site_data(RUNS, tmp_path)["season"]["drivers"]
    expected = [d["expected_points"] for d in drivers]
    assert expected == sorted(expected, reverse=True)


def test_tracks_have_outline_and_measured_wear(tmp_path):
    tracks = export_site_data(RUNS, tmp_path)["tracks"]
    assert list(tracks) == ["losail", "bahrain", "suzuka", "monza", "silverstone"]
    losail = tracks["losail"]
    assert losail["name"] == "Losail International Circuit"
    assert losail["gp"] == "Qatar Grand Prix"
    assert losail["races"] == 5
    assert round(losail["deg20"], 2) == 0.69
    assert losail["deg20_range"] == "-1.24 to 1.54"
    assert round(losail["deg"] * 20 + losail["quad"] * 400, 2) == 0.68
    assert len(losail["outline"]) == 240
    # metres around the centre: a 5.38 km lap is a few km across, not degrees
    xs = [p[0] for p in losail["outline"]]
    assert 500 < max(xs) - min(xs) < 4000
    length = sum(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        for a, b in zip(losail["outline"], losail["outline"][1:] + losail["outline"][:1])
    )
    assert abs(length / 1000 - losail["length_km"]) < 0.35


def test_missing_track_outline_names_the_circuit(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    geo = json.loads((ROOT / "data" / "reference" / "f1-circuits.geojson").read_text())
    geo["features"] = [f for f in geo["features"] if f["properties"]["id"] != "it-1922"]
    (reference / "f1-circuits.geojson").write_text(json.dumps(geo))
    with pytest.raises(KeyError, match="monza"):
        export_site_data(RUNS, tmp_path / "out", reference=reference)
    assert not (tmp_path / "out").exists()


def test_tracks_carry_the_field_from_the_latest_race(tmp_path):
    tracks = export_site_data(RUNS, tmp_path)["tracks"]
    field = tracks["losail"]["field"]
    assert field["race_id"] == "2026_22" and field["season"] == 2026
    teams = field["teams"]
    assert len(teams) == 11
    assert teams[0] == {"team": "Mercedes", "gap_pct": -1.8505, "deg_rel": 0.0543}
    assert [t["gap_pct"] for t in teams] == sorted(t["gap_pct"] for t in teams)
    assert tracks["bahrain"]["field"]["race_id"] == "2025_4"


def test_results_match_headline(tmp_path):
    payloads = export_site_data(RUNS, tmp_path)
    results, headline = payloads["results"], payloads["headline"]
    races = results["races"]
    assert len(races) == headline["races"] == sum(s["races"] for s in results["seasons"])
    picked = sum(s["picked"] for s in results["seasons"])
    assert picked == sum(r["correct"] for r in races)
    assert round(picked / len(races), 5) == headline["winner_accuracy"]["model"]
    assert round(sum(r["winner_rank"] <= 3 for r in races) / len(races), 5) == headline["winner_in_top_three"]
    assert round(sum(r["pole_won"] for r in races) / len(races), 5) == headline["winner_accuracy"]["pole_sitter"]
    for r in races:
        assert r["correct"] == (r["pick"] == r["winner"]) == (r["winner_rank"] == 1)
        assert r["winner_probability"] <= r["pick_probability"]
    assert [(r["season"], r["round"]) for r in races] == sorted((r["season"], r["round"]) for r in races)


def test_results_reject_a_race_without_one_winner(tmp_path):
    runs = _copy_runs(tmp_path)
    table = runs / "race_order_walk_forward" / "race_prediction_actual.csv"
    lines = table.read_text().splitlines()
    header = lines[0].split(",")
    finish = header.index("finish_position")
    rows = [line.split(",") for line in lines[1:]]
    for row in rows:
        if row[1] == "2021_1" and row[finish] == "2.00000":
            row[finish] = "1.00000"
    table.write_text("\n".join([lines[0], *(",".join(r) for r in rows)]) + "\n")
    with pytest.raises(ValueError, match="2021_1: expected exactly one winner, found 2"):
        export_site_data(runs, tmp_path / "out")

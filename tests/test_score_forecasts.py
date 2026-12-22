"""Scoring stored forecasts: no network, git only in a temporary repository."""
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("score_forecasts", ROOT / "scripts" / "score_forecasts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forecast(race_id="2026_5", mode="pre-weekend"):
    return pd.DataFrame({
        "race_id": race_id, "track": "T", "driver": ["A", "B", "C", "D"], "team": "X",
        "race_probability": [0.5, 0.3, 0.15, 0.05], "podium_probability": [0.9, 0.9, 0.7, 0.5],
        "expected_position": [1.6, 2.1, 2.8, 3.5], "forecast_mode": mode, "training_through_race": 202604,
    })


RESULTS = pd.DataFrame({"race_id": "2026_5", "driver": ["B", "A", "D", "C"], "team": "X",
                        "grid_position": [2, 1, 4, 3], "finish_position": [1, 2, 3, 4]})


def test_metrics(script):
    score = script.score_forecast(_forecast(), RESULTS)
    assert score["predicted_winner"] == "A" and score["actual_winner"] == "B" and not score["winner_correct"]
    assert score["log_loss"] == pytest.approx(-math.log(0.3))
    assert score["top3_overlap"] == 2 and score["actual_top3"] == "B A D"
    assert score["podium_brier"] == pytest.approx((0.01 + 0.01 + 0.49 + 0.25) / 4)
    assert score["finish_order_spearman"] == pytest.approx(0.6)
    assert score["pole_sitter"] == "A" and score["pole_sitter_won"] is False


def test_a_winner_missing_from_the_forecast_scores_zero_probability(script):
    results = RESULTS.assign(driver=["E", "A", "D", "C"])
    score = script.score_forecast(_forecast(), results)
    assert score["actual_winner_probability"] == 0.0 and score["log_loss"] > 20
    assert score["drivers_not_matched"] == "B E"


def _git(folder, *arguments, when="2026-05-01T10:00:00+00:00"):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *arguments],
        cwd=folder, check=True, capture_output=True, env={**os.environ, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when},
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_commit_time_is_that_of_the_scored_content(script, tmp_path, monkeypatch):
    path = tmp_path / "runs" / "forecast_2026_5" / "race_forecast.parquet"
    path.parent.mkdir(parents=True)
    (tmp_path / "manual").mkdir()
    RESULTS.to_csv(tmp_path / "manual" / "2026_5.csv", index=False)
    _git(tmp_path, "init")
    _forecast().assign(race_probability=[0.4, 0.4, 0.1, 0.1]).to_parquet(path, index=False)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "first", when="2026-05-01T10:00:00+00:00")
    _forecast().to_parquet(path, index=False)
    _git(tmp_path, "commit", "-am", "second", when="2026-05-03T10:00:00+02:00")
    monkeypatch.chdir(tmp_path)
    empty = pd.DataFrame(columns=["race_id"])

    def score(stored, race_day="2026-05-03T13:00:00+00:00"):
        times = {"race_date": race_day, "qualifying_date": "2026-05-02T13:00:00+00:00"}
        return script.scorecard(Path("runs"), Path("manual"), empty, stored, starts=lambda _race: times)

    card = score(pd.DataFrame())
    assert card["committed_at"].iloc[0] == "2026-05-03T08:00:00+00:00"   # the second commit, in UTC
    assert card["pre_race"].iloc[0] and not card["pre_qualifying"].iloc[0]
    assert not score(pd.DataFrame(), "2026-05-03T07:00:00+00:00")["pre_race"].iloc[0]

    # Without git, the stored commit time is kept for an unchanged file and dropped for a changed one.
    monkeypatch.setattr(script, "_git", lambda *_: None)
    monkeypatch.setattr(script, "session_starts", lambda _race: {})
    assert score(card)["committed_at"].iloc[0] == "2026-05-03T08:00:00+00:00"
    _forecast().assign(race_probability=[0.0, 1.0, 0.0, 0.0]).to_parquet(path, index=False)
    changed = score(card)
    assert pd.isna(changed["committed_at"].iloc[0]) and not changed["pre_race"].iloc[0]


def test_a_shallow_upper_bound_does_not_replace_a_known_time(script, tmp_path, monkeypatch):
    path = tmp_path / "race_forecast.parquet"
    _forecast().to_parquet(path, index=False)
    bound = {"committed_at": "2026-06-01T00:00:00+00:00", "committed_at_source": "git, at latest (shallow clone)",
             "commit": "b"}
    monkeypatch.setattr(script, "first_commit", lambda *_: bound)
    first = script.provenance(path, {})
    assert first["committed_at"] == bound["committed_at"]
    known = {**first, "committed_at": "2026-05-01T00:00:00+00:00", "committed_at_source": "git", "commit": "a"}
    assert script.provenance(path, known, "elsewhere/.git")["commit"] == "a"


def test_races_without_a_result_are_left_out_and_the_table_is_a_fallback(script, tmp_path):
    for race in ("2026_5", "2026_6"):
        folder = tmp_path / f"forecast_{race}"
        folder.mkdir()
        _forecast(race).to_parquet(folder / "race_forecast.parquet", index=False)
    card = script.scorecard(tmp_path, tmp_path, RESULTS, pd.DataFrame(), starts=lambda _race: {})
    assert card["race_id"].tolist() == ["2026_5"] and not card["pre_race"].iloc[0]


def test_summary_averages_pre_race_forecasts_only():
    folder = ROOT / "runs" / "forecast_scorecard"
    card = pd.read_csv(folder / "scorecard.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    before = pd.to_datetime(card["committed_at"], utc=True) < pd.to_datetime(card["race_date"], utc=True)
    assert (before == card["pre_race"]).all()
    assert summary["not_shown_to_be_pre_race"] == card.loc[~card["pre_race"], "forecast"].tolist()
    for mode, group in card[card["pre_race"]].groupby("mode"):
        assert summary["pre_race"][mode]["forecasts"] == len(group)
        assert summary["pre_race"][mode]["mean_log_loss"] == pytest.approx(group["log_loss"].mean(), abs=1e-5)
    # Round 20 was committed eight days after the race.
    assert not card.set_index("forecast").loc["forecast_2026_20", "pre_race"]

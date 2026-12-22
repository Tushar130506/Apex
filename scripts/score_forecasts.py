#!/usr/bin/env python
"""Score the stored race forecasts against the results.

  python scripts/score_forecasts.py
  python scripts/score_forecasts.py --git-dir /path/to/full/clone/.git

Every ``runs/forecast_*`` folder whose race has a result, in
``data/manual/<race_id>.csv`` or in the feature table, becomes one row of
``runs/forecast_scorecard/scorecard.csv``. Forecasts are read as stored,
never recomputed.

A forecast counts as pre-race only if git shows that this very file was
committed before the race started. The commit time is looked up once and kept
in the scorecard, so the dashboard and later runs need neither git nor the
network. A shallow clone (``git clone --depth``) does not have old commits;
their time is then only an upper bound, marked ``at latest`` in
``committed_at_source``. Point ``--git-dir`` at a full clone in that case.

With ``runs/season_final_<season>`` (``scripts/final_standings.py``) the stored
season forecast is scored too, in ``summary.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import race_order
from apex.models.race_order import evaluate_predictions

FORECAST = "race_forecast.parquet"
SEASON_FORECAST = "driver_forecast.parquet"
KEPT = ["sha256", "committed_at", "committed_at_source", "commit", "race_date", "qualifying_date"]


# --- when was it committed ----------------------------------------------------

def _git(git_dir: str | None, *arguments: str) -> bytes | None:
    command = ["git", *([f"--git-dir={git_dir}"] if git_dir else []), *arguments]
    try:
        done = subprocess.run(command, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def first_commit(path: Path, sha256: str, git_dir: str | None = None) -> dict:
    """The earliest commit in which ``path`` had exactly this content, or an empty dict."""
    name = path.as_posix()
    log = _git(git_dir, "log", "--reverse", "--format=%H %cI", "--", name)
    if not log:
        return {}
    folder = _git(git_dir, "rev-parse", "--git-dir")
    shallow = Path(folder.decode().strip()) / "shallow" if folder else None
    boundary = set(shallow.read_text().split()) if shallow is not None and shallow.exists() else set()
    for line in log.decode().splitlines():
        commit, when = line.split()
        # "./" would not be understood with --git-dir, so the path is given from the repository root.
        content = _git(git_dir, "show", f"{commit}:{name}")
        if content is not None and hashlib.sha256(content).hexdigest() == sha256:
            return {
                "commit": commit,
                "committed_at": pd.Timestamp(when).tz_convert("UTC").isoformat(),
                "committed_at_source": "git, at latest (shallow clone)" if commit in boundary else "git",
            }
    return {}


def provenance(path: Path, stored: dict, git_dir: str | None = None) -> dict:
    """Commit facts of a file: from the scorecard if the file is unchanged, otherwise from git."""
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    kept = stored if stored.get("sha256") == sha256 and stored.get("committed_at") else {}
    if kept.get("committed_at_source") == "git" and git_dir is None:
        found = kept
    else:
        found = first_commit(path, sha256, git_dir)
        # A shallow clone must not replace a real commit time by an upper bound.
        if kept and (not found or found["committed_at"] >= kept["committed_at"]):
            found = kept
    return {
        "sha256": sha256,
        **{key: found.get(key) or None for key in ("committed_at", "committed_at_source", "commit")},
    }


def session_starts(race_id: str) -> dict:
    """Race and qualifying start (UTC) from the Jolpica calendar; empty without network and cache."""
    from apex.ingestion import jolpica

    season, round_number = (int(part) for part in race_id.split("_"))
    try:
        calendar = jolpica.races(str(season))
    except OSError:
        return {}
    for race in calendar:
        if int(race["round"]) != round_number:
            continue
        starts = {"race_date": race, "qualifying_date": race.get("Qualifying") or {}}
        return {key: pd.Timestamp(f"{row['date']}T{row['time']}").isoformat()
                for key, row in starts.items() if row.get("date") and row.get("time")}
    return {}


def is_before(when: str | None, start: str | None) -> bool:
    """False too when either is unknown: a forecast is pre-race only if that can be shown."""
    return bool(when and start and pd.Timestamp(when) < pd.Timestamp(start))


# --- scores -------------------------------------------------------------------

def find_results(race_id: str, manual: Path, table: pd.DataFrame) -> pd.DataFrame | None:
    """driver, grid_position, finish_position and team of a finished race, or None."""
    path = manual / f"{race_id}.csv"
    rows = pd.read_csv(path) if path.exists() else table[table["race_id"].eq(race_id)]
    finish = pd.to_numeric(rows["finish_position"], errors="coerce")
    if rows.empty or not finish.eq(1).any():
        return None
    return rows.assign(finish_position=finish)[["driver", "team", "grid_position", "finish_position"]]


def score_forecast(forecast: pd.DataFrame, results: pd.DataFrame) -> dict:
    """Metrics of one forecast. A winner who was not in it counts as probability zero."""
    race_id = str(forecast["race_id"].iloc[0])
    predicted = forecast.drop(columns=["finish_position", "grid_position"], errors="ignore")
    joined = predicted.merge(results.drop(columns="team"), on="driver", how="outer", indicator=True)
    joined["race_id"] = race_id
    for column in ("race_probability", "podium_probability"):
        joined[column] = joined[column].fillna(0.0)
    metrics = evaluate_predictions(joined)
    winner = results.loc[results["finish_position"].eq(1), "driver"].iloc[0]
    favourite = forecast.loc[forecast["race_probability"].idxmax()]
    grid = pd.to_numeric(results["grid_position"], errors="coerce")
    pole = results.loc[grid.eq(1), "driver"]
    pole = pole.iloc[0] if len(pole) else None
    by_podium = lambda rows, column, ascending: rows.sort_values(column, ascending=ascending)["driver"].head(3)  # noqa: E731
    return {
        "predicted_winner": favourite["driver"],
        "predicted_winner_probability": float(favourite["race_probability"]),
        "actual_winner": winner,
        "actual_winner_probability": float(joined.loc[joined["driver"].eq(winner), "race_probability"].iloc[0]),
        "winner_correct": bool(favourite["driver"] == winner),
        "log_loss": metrics["race_log_loss"],
        "predicted_top3": " ".join(by_podium(forecast, "race_probability", False)),
        "actual_top3": " ".join(by_podium(results, "finish_position", True)),
        "top3_overlap": int(round(metrics["top_three_overlap"] * 3)),
        "podium_brier": metrics["podium_brier_score"],
        "finish_order_spearman": metrics["finish_order_spearman"],
        "pole_sitter": pole,
        "pole_sitter_won": bool(pole == winner) if pole else None,
        "drivers_not_matched": " ".join(joined.loc[joined["_merge"].ne("both"), "driver"]),
    }


def scorecard(runs: Path, manual: Path, table: pd.DataFrame, stored: pd.DataFrame, git_dir: str | None = None,
              starts=session_starts) -> pd.DataFrame:
    kept = {row["forecast"]: {key: (None if pd.isna(row.get(key)) else row.get(key)) for key in KEPT}
            for row in stored.to_dict("records")}
    rows = []
    for path in sorted(runs.glob(f"forecast_*/{FORECAST}")):
        forecast = pd.read_parquet(path)
        race_id = str(forecast["race_id"].iloc[0])
        results = find_results(race_id, manual, table)
        if results is None:
            print(f"{path.parent.name}: no result for {race_id} yet")
            continue
        name = path.parent.name
        before = kept.get(name, {})
        facts = provenance(path, before, git_dir)
        times = {key: before.get(key) for key in ("race_date", "qualifying_date")}
        if not all(times.values()):
            times = {**times, **starts(race_id)}
        rows.append({
            "forecast": name, "race_id": race_id, "track": forecast["track"].iloc[0],
            "mode": forecast["forecast_mode"].iloc[0],
            "trained_through_race": int(forecast["training_through_race"].iloc[0]),
            "race_date": times["race_date"], "qualifying_date": times["qualifying_date"],
            "committed_at": facts["committed_at"], "pre_race": is_before(facts["committed_at"], times["race_date"]),
            "pre_qualifying": is_before(facts["committed_at"], times["qualifying_date"]),
            **score_forecast(forecast, results),
            **{key: facts[key] for key in ("committed_at_source", "commit", "sha256")},
        })
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    return frame.iloc[np.lexsort([frame["mode"].ne("pre-weekend"), race_order(frame["race_id"])])].reset_index(drop=True)


def summarise(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"forecasts": 0}
    return {
        "forecasts": len(rows),
        "races": rows["race_id"].tolist(),
        "winners_correct": int(rows["winner_correct"].sum()),
        "pole_sitters_won": int(rows["pole_sitter_won"].eq(True).sum()),
        "mean_log_loss": float(rows["log_loss"].mean()),
        "mean_top3_overlap": float(rows["top3_overlap"].mean()),
        "mean_podium_brier": float(rows["podium_brier"].mean()),
        "mean_finish_order_spearman": float(rows["finish_order_spearman"].mean()),
    }


def score_season(folder: Path, final: Path) -> dict:
    """The stored season forecast against the final standings."""
    report = {}
    for kind, key in (("driver", "driver"), ("constructor", "team")):
        forecast = pd.read_parquet(folder / f"{kind}_forecast.parquet")
        actual = pd.read_csv(final / f"{kind}s.csv")
        joined = forecast.merge(actual[[key, "position", "points"]], on=key, how="inner", validate="one_to_one")
        error = joined["points"] - joined["expected_final_points"]
        inside = joined["points"].between(joined["points_p05"], joined["points_p95"])
        report[kind] = {
            "compared": len(joined),
            "champion": str(actual.loc[actual["position"].eq(1), key].iloc[0]),
            "favourite": str(forecast.loc[forecast["win_probability"].idxmax(), key]),
            "favourite_probability": float(forecast["win_probability"].max()),
            "points_mean_absolute_error": float(error.abs().mean()),
            "points_if_nothing_changed_error": float((joined["points"] - joined["current_points"]).abs().mean()),
            "inside_5_to_95_percent_range": int(inside.sum()),
            "outside_range": joined.loc[~inside, key].tolist(),
            "position_spearman": float(joined["expected_final_position"].corr(joined["position"], method="spearman")),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--manual", default="data/manual")
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--git-dir", default=None, help="repository to take commit times from (default: this one)")
    parser.add_argument("--out", default="runs/forecast_scorecard")
    args = parser.parse_args()
    runs, output = Path(args.runs), Path(args.out)
    card_path, summary_path = output / "scorecard.csv", output / "summary.json"
    stored = pd.read_csv(card_path) if card_path.exists() else pd.DataFrame()
    old = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    card = scorecard(runs, Path(args.manual), pd.read_parquet(args.features), stored, args.git_dir)
    if card.empty:
        raise SystemExit("no stored forecast has a result yet")

    shown = card[card["pre_race"]]
    summary = {
        "note": "pre_race: git shows this exact file was committed before the race started. "
                "Averages cover those forecasts only, by mode: two forecasts of one race are not two results. "
                "Before qualifying the pole-sitter is not known, so pole_sitters_won is not a like-for-like "
                "comparison for pre-weekend forecasts.",
        "pre_race": {mode: summarise(group) for mode, group in shown.groupby("mode")},
        "not_shown_to_be_pre_race": card.loc[~card["pre_race"], "forecast"].tolist(),
        "seasons": {},
    }
    for path in sorted(runs.glob(f"season_forecast_*/{SEASON_FORECAST}")):
        info = json.loads(path.with_name("summary.json").read_text(encoding="utf-8"))
        final = runs / f"season_final_{info['season']}"
        if not (final / "drivers.csv").exists():
            continue
        facts = provenance(path, old.get("seasons", {}).get(path.parent.name, {}), args.git_dir)
        first = min((row["race_id"] for row in info["remaining"]), key=lambda race: int(race.split("_")[1]))
        start = old.get("seasons", {}).get(path.parent.name, {}).get("first_race_date") \
            or session_starts(first).get("race_date")
        summary["seasons"][path.parent.name] = {
            "completed_races": info["completed_races"], "first_race_forecast": first, "first_race_date": start,
            "pre_race": is_before(facts["committed_at"], start), **facts, **score_season(path.parent, final),
        }
    output.mkdir(parents=True, exist_ok=True)
    card.to_csv(card_path, index=False, float_format="%.6f")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(card.drop(columns=["sha256", "commit", "qualifying_date"]).T.to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

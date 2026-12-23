"""Export the committed results in runs/ as small JSON files for the showcase site.

    python scripts/export_site_data.py [--runs runs] [--out website/data]

Reads CSV and JSON only (no parquet). Every input path is checked before
anything is written, so a missing or renamed file fails with its path and
leaves the output folder untouched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

MIN_BIN_ROWS = 20  # same rule as scripts/make_figures.py
DECIMALS = 5  # 4 would double-round the log-loss difference (-0.35354 -> -0.3535 -> -0.353, README says -0.354)

INPUTS = {
    "metrics": "race_order_walk_forward/metrics.json",
    "wdc": "race_order_championship_walk_forward/wdc_checkpoint_scores.json",
    "forecast_summary": "forecast_2026_22_post_qualifying/summary.json",
    "forecast_table": "forecast_2026_22_post_qualifying/race_forecast.csv",
    "season_summary": "season_forecast_2026/summary.json",
    "season_table": "season_forecast_2026/driver_forecast.csv",
    "strategy": "strategy_validation/summary.json",
    "fit": "fit_diagnostics/summary.json",
    "race_pace": "race_pace/circuits.csv",
    "layouts": "track_layout/layouts.csv",
    "pace_races": "race_pace/races.csv",
    "pace_teams": "race_pace/teams.csv",
    "race_results": "race_order_walk_forward/race_prediction_actual.csv",
}

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference"
TRACK_OUTLINES = "f1-circuits.geojson"
# Circuits shown in the site's lap view, in display order, with their f1-circuits ids.
LAP_VIEW_CIRCUITS = {
    "losail": "qa-2004",
    "bahrain": "bh-2002",
    "suzuka": "jp-1962",
    "monza": "it-1922",
    "silverstone": "gb-1948",
}
OUTLINE_POINTS = 240


def _read_table(path: Path, text_columns: tuple[str, ...]) -> pd.DataFrame:
    """Read a CSV so that text such as the driver code "NA" is not turned into NaN.

    Only the numeric columns treat an empty cell as missing.
    """
    header = pd.read_csv(path, nrows=0).columns
    numeric = [column for column in header if column not in text_columns]
    return pd.read_csv(path, keep_default_na=False, na_values={column: [""] for column in numeric})


def _round(value):
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round(item) for item in value]
    return value


def _interval(mean: float, low: float, high: float) -> dict:
    return {"mean": mean, "low": low, "high": high, "established": bool(low > 0 or high < 0)}


def _stat(block: dict) -> dict:
    return {"mean": block["mean"], "low": block["ci95_low"], "high": block["ci95_high"]}


def _stats(blocks: dict) -> dict:
    return {name: _stat(block) for name, block in blocks.items()}


def _bins(rows: list[dict]) -> list[dict]:
    keys = ("band", "rows", "predicted", "observed")
    return [{key: row[key] for key in keys} for row in rows if row["rows"] >= MIN_BIN_ROWS]


def _headline(metrics: dict, wdc: dict) -> dict:
    overall = metrics["overall"]
    grid = metrics["model_vs_grid_only_log_loss"]
    pole = metrics["model_vs_pole_sitter_accuracy"]  # stored as pole minus model
    return {
        "races": overall["races"],
        "first_season": metrics["protocol"]["first_scored_season"],
        "last_season": max(int(season) for season in metrics["by_season"]),
        "log_loss": {
            "model": overall["race_log_loss"],
            "grid_only": overall["grid_only_log_loss"],
            "difference": _interval(grid["mean_difference"], grid["ci95_low"], grid["ci95_high"]),
        },
        "winner_accuracy": {
            "model": overall["winner_accuracy"],
            "pole_sitter": overall["pole_sitter_accuracy"],
            "difference": _interval(-pole["mean_difference"], -pole["ci95_high"], -pole["ci95_low"]),
        },
        "winner_in_top_three": overall["winner_in_top_three"],
        "championship": {
            "checkpoints": wdc["checkpoints"],
            "seasons": wdc["seasons"],
            "champion_was_favourite": wdc["champion_was_favourite"],
        },
    }


def _race_forecast(summary: dict, table: pd.DataFrame) -> dict:
    drivers = [
        {
            "position": int(row.predicted_position),
            "driver": row.driver,
            "team": row.team,
            "grid": None if pd.isna(row.grid_position) else int(row.grid_position),  # NaN = pit-lane start
            "win": float(row.race_probability),
            "podium": float(row.podium_probability),
            "points": float(row.points_probability),
            "expected_position": float(row.expected_position),
        }
        for row in table.sort_values("predicted_position").itertuples()
    ]
    return {
        "race_id": summary["race_id"],
        "track": summary["track"],
        "mode": summary["forecast_mode"],
        "trained_on_races": summary["trained_on_races"],
        "drivers": drivers,
    }


def _season(summary: dict, table: pd.DataFrame) -> dict:
    table = table.sort_values("expected_final_points", ascending=False, kind="stable")
    drivers = [
        {
            "driver": row.driver,
            "team": row.team,
            "current_points": float(row.current_points),
            "expected_points": float(row.expected_final_points),
            "points_p05": float(row.points_p05),
            "points_p95": float(row.points_p95),
            "win_probability": float(row.win_probability),
            "title_status": row.title_status,
        }
        for row in table.itertuples()
    ]
    return {
        "season": summary["season"],
        "completed_races": summary["completed_races"],
        "remaining": [{"race_id": r["race_id"], "track": r["track"]} for r in summary["remaining"]],
        "drivers": drivers,
    }


def _results(table: pd.DataFrame) -> dict:
    """Every walk-forward race: the model's most likely winner against the actual winner.

    The pick is the driver with the highest win probability; ``winner_rank`` is
    where the actual winner sat in that ordering (1 means the pick won).
    """
    races = []
    for race_id, race in table.groupby("race_id", sort=False):
        winners = race[race["finish_position"] == 1]
        if len(winners) != 1:
            raise ValueError(f"{race_id}: expected exactly one winner, found {len(winners)}")
        ordered = race.sort_values("race_probability", ascending=False, kind="stable").reset_index(drop=True)
        pick, winner = ordered.iloc[0], winners.iloc[0]
        rank = int(ordered.index[ordered["driver"] == winner["driver"]][0]) + 1
        pole = race[race["grid_position"] == 1]
        season, round_ = (int(part) for part in str(race_id).split("_"))
        races.append({
            "race_id": race_id,
            "season": season,
            "round": round_,
            "name": race["track"].iloc[0],
            "pick": pick["driver"],
            "pick_team": pick["team"],
            "pick_probability": float(pick["race_probability"]),
            "winner": winner["driver"],
            "winner_team": winner["team"],
            "winner_probability": float(winner["race_probability"]),
            "winner_rank": rank,
            "winner_grid": None if pd.isna(winner["grid_position"]) else int(winner["grid_position"]),
            "pole_won": bool(len(pole) == 1 and pole["driver"].iloc[0] == winner["driver"]),
            "correct": rank == 1,
        })
    races.sort(key=lambda r: (r["season"], r["round"]))
    seasons = []
    for season in sorted({r["season"] for r in races}):
        rows = [r for r in races if r["season"] == season]
        seasons.append({
            "season": season,
            "races": len(rows),
            "picked": sum(r["correct"] for r in rows),
            "top_three": sum(r["winner_rank"] <= 3 for r in rows),
            "pole_won": sum(r["pole_won"] for r in rows),
        })
    return {"seasons": seasons, "races": races}


def _strategy(summary: dict) -> dict:
    test = summary["test"]
    tuned = test["stop_count_accuracy"]["simulator_tuned"]
    one_stop = test["tuned_minus_baseline_stop_accuracy"]["always_one_stop"]
    closer = test["first_stop_laps_closer_than_last_year"]["simulator_tuned"]
    return {
        "races": tuned["races"],
        "drivers": tuned["drivers"],
        "calibration_seasons": summary["calibration_seasons"],
        "stop_count": _stats(test["stop_count_accuracy"]),
        "first_stop_error_laps": _stats(test["first_stop_abs_error_laps"]),
        "compound": _stats(test["first_stop_compound_accuracy"]),
        "stop_count_vs_one_stop": _interval(one_stop["mean"], one_stop["ci95_low"], one_stop["ci95_high"]),
        "first_stop_closer_than_last_year": _interval(closer["mean"], closer["ci95_low"], closer["ci95_high"]),
    }


def _fit(summary: dict) -> dict:
    return {
        "variants": [
            {
                "variant": row["variant"],
                "in_sample": row["in_sample_log_loss"],
                "out_of_sample": row["out_of_sample_log_loss"],
                "minus_published": _interval(
                    row["minus_published"], row["minus_published_ci95_low"], row["minus_published_ci95_high"]
                ),
            }
            for row in summary["race_model"]
        ]
    }


def _outline(coordinates: list) -> list[list[float]]:
    """A closed lon/lat centreline as OUTLINE_POINTS evenly spaced points, in metres
    east and south of its centre (south so that screen y grows downwards)."""
    lat0 = sum(p[1] for p in coordinates) / len(coordinates)
    lon0 = sum(p[0] for p in coordinates) / len(coordinates)
    east = 111_320 * math.cos(math.radians(lat0))
    points = [((p[0] - lon0) * east, (p[1] - lat0) * 110_540) for p in coordinates]
    if points[0] == points[-1]:
        points = points[:-1]
    ring = points + points[:1]
    distance = [0.0]
    for a, b in zip(ring, ring[1:]):
        distance.append(distance[-1] + math.dist(a, b))
    total, out, j = distance[-1], [], 0
    for k in range(OUTLINE_POINTS):
        target = total * k / OUTLINE_POINTS
        while distance[j + 1] < target:
            j += 1
        a, b = ring[j], ring[j + 1]
        t = (target - distance[j]) / ((distance[j + 1] - distance[j]) or 1.0)
        out.append([round(a[0] + (b[0] - a[0]) * t, 1), round(-(a[1] + (b[1] - a[1]) * t), 1)])
    return out


def _field(circuit: str, races: pd.DataFrame, teams: pd.DataFrame) -> dict:
    """Each team's measured race pace in the latest race at ``circuit``, fastest first."""
    at = races[races["circuit"] == circuit].sort_values(["season", "race_id"])
    if at.empty:
        raise KeyError(f"no race-pace race for {circuit}")
    last = at.iloc[-1]
    rows = teams[teams["race_id"] == last["race_id"]].sort_values("pace_gap_pct")
    return {
        "race_id": last["race_id"],
        "season": int(last["season"]),
        "teams": [
            {"team": r.team, "gap_pct": float(r.pace_gap_pct), "deg_rel": float(r.deg_rel_s_per_lap)}
            for r in rows.itertuples()
        ],
    }


def _tracks(geojson: dict, pace: pd.DataFrame, layouts: pd.DataFrame, races: pd.DataFrame, teams: pd.DataFrame) -> dict:
    features = {f["properties"]["id"]: f for f in geojson["features"]}
    pace, layouts = pace.set_index("circuit"), layouts.set_index("circuit")
    tracks = {}
    for circuit, feature_id in LAP_VIEW_CIRCUITS.items():
        if feature_id not in features:
            raise KeyError(f"no track outline {feature_id} for {circuit} in {TRACK_OUTLINES}")
        if circuit not in pace.index or circuit not in layouts.index:
            raise KeyError(f"no race-pace or layout row for {circuit}")
        p, layout = pace.loc[circuit], layouts.loc[circuit]
        tracks[circuit] = {
            "name": layout["name"],
            "gp": p["track"],
            "races": int(p["races"]),
            "length_km": float(layout["length_km"]),
            "corners": int(layout["corners"]),
            "deg": float(p["deg_s_per_lap"]),
            "quad": float(p["deg_quad_s_per_lap2"]),
            "deg20": float(p["deg_at_20_laps_s"]),
            "deg20_range": p["deg_at_20_laps_range"],
            "outline": _outline(features[feature_id]["geometry"]["coordinates"]),
            "field": _field(circuit, races, teams),
        }
    return tracks


def export_site_data(runs: Path, out: Path, reference: Path = REFERENCE) -> dict[str, dict]:
    """Write the site's JSON files into ``out`` and return the payloads by file stem."""
    runs, out, reference = Path(runs), Path(out), Path(reference)
    paths = {name: runs / relative for name, relative in INPUTS.items()}
    paths["outlines"] = reference / TRACK_OUTLINES
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(str(path))

    def load(name: str) -> dict:
        return json.loads(paths[name].read_text())

    metrics = load("metrics")
    payloads = {
        "headline": _headline(metrics, load("wdc")),
        "calibration": {
            "win": _bins(metrics["win_reliability"]),
            "podium": _bins(metrics["podium_reliability"]),
        },
        "race_forecast": _race_forecast(load("forecast_summary"), _read_table(paths["forecast_table"], ("driver", "team"))),
        "season": _season(load("season_summary"), _read_table(paths["season_table"], ("driver", "team", "title_status"))),
        "results": _results(_read_table(paths["race_results"], ("race_id", "track", "driver", "team"))),
        "strategy": _strategy(load("strategy")),
        "fit": _fit(load("fit")),
        "tracks": _tracks(
            load("outlines"),
            _read_table(paths["race_pace"], ("circuit", "track", "deg_at_20_laps_range")),
            _read_table(paths["layouts"], ("circuit", "name")),
            _read_table(paths["pace_races"], ("race_id", "track", "circuit", "mixed_conditions")),
            _read_table(paths["pace_teams"], ("race_id", "team", "mixed_conditions")),
        ),
    }
    payloads = {stem: _round(payload) for stem, payload in payloads.items()}
    out.mkdir(parents=True, exist_ok=True)
    for stem, payload in payloads.items():
        (out / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payloads


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export site data from runs/ to JSON for the showcase website.")
    parser.add_argument("--runs", type=Path, default=root / "runs")
    parser.add_argument("--out", type=Path, default=root / "website" / "data")
    args = parser.parse_args()
    payloads = export_site_data(args.runs, args.out)
    for stem in payloads:
        print(f"wrote {args.out / (stem + '.json')}")


if __name__ == "__main__":
    main()

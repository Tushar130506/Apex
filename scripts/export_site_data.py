"""Export the committed results in runs/ as small JSON files for the showcase site.

    python scripts/export_site_data.py [--runs runs] [--out website/data]

Reads CSV and JSON only (no parquet). Every input path is checked before
anything is written, so a missing or renamed file fails with its path and
leaves the output folder untouched.
"""
from __future__ import annotations

import argparse
import json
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
}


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


def export_site_data(runs: Path, out: Path) -> dict[str, dict]:
    """Write the site's JSON files into ``out`` and return the payloads by file stem."""
    runs, out = Path(runs), Path(out)
    paths = {name: runs / relative for name, relative in INPUTS.items()}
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
        "strategy": _strategy(load("strategy")),
        "fit": _fit(load("fit")),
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

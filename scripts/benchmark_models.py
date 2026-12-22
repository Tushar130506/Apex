#!/usr/bin/env python
"""Compare APEX with the kinds of F1 prediction model that are publicly available.

APEX's stored walk-forward forecasts are read, checked against their stored
metrics, and compared race by race with simple reimplementations of commonly
published approaches (``apex.models.public_baselines``). APEX is not refitted.

    python scripts/benchmark_models.py

Writes ``summary.json`` and ``races.csv`` to ``--out``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

# One thread per process; set before numpy loads and inherited by the workers.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apex.features.form_features import build_order_features, race_order
from apex.models.public_baselines import (
    BASELINES, FITTED, METRICS, add_probabilities, race_scores, score_baseline,
)
from apex.models.race_order import evaluate_predictions, paired_bootstrap
from apex.models.walk_forward import MIN_TRAINING_RACES

STORED_NAMES = {
    "winner_accuracy": "winner_accuracy",
    "winner_in_top_three": "winner_in_top_three",
    "winner_log_loss": "race_log_loss",
    "podium_overlap": "top_three_overlap",
    "finish_order_spearman": "finish_order_spearman",
}
CHUNK_RACES = 15


def load_apex(folder: Path) -> tuple[pd.DataFrame, dict]:
    """Stored APEX forecasts, after checking they reproduce the stored metrics."""
    full = folder / "race_predictions.parquet"
    exact = full.exists()
    table = pd.read_parquet(full) if exact else pd.read_csv(folder / "race_prediction_actual.csv")
    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["overall"]
    again = evaluate_predictions(table)
    tolerance = 1e-9 if exact else 1e-3  # the CSV is rounded to five decimals
    for name in ("races", *STORED_NAMES.values()):
        if abs(again[name] - stored[name]) > tolerance:
            raise SystemExit(f"stored APEX predictions do not reproduce {name}: {again[name]} vs {stored[name]}")
    group = table.groupby("race_id")
    table["win_probability"] = table["race_probability"]
    table["win_rank"] = group["race_probability"].rank(method="first", ascending=False)
    # As in metrics.json: the podium pick is the three most likely winners.
    table["podium_rank"] = table["win_rank"]
    table["finish_rank"] = table["expected_position"]
    return table, stored


def compare(apex: pd.DataFrame, model: pd.DataFrame) -> dict:
    """APEX minus model for every metric, with a paired race-bootstrap 95% interval."""
    result = {}
    for metric, (_, higher) in METRICS.items():
        sign = -1.0 if higher else 1.0  # paired_bootstrap compares losses
        boot = paired_bootstrap(sign * apex[metric].to_numpy(), sign * model[metric].to_numpy())
        ends = sorted((sign * boot["ci95_low"], sign * boot["ci95_high"]))
        # An end that is zero up to rounding does not exclude zero.
        ends = [0.0 if abs(end) < 1e-9 else end for end in ends]
        verdict = "not established"
        if boot["ci95_high"] < -1e-9:
            verdict = "APEX better"
        elif boot["ci95_low"] > 1e-9:
            verdict = "APEX worse"
        result[metric] = {
            "apex_minus_model": sign * boot["mean_difference"],
            "ci95_low": ends[0], "ci95_high": ends[1], "verdict": verdict,
        }
    return result


def means(scores: pd.DataFrame) -> dict:
    return {"races": len(scores), **{metric: float(scores[metric].mean()) for metric in METRICS}}


def by_season(scores: pd.DataFrame) -> dict:
    return {season: means(group) for season, group in scores.groupby(scores.index.str[:4])}


def count_verdicts(models: list[dict], key: str) -> dict:
    found = [row["verdict"] for model in models for row in model[key].values()]
    return {value: found.count(value) for value in ("APEX better", "not established", "APEX worse")}


def best_competitors(models: list[dict]) -> dict:
    """The strongest competitor on each metric and how APEX compares with it."""
    result = {}
    for metric, (_, higher) in METRICS.items():
        best = (max if higher else min)(models, key=lambda model: model["overall"][metric])
        result[metric] = {"id": best["id"], "value": best["overall"][metric], **best["versus_apex"][metric]}
    return result


def run_baselines(features: pd.DataFrame, orders: list[int], seed: int, workers: int) -> dict[str, pd.DataFrame]:
    """Score every baseline; fitted ones are split into blocks of races."""
    slow_first = sorted(BASELINES, key=lambda name: (name != "random_forest", name not in FITTED))
    jobs = []
    for name in slow_first:
        size = CHUNK_RACES if name in FITTED else len(orders)
        jobs += [(name, orders[start:start + size]) for start in range(0, len(orders), size)]
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in BASELINES}
    if workers <= 1:
        for name, block in jobs:
            parts[name].append(score_baseline(name, features, block, seed))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [(name, pool.submit(score_baseline, name, features, block, seed)) for name, block in jobs]
            for name, future in futures:
                parts[name].append(future.result())
    return {name: add_probabilities(pd.concat(blocks, ignore_index=True)) for name, blocks in parts.items()}


def show(apex: dict, models: list[dict], key: str, compared: str) -> None:
    marks = {"APEX better": "+", "APEX worse": "-", "not established": " "}
    print(f"\n{'model':36s}" + "".join(f"{label:>23s}" for label, _ in METRICS.values()))
    print(f"{'APEX':36s}" + "".join(f"{apex[key][metric]:>22.3f} " for metric in METRICS))
    for model in models:
        cells = [f"{model[key][metric]:>22.3f}{marks[model[compared][metric]['verdict']]}" for metric in METRICS]
        print(f"{model['name']:36s}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default=str(ROOT / "runs/walk_forward_championship/input_features.parquet"))
    parser.add_argument("--apex", default=str(ROOT / "runs/race_order_walk_forward"))
    parser.add_argument("--out", default=str(ROOT / "runs/model_benchmark"))
    parser.add_argument("--last-race", help="ignore everything after this race, e.g. 2026_19 (default: use all)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    started = time.time()

    predictions, stored = load_apex(Path(args.apex))
    table = pd.read_parquet(args.features)
    if args.last_race:
        last = int(race_order(pd.Series([args.last_race])).iloc[0])
        predictions = predictions[race_order(predictions["race_id"]).le(last)].reset_index(drop=True)
        table = table[race_order(table["race_id"]).le(last)].reset_index(drop=True)
    features = build_order_features(table)
    scored_orders = sorted(race_order(predictions["race_id"]).unique().tolist())
    every_order = sorted(race_order(features["race_id"]).unique().tolist())
    warmup = [
        value for position, value in enumerate(every_order)
        if position >= MIN_TRAINING_RACES and value < scored_orders[0]
    ]
    keys = ["race_id", "driver", "finish_position"]
    in_scope = features[features["race_id"].isin(predictions["race_id"])]
    left, right = (table[keys].sort_values(keys[:2]).reset_index(drop=True) for table in (in_scope, predictions))
    if not left.equals(right):
        raise SystemExit("the feature table and the stored APEX predictions disagree on entrants or results")

    apex_races = race_scores(predictions)
    apex = {"overall": means(apex_races), "by_season": by_season(apex_races)}
    if not args.last_race and any(abs(apex["overall"][name] - stored[old]) > 1e-3 for name, old in STORED_NAMES.items()):
        raise SystemExit("race-level scoring does not reproduce the stored APEX metrics")
    recent = apex_races.index.str.startswith("2026")
    apex["season_2026"] = means(apex_races[recent])

    scored = run_baselines(features, warmup + scored_orders, args.seed, args.workers)
    models, race_tables = [], [apex_races.assign(model="apex")]
    for name, info in BASELINES.items():
        table = scored[name][scored[name]["race_id"].isin(apex_races.index)]
        raw, calibrated = race_scores(table, "raw_probability"), race_scores(table, "win_probability")
        losses = {
            "uncalibrated": float(raw["winner_log_loss"].mean()),
            "calibrated": float(calibrated["winner_log_loss"].mean()),
        }
        # Whichever suits the competitor better; it changes the log loss only.
        chosen = min(losses, key=losses.get)
        races = (calibrated if chosen == "calibrated" else raw).loc[apex_races.index]
        race_tables.append(races.assign(model=name))
        models.append(
            {
                "id": name, "name": info.name, "kind": info.kind, "uses": info.uses, "settings": info.settings,
                "probabilities": chosen, "log_loss_by_calibration": losses,
                "overall": means(races), "season_2026": means(races[recent]), "by_season": by_season(races),
                "versus_apex": compare(apex_races, races),
                "versus_apex_2021_2025": compare(apex_races[~recent], races[~recent]),
                "versus_apex_2026": compare(apex_races[recent], races[recent]),
            }
        )

    podium_by_podium = predictions.assign(
        podium_rank=predictions.groupby("race_id")["podium_probability"].rank(method="first", ascending=False)
    )
    report = {
        "question": "Is APEX better than the kinds of F1 prediction model that are publicly available?",
        "protocol": {
            "races": len(apex_races), "first_race": apex_races.index[0], "last_race": apex_races.index[-1],
            "warmup_races": len(warmup), "refit": "before every race, on all earlier races", "seed": args.seed,
            "interval": "paired race bootstrap, 10000 draws, 95%",
            "difference": "APEX minus model; for log loss lower is better, otherwise higher",
        },
        "metrics": {name: {"label": label, "higher_is_better": higher} for name, (label, higher) in METRICS.items()},
        "apex": {
            "id": "apex", "name": "APEX", **apex,
            "podium_overlap_picking_by_podium_probability": means(race_scores(podium_by_podium))["podium_overlap"],
        },
        "models": models,
        "verdict_counts": count_verdicts(models, "versus_apex"),
        "verdict_counts_2026": count_verdicts(models, "versus_apex_2026"),
        "best_competitor_by_metric": best_competitors(models),
        "no_established_difference_on_any_metric": [
            model["id"] for model in models
            if all(row["verdict"] == "not established" for row in model["versus_apex"].values())
        ],
        "notes": [
            "The competitors are reimplementations of commonly published kinds of model with ordinary settings, "
            "not other people's code. A particular published project may do better or worse.",
            f"{len(models) * len(METRICS)} comparisons are made at 95% without correction, so a few verdicts could be chance. "
            "The comparisons are also correlated: same races, same APEX forecasts.",
            "APEX's design was chosen on 2021-2025 races, which favours it there. 2026 is reported alone, "
            f"but {int(np.sum(recent))} races can only establish large differences.",
            "The competitors were not tuned; tuning them could narrow the gap.",
            "The competitors use APEX's cleaned data and form features, which is better input than many have.",
            "The championship leader, last winner and Elo do not use the starting grid; the other models do.",
            "For a rule, each driver's win probability is how often that rank of the rule won in earlier races.",
            "For each competitor the better of its calibrated and uncalibrated log loss is used, "
            "chosen after the fact in its favour.",
            "Standings count Grand Prix points only; sprint points are not in the feature table.",
            "Classifiers use a separate winner classifier, podium classifier and finishing-position regressor.",
        ],
    }
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    everything = pd.concat(race_tables).reset_index()
    everything.insert(1, "season", everything["race_id"].str[:4].astype(int))
    everything = everything[["race_id", "season", "model", "pick", "actual", "winner_probability", *METRICS]]
    everything.to_csv(output / "races.csv", index=False, float_format="%.5f")

    print(f"All {len(apex_races)} races (+ APEX better, - APEX worse, blank: not established)", end="")
    show(apex, models, "overall", "versus_apex")
    print(f"\n2026 alone ({int(np.sum(recent))} races)", end="")
    show(apex, models, "season_2026", "versus_apex_2026")
    print(f"\nAll races: {report['verdict_counts']}\n2026: {report['verdict_counts_2026']}\nwritten to {output} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()

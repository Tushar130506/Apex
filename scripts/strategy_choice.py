#!/usr/bin/env python
"""Probabilistic stop-count forecasts, scored against simple baselines.

  python scripts/strategy_choice.py

Reads runs/strategy_validation/{drivers.csv,plan_times.csv} (written by
scripts/validate_strategy.py) and fits ``apex.strategy.choice_model`` on the
calibration seasons (default 2024), the same split as the strategy
validation. Every method is fitted on the calibration seasons only and
scored on the other seasons, on the same drivers as the validation (those
whose circuit was raced the year before):

  base rate            stop-count shares in the calibration seasons
  last year            last year's shares at the circuit, shrunk towards the
                       base rate by a pseudo-count fitted on calibration
  simulator (point)    the tuned simulator's single answer, with the chance
                       it is right fitted on calibration and the rest spread
                       by the base rate
  logit, history       conditional logit on last year's shares only
  logit, times         conditional logit on the simulator's time gaps
  logit, times+history both

For the logits the simulator's wear scale is chosen by calibration
likelihood. Scores: log loss, ranked probability score (RPS) and accuracy of
the most likely count, each with a 95% interval from resampling races.
Also: an expanding window (each test season fitted on all seasons before it)
and leave-one-season-out fits (never scored on the seasons the simulator's
settings were tuned on, where its single answer is in-sample). Writes
runs/strategy_choice/{predictions.csv,summary.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from apex.strategy.choice_model import (
    STOP_COUNTS,
    StopCountLogit,
    history_feature,
    log_loss,
    outcome_index,
    ranked_probability_score,
    time_gaps,
)
from validate_strategy import bootstrap_interval

K = len(STOP_COUNTS)


def load(strategy_dir: Path) -> tuple[pd.DataFrame, dict[float, np.ndarray]]:
    drivers = pd.read_csv(strategy_dir / "drivers.csv")
    drivers = drivers[drivers["last_year_stops"].notna()].reset_index(drop=True)
    times = pd.read_csv(strategy_dir / "plan_times.csv")
    columns = [f"time_{count}_stops" for count in STOP_COUNTS]
    gaps = {}
    for scale, own in times.groupby("wear_scale"):
        joined = drivers[["race_id", "driver"]].merge(own, on=["race_id", "driver"], how="left")
        if joined[columns].isna().all(axis=1).any():
            raise ValueError(f"drivers without plan times at wear scale {scale}")
        gaps[float(scale)] = time_gaps(joined[columns].to_numpy(float))
    return drivers, gaps


def tuning_seasons(strategy_dir: Path, default: list[int]) -> list[int]:
    """Seasons the simulator's wear scale and stop cost were tuned on (its summary.json)."""
    path = strategy_dir / "summary.json"
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8")).get("calibration_seasons")
        if found:
            return [int(season) for season in found]
    return list(default)


def base_rate(outcome: np.ndarray) -> np.ndarray:
    counts = np.bincount(outcome, minlength=K) + 1.0
    return counts / counts.sum()


class Method:
    """fit(rows) on calibration rows, then predict(rows) -> n x K probabilities."""

    def __init__(self, name, fit, predict):
        self.name, self._fit, self._predict = name, fit, predict
        self.state = None

    def fit(self, rows):
        self.state = self._fit(rows)
        return self

    def predict(self, rows):
        return self._predict(self.state, rows)


def build_methods(data: dict) -> list[Method]:
    y, history, counts, gaps, point = data["y"], data["history"], data["counts"], data["gaps"], data["point"]

    def fit_base(rows):
        return base_rate(y[rows])

    def predict_base(state, rows):
        return np.tile(state, (len(rows), 1))

    def last_year_probs(rows, prior, strength):
        own = counts[rows]
        known = ~np.isnan(own).any(axis=1)
        out = np.tile(prior, (len(rows), 1))
        filled = own[known]
        out[known] = (filled + strength * prior) / (filled.sum(axis=1, keepdims=True) + strength)
        return out

    def fit_last_year(rows):
        prior = base_rate(y[rows])
        grid = np.geomspace(0.25, 200, 40)
        losses = [log_loss(last_year_probs(rows, prior, m), y[rows]).mean() for m in grid]
        return prior, float(grid[int(np.argmin(losses))])

    def predict_last_year(state, rows):
        return last_year_probs(rows, *state)

    def point_probs(rows, prior, hit):
        picked = point[rows]
        out = np.tile(prior, (len(rows), 1))
        out[np.arange(len(rows)), picked] = 0.0
        out *= (1 - hit) / out.sum(axis=1, keepdims=True)
        out[np.arange(len(rows)), picked] = hit
        return out

    def fit_point(rows):
        prior = base_rate(y[rows])
        grid = np.linspace(0.05, 0.99, 95)
        losses = [log_loss(point_probs(rows, prior, q), y[rows]).mean() for q in grid]
        return prior, float(grid[int(np.argmin(losses))])

    def predict_point(state, rows):
        return point_probs(rows, *state)

    def logit(use_times, use_history):
        def fit(rows):
            scales = sorted(gaps) if use_times else [None]
            best = None
            for scale in scales:
                model = StopCountLogit(use_times=use_times, use_history=use_history).fit(
                    y[rows], gaps[scale][rows] if use_times else gaps[sorted(gaps)[0]][rows], history[rows])
                loss = log_loss(model.predict_proba(
                    gaps[scale][rows] if use_times else gaps[sorted(gaps)[0]][rows], history[rows]), y[rows]).mean()
                if best is None or loss < best[0]:
                    best = (loss, scale, model)
            return best[1], best[2]

        def predict(state, rows):
            scale, model = state
            return model.predict_proba(gaps[scale if scale is not None else sorted(gaps)[0]][rows], history[rows])
        return fit, predict

    return [
        Method("base rate", fit_base, predict_base),
        Method("last year (shrunk to base rate)", fit_last_year, predict_last_year),
        Method("simulator, tuned single answer", fit_point, predict_point),
        Method("logit, last year only", *logit(False, True)),
        Method("logit, simulator times", *logit(True, False)),
        Method("logit, simulator times + last year", *logit(True, True)),
    ]


def score(probs: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    out = {}
    for name, values in (("log_loss", log_loss(probs, y)), ("rps", ranked_probability_score(probs, y)),
                         ("accuracy", (probs.argmax(axis=1) == y).astype(float))):
        low, high = bootstrap_interval(values, groups)
        out[name] = {"mean": float(values.mean()), "ci95_low": low, "ci95_high": high}
    return out


def paired(a: np.ndarray, b: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Mean of a - b per driver for log loss and RPS, intervals from resampling races."""
    out = {}
    for name, scorer in (("log_loss", log_loss), ("rps", ranked_probability_score)):
        difference = scorer(a, y) - scorer(b, y)
        low, high = bootstrap_interval(difference, groups)
        out[name] = {"mean": float(difference.mean()), "ci95_low": low, "ci95_high": high}
    return out


def leave_one_season_out(methods: list[Method], y: np.ndarray, seasons: np.ndarray,
                         tuned_seasons: list[int]) -> dict:
    """Fit on one season, score the others: log loss per method.

    The seasons the simulator's settings were tuned on are never scored: the
    tuned single answer is in-sample there.
    """
    loso = {}
    for season in sorted(set(seasons)):
        fit_rows = np.flatnonzero(seasons == season)
        score_rows = np.flatnonzero((seasons != season) & ~np.isin(seasons, tuned_seasons))
        if not len(score_rows):
            continue
        loso[str(season)] = {method.name: float(log_loss(method.fit(fit_rows).predict(score_rows),
                                                         y[score_rows]).mean())
                             for method in methods}
        loso[str(season)]["scored_seasons"] = sorted(int(value) for value in set(seasons[score_rows]))
        loso[str(season)]["drivers"] = int(len(score_rows))
    return loso


def describe_state(method: Method) -> dict:
    state = method.state
    if method.name.startswith("logit"):
        scale, model = state
        return {"wear_scale": scale, **model.named_params()}
    if method.name.startswith("last year"):
        return {"pseudo_count": state[1]}
    if method.name.startswith("simulator"):
        return {"chance_single_answer_right": state[1]}
    return {"shares": [float(value) for value in state]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", default="runs/strategy_validation")
    parser.add_argument("--calibration-seasons", type=int, nargs="+", default=[2024])
    parser.add_argument("--out", default="runs/strategy_choice")
    args = parser.parse_args()

    drivers, gaps = load(Path(args.strategy))
    tuned_seasons = tuning_seasons(Path(args.strategy), args.calibration_seasons)
    data = {
        "y": outcome_index(drivers["actual_stops"]),
        "counts": drivers[[f"last_year_drivers_{count}_stops" for count in STOP_COUNTS]].to_numpy(float),
        "gaps": gaps,
        "point": outcome_index(drivers["tuned_stops"]),
    }
    data["history"] = history_feature(data["counts"])
    y, groups, seasons = data["y"], drivers["race_id"].to_numpy(), drivers["season"].to_numpy()
    calibration = np.flatnonzero(np.isin(seasons, args.calibration_seasons))
    test = np.flatnonzero(~np.isin(seasons, args.calibration_seasons))

    methods = build_methods(data)
    predictions = drivers[["race_id", "season", "circuit", "driver", "actual_stops"]].iloc[test].copy()
    results, probs_by = {}, {}
    for method in methods:
        probs = method.fit(calibration).predict(test)
        probs_by[method.name] = probs
        results[method.name] = {"fitted": describe_state(method), **score(probs, y[test], groups[test])}
        for index, count in enumerate(STOP_COUNTS):
            predictions[f"{method.name} | p{count}"] = probs[:, index]

    full = "logit, simulator times + last year"
    baselines = [name for name in results if not name.startswith("logit")]
    best_baseline = min(baselines, key=lambda name: results[name]["log_loss"]["mean"])
    versus = {name: paired(probs_by[full], probs_by[name], y[test], groups[test])
              for name in results if name != full}

    # Expanding window: each test season fitted on every season before it.
    expanding = {}
    for season in sorted(set(seasons[test])):
        fit_rows = np.flatnonzero(seasons < season)
        score_rows = np.flatnonzero(seasons == season)
        expanding[str(season)] = {}
        for method in methods:
            probs = method.fit(fit_rows).predict(score_rows)
            expanding[str(season)][method.name] = float(log_loss(probs, y[score_rows]).mean())
        expanding[str(season)]["drivers"] = int(len(score_rows))

    loso = leave_one_season_out([method for method in methods if method.name in (full, best_baseline, "base rate")],
                                y, seasons, tuned_seasons)

    observed = np.bincount(y[test], minlength=K) / len(test)
    reliability = {name: {"predicted_share": [float(v) for v in probs_by[name].mean(axis=0)],
                          "observed_share": [float(v) for v in observed]} for name in results}

    summary = {
        "protocol": (f"Fitted on {args.calibration_seasons}, scored on the other seasons; drivers whose circuit "
                     "was raced the year before. Three stops means three or more."),
        "stop_counts": list(STOP_COUNTS),
        "test_drivers": int(len(test)),
        "test_races": int(len(set(groups[test]))),
        "calibration_drivers": int(len(calibration)),
        "methods": results,
        "best_baseline": best_baseline,
        "full_logit_minus": versus,
        "expanding_window_log_loss": expanding,
        "leave_one_season_out_log_loss": loso,
        "reliability_test": reliability,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [{"method": name, "log_loss": r["log_loss"]["mean"], "rps": r["rps"]["mean"],
             "accuracy": r["accuracy"]["mean"], **{k: v for k, v in r["fitted"].items() if k != "shares"}}
            for name, r in results.items()]
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(json.dumps({"full_logit_minus": versus, "expanding": expanding, "loso": loso}, indent=1))


if __name__ == "__main__":
    main()

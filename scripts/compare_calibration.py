#!/usr/bin/env python
"""Compare the race model's temperature calibration with a beta-calibration map.

  python scripts/compare_calibration.py

Reads stored walk-forward predictions (``raw_strength`` per driver) and
recalibrates them race by race, using only earlier scored races.

* ``current``: the stored probabilities, which use one temperature for the
  win and one for the places behind it.
* ``beta``: log-strengths ``a * log p + b * log(1 - p)``, where ``p`` is
  the raw win softmax. This is the diagonal case of Dirichlet calibration
  (Kull et al. 2019). ``b = 0`` is a temperature. ``b`` lets mid-range
  probabilities move differently from the favourite's. ``a`` and ``b`` are
  fitted on the exploded-logit loss over the top three places of earlier
  races and shrunk towards the identity.

The first ``MIN_HISTORY`` races of the file have no candidate history, so both
methods are scored on the races after them. 2026 is left out by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "src")
from apex.features.form_features import race_order
from apex.models.plackett_luce import _stage_terms, build_layout, position_probabilities
from apex.models.race_order import paired_bootstrap

MIN_HISTORY = 12
PRIOR_STRENGTH = 10.0
STAGES = (1.0, 1.0, 1.0)
# --later-only: the win keeps its stored temperature-calibrated probability and
# the map is fitted on, and applied to, the places behind the winner only.
LATER_STAGES = (0.0, 1.0, 1.0)


def _log_p(raw: np.ndarray, race_id: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"race": race_id.to_numpy(), "s": raw})
    peak = frame.groupby("race")["s"].transform("max").to_numpy()
    exp = np.exp(raw - peak)
    total = pd.Series(exp).groupby(frame["race"].to_numpy()).transform("sum").to_numpy()
    p = np.clip(exp / total, 1e-12, 1 - 1e-9)
    return np.log(p), np.log1p(-p)


def fit_beta(history: pd.DataFrame, stages: tuple[float, ...] = STAGES) -> tuple[float, float]:
    log_p, log_q = _log_p(history["raw_strength"].to_numpy(), history["race_id"])
    layout = build_layout(history["race_id"], history["finish_position"])

    def objective(theta):
        a, b = np.exp(theta[0]), theta[1]
        loss, _, _ = _stage_terms(a * log_p + b * log_q, layout, stages)
        return loss + 0.5 * PRIOR_STRENGTH * (theta[0] ** 2 + theta[1] ** 2)

    fit = minimize(objective, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4})
    return float(np.exp(fit.x[0])), float(fit.x[1])


def scores(race: pd.DataFrame, win: np.ndarray, podium: np.ndarray) -> dict:
    finish = pd.to_numeric(race["finish_position"], errors="coerce").to_numpy()
    won, on_podium = finish == 1, finish <= 3
    podium = np.clip(podium, 1e-6, 1 - 1e-6)
    return {
        "winner_log_loss": float(-np.log(max(win[won][0], 1e-12))),
        "podium_log_loss": float(-np.mean(on_podium * np.log(podium) + (~on_podium) * np.log1p(-podium))),
        "podium_brier": float(np.mean((podium - on_podium) ** 2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default="runs/race_order_walk_forward/race_predictions.parquet")
    parser.add_argument("--last-season", type=int, default=2025)
    parser.add_argument("--later-only", action="store_true")
    parser.add_argument("--only-season", type=int, default=None,
                        help="also report the bootstrap difference for this season alone")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.out = args.out or ("runs/calibration/compare_beta_later.json" if args.later_only
                            else "runs/calibration/compare_beta.json")
    data = pd.read_parquet(args.predictions)
    data = data[data["race_id"].str[:4].astype(int) <= args.last_season].copy()
    data["_order"] = race_order(data["race_id"])
    orders = sorted(data["_order"].unique())
    rows, params, bands = [], [], []
    for position, order in enumerate(orders):
        if position < MIN_HISTORY:
            continue
        race = data[data["_order"].eq(order)]
        history = data[data["_order"].lt(order)]
        log_p, log_q = _log_p(race["raw_strength"].to_numpy(), race["race_id"])
        if args.later_only:
            a, b = fit_beta(history, LATER_STAGES)
            win_strength = np.log(np.clip(race["race_probability"].to_numpy(), 1e-12, None))
            matrix = position_probabilities(win_strength, later_strengths=a * log_p + b * log_q,
                                            simulations=20000, seed=position)
        else:
            a, b = fit_beta(history)
            matrix = position_probabilities(a * log_p + b * log_q, simulations=20000, seed=position)
        beta = scores(race, matrix[:, 0], matrix[:, :3].sum(axis=1))
        current = scores(race, race["race_probability"].to_numpy(), race["podium_probability"].to_numpy())
        rows.append({"race_id": race["race_id"].iloc[0],
                     **{f"current_{k}": v for k, v in current.items()},
                     **{f"beta_{k}": v for k, v in beta.items()}})
        params.append({"race_id": race["race_id"].iloc[0], "a": a, "b": b})
        finish = pd.to_numeric(race["finish_position"], errors="coerce").to_numpy()
        bands.append(pd.DataFrame({"current": race["podium_probability"].to_numpy(),
                                   "beta": matrix[:, :3].sum(axis=1), "podium": finish <= 3}))
    table = pd.DataFrame(rows).set_index("race_id")
    report = {"mode": "later_only" if args.later_only else "all_places", "races": len(table), "first_race": table.index[0], "last_race": table.index[-1]}
    for metric in ("winner_log_loss", "podium_log_loss", "podium_brier"):
        report[metric] = {
            "current": float(table[f"current_{metric}"].mean()),
            "beta": float(table[f"beta_{metric}"].mean()),
            "difference": paired_bootstrap(table[f"beta_{metric}"].to_numpy(), table[f"current_{metric}"].to_numpy()),
        }
    season = table.index.str[:4]
    report["by_season_podium_log_loss"] = {
        year: {"current": float(rows_["current_podium_log_loss"].mean()),
               "beta": float(rows_["beta_podium_log_loss"].mean()), "races": int(len(rows_))}
        for year, rows_ in table.groupby(season)
    }
    if args.only_season:
        only = table[season.astype(int) == args.only_season]
        report[f"season_{args.only_season}_podium_log_loss_difference"] = paired_bootstrap(
            only["beta_podium_log_loss"].to_numpy(), only["current_podium_log_loss"].to_numpy())
    report["last_fit"] = params[-1]
    stacked = pd.concat(bands, ignore_index=True)
    edges = [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
    reliability = {}
    for name in ("current", "beta"):
        grouped = stacked.groupby(pd.cut(stacked[name], edges, include_lowest=True), observed=True)
        reliability[name] = [
            {"band": f"{band.left:.2f}-{band.right:.2f}", "rows": int(len(g)),
             "predicted": float(g[name].mean()), "observed": float(g["podium"].mean())}
            for band, g in grouped
        ]
    report["podium_reliability"] = reliability
    report["verdict"] = (
        "helps" if report["podium_log_loss"]["difference"]["ci95_high"] < 0
        and report["winner_log_loss"]["difference"]["mean_difference"] <= 0.005
        else "no measurable gain"
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

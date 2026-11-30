#!/usr/bin/env python
"""Tune the dynamic-rating filter on seasons before the evaluation window.

  python scripts/tune_dynamic_ratings.py

The filter's settings are chosen by its own one-step-ahead winner log loss over
2019-2020, with 2018 as burn-in. The race-model evaluation (2021 onward) never
sees this choice being made. The four drift variances are fitted on a log
scale; stage decay and the retirement rule are chosen from a small grid. The
regulation-reset factor is not tuned, because the window contains no reset.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "src")
from apex.features.dynamic_ratings import RatingParams, predictive_log_loss

DRIFT = ("driver_race_var", "team_race_var", "driver_season_var", "team_season_var")
# Plausible ranges on the log-strength scale. Without bounds the two-season
# window drives the variances to 0 or infinity, which it cannot identify.
BOUNDS = {
    "driver_race_var": (1e-4, 0.05),
    "team_race_var": (1e-4, 0.1),
    "driver_season_var": (1e-3, 0.5),
    "team_season_var": (1e-3, 1.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--first", type=int, default=201901)
    parser.add_argument("--last", type=int, default=202099)
    parser.add_argument("--out", default="runs/dynamic_ratings/tuning.json")
    args = parser.parse_args()
    table = pd.read_parquet(args.features)
    table = table[table["race_id"].str[:4].astype(int) * 100 <= args.last]

    def loss(params: RatingParams) -> float:
        return predictive_log_loss(table, params, first_order=args.first, last_order=args.last)

    results = []
    for decay, retire in itertools.product((0.6, 0.7, 0.8, 0.9), (False, True)):
        base = RatingParams(stage_decay=decay, include_retirements=retire)

        def objective(z, base=base):
            return loss(replace(base, **dict(zip(DRIFT, np.exp(z)))))

        start = np.log([getattr(base, name) for name in DRIFT])
        bounds = [tuple(np.log(BOUNDS[name])) for name in DRIFT]
        fit = minimize(objective, start, method="Nelder-Mead", bounds=bounds,
                       options={"maxiter": 120, "xatol": 0.05, "fatol": 1e-4})
        params = replace(base, **dict(zip(DRIFT, np.exp(fit.x))))
        results.append({"loss": float(fit.fun), "params": asdict(params)})
        print(f"decay={decay} retirements={retire}: {fit.fun:.4f}", flush=True)
    results.sort(key=lambda row: row["loss"])
    report = {
        "window": [args.first, args.last],
        "default_loss": loss(RatingParams()),
        "best": results[0],
        "all": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["best"], indent=2))


if __name__ == "__main__":
    main()

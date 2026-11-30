#!/usr/bin/env python
"""Over- and underfitting checks for the race model and the strategy tuning.

  python scripts/fit_diagnostics.py

Race model: for every race from ``--first-season`` the model is refitted on
earlier races only, at the published settings and at simpler and more
complex ones (regularisation, tree size, linear or trees alone, how fast old
races are forgotten, training window). Each variant reports its winner log
loss on the races it was trained on (in-sample) and on the race it predicts
(out-of-sample). Overfitting shows as a low in-sample loss with a worse
out-of-sample one; underfitting as both being high. Probabilities are the
model's raw (uncalibrated) softmax, so the variants are compared before the
temperature step.

Strategy: the two tuned settings are re-chosen with each season held in turn
as the tuning set, using the stored ``runs/strategy_validation/configurations.csv``,
to see whether the choice and its held-out accuracy are stable.

Writes runs/fit_diagnostics/{race_model_races_<run>.csv,race_model.csv,
strategy_tuning.csv,summary.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import build_order_features, race_order
from apex.models.race_order import RaceOrderModel, paired_bootstrap
from apex.models.walk_forward import MIN_TRAINING_RACES

PUBLISHED = "published (blend, l2 3, 5-leaf trees, 120 rounds, half-life 60 races)"
VARIANTS: dict[str, dict] = {
    "linear only, l2 30 (simpler)": dict(use_boosting=False, linear_params=dict(l2=30.0)),
    "linear only, l2 3": dict(use_boosting=False),
    "linear only, l2 0.3 (less regularised)": dict(use_boosting=False, linear_params=dict(l2=0.3)),
    "trees only": dict(boosted_weight=1.0),
    "blend, 40 tree rounds (simpler)": dict(boosted_params=dict(rounds=40)),
    PUBLISHED: dict(),
    "blend, 15-leaf trees, 400 rounds, l2 1 (more complex)": dict(
        boosted_params=dict(rounds=400, num_leaves=15, reg_lambda=1.0, min_child_samples=10)),
    "blend, half-life 20 races": dict(halflife_races=20.0),
    "blend, no forgetting": dict(halflife_races=None),
    "blend, last 40 races only": dict(window=40),
}
# Neural network variants (slower; run with --variants neural).
NEURAL: dict[str, dict] = {
    "neural network only, 8 hidden units, l2 3": dict(use_boosting=False, neural_weight=1.0),
    "neural network only, 32 hidden units, l2 0.3 (more complex)": dict(
        use_boosting=False, neural_weight=1.0, neural_params=dict(hidden=32, l2=0.3)),
    "published blend + neural network (one third)": dict(neural_weight=1 / 3),
}
ALL_VARIANTS = {**VARIANTS, **NEURAL}


def winner_log_loss(frame: pd.DataFrame, strengths: np.ndarray) -> pd.Series:
    """Per-race -log P(winner) under a softmax of the strengths."""
    data = pd.DataFrame({
        "race_id": frame["race_id"].to_numpy(),
        "strength": strengths,
        "won": pd.to_numeric(frame["finish_position"], errors="coerce").eq(1).to_numpy(),
    })
    data["shifted"] = data["strength"] - data.groupby("race_id")["strength"].transform("max")
    log_total = np.log(np.exp(data["shifted"]).groupby(data["race_id"]).transform("sum"))
    data["log_p"] = data["shifted"] - log_total
    winners = data[data["won"]]
    return -winners.set_index("race_id")["log_p"]


def race_model(features: pd.DataFrame, first_season: int, variants: dict[str, dict]) -> pd.DataFrame:
    order = race_order(features["race_id"])
    orders = sorted(order.unique())
    targets = [value for position, value in enumerate(orders)
               if value // 100 >= first_season and position >= MIN_TRAINING_RACES]
    rows = []
    for target in targets:
        test = features[order.eq(target)]
        if not pd.to_numeric(test["finish_position"], errors="coerce").eq(1).any():
            continue
        for name, settings in variants.items():
            settings = dict(settings)
            window = settings.pop("window", None)
            earlier = order.lt(target)
            if window is not None:
                kept = [value for value in orders if value < target][-window:]
                earlier = order.isin(kept)
            train = features[earlier]
            model = RaceOrderModel(**settings).fit(train)
            inside = winner_log_loss(train, model.strengths(train))
            outside = winner_log_loss(test, model.strengths(test))
            rows.append({
                "race_id": test["race_id"].iloc[0],
                "season": int(target // 100),
                "variant": name,
                "in_sample_log_loss": float(inside.mean()),
                "out_of_sample_log_loss": float(outside.iloc[0]),
            })
        print(test["race_id"].iloc[0], flush=True)
    return pd.DataFrame(rows)


def summarise_race_model(per_race: pd.DataFrame) -> pd.DataFrame:
    published = per_race[per_race["variant"].eq(PUBLISHED)].set_index("race_id")["out_of_sample_log_loss"]
    table = []
    for name in [name for name in ALL_VARIANTS if name in set(per_race["variant"])]:
        own = per_race[per_race["variant"].eq(name)].set_index("race_id")
        versus = paired_bootstrap(own["out_of_sample_log_loss"].to_numpy(),
                                  published.loc[own.index].to_numpy())
        table.append({
            "variant": name,
            "races": len(own),
            "in_sample_log_loss": own["in_sample_log_loss"].mean(),
            "out_of_sample_log_loss": own["out_of_sample_log_loss"].mean(),
            "gap": own["out_of_sample_log_loss"].mean() - own["in_sample_log_loss"].mean(),
            "minus_published": versus["mean_difference"],
            "minus_published_ci95_low": versus["ci95_low"],
            "minus_published_ci95_high": versus["ci95_high"],
        })
    return pd.DataFrame(table)


def strategy_tuning(configs: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    """Re-choose the tuned settings with each season as the tuning set."""
    actual = drivers.set_index(["race_id", "driver"])[["actual_stops", "actual_first_stop"]]
    frame = configs.join(actual, on=["race_id", "driver"])
    frame["right"] = frame["sim_stops"].eq(frame["actual_stops"]).astype(float)
    frame["first_error"] = (frame["sim_first_stop"] - frame["actual_first_stop"]).abs()
    rows = []
    for season in sorted(frame["season"].unique()):
        tune = frame[frame["season"].eq(season)]
        # Same rule as validate_strategy.py: most stop counts right, ties by first-stop error.
        grid = (tune.groupby(["wear_scale", "stop_cost_s"])
                .agg(right=("right", "mean"), first_error=("first_error", "mean"))
                .sort_values(["right", "first_error"], ascending=[False, True]))
        scores = grid["right"]
        best = grid.index[0]
        held = frame[~frame["season"].eq(season)
                     & frame["wear_scale"].eq(best[0]) & frame["stop_cost_s"].eq(best[1])]
        untuned = frame[~frame["season"].eq(season) & frame["wear_scale"].eq(1.0) & frame["stop_cost_s"].eq(0.0)]
        rows.append({
            "tuning_season": int(season),
            "wear_scale": best[0],
            "stop_cost_s": best[1],
            "tuning_accuracy": float(scores.max()),
            "held_out_accuracy": float(held["right"].mean()),
            "held_out_untuned_accuracy": float(untuned["right"].mean()),
            "held_out_drivers": len(held),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--first-season", type=int, default=2021)
    parser.add_argument("--strategy", default="runs/strategy_validation")
    parser.add_argument("--out", default="runs/fit_diagnostics")
    parser.add_argument("--variants", choices=["standard", "neural", "none"], default="standard",
                        help="race-model variants to run now (results of other runs in --out are kept)")
    parser.add_argument("--only", nargs="+", default=None, help="run just these variant names")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.variants != "none":
        chosen = VARIANTS if args.variants == "standard" else NEURAL
        if args.only:
            chosen = {name: chosen[name] for name in args.only}
            chosen.setdefault(PUBLISHED, VARIANTS[PUBLISHED])
        features = build_order_features(pd.read_parquet(args.features))
        runs = race_model(features, args.first_season, chosen)
        tag = args.variants if not args.only else f"{args.variants}_" + "_".join(
            str(list(ALL_VARIANTS).index(name)) for name in args.only)
        runs.to_csv(out / f"race_model_races_{tag}.csv", index=False, float_format="%.4f")
    frames = [pd.read_csv(path) for path in sorted(out.glob("race_model_races_*.csv"))]
    per_race = pd.concat(frames).drop_duplicates(["race_id", "variant"]) if frames else pd.DataFrame()
    table = summarise_race_model(per_race) if not per_race.empty else pd.DataFrame()
    table.to_csv(out / "race_model.csv", index=False, float_format="%.4f")

    strategy_dir = Path(args.strategy)
    tuning = strategy_tuning(pd.read_csv(strategy_dir / "configurations.csv"),
                             pd.read_csv(strategy_dir / "drivers.csv"))
    tuning.to_csv(out / "strategy_tuning.csv", index=False, float_format="%.4f")
    summary = {
        "race_model": table.to_dict("records"),
        "strategy_tuning": tuning.to_dict("records"),
        "notes": "Race-model losses are raw softmax winner log loss before calibration; "
                 "minus_published < 0 means the variant beat the published settings out of sample.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(tuning.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

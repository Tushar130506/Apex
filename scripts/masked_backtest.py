#!/usr/bin/env python
"""Masked backtest: forecast each of the last 40 races with its practice and
qualifying-time columns blanked, as for a race after qualifying with only the
grid published. Compares the full model (blanks filled with the training
median) with a model trained without those columns. Run from the repo root.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from apex.features.form_features import ORDER_MODEL_COLUMNS, race_order
from apex.models.forecast import completed_orders
from apex.features.form_features import build_order_features
from apex.models.race_order import RaceOrderModel

MISSING = ["quali_gap_pct","quali_rank","best_lap_gap_pct","practice_gap_pct","practice_rank",
           "degradation_rel","team_quali_gap_pct_now","practice_wet_lap_fraction","prior_track_safety_car_lap_rate"]
table = pd.read_parquet("runs/walk_forward_championship/input_features.parquet")
feat = build_order_features(table)
feat["_o"] = race_order(feat["race_id"])
orders = completed_orders(feat)[-40:]
reduced = [c for c in ORDER_MODEL_COLUMNS if c not in MISSING]
rows = []
for T in orders:
    train = feat[feat["_o"] < T]
    target = feat[feat["_o"] == T].copy()
    winner = pd.to_numeric(target["finish_position"], errors="coerce").eq(1).to_numpy()
    if winner.sum() != 1: continue
    masked = target.copy(); masked[MISSING] = np.nan
    res = {"race": target["race_id"].iloc[0]}
    for name, cols, tgt in [("full_true", ORDER_MODEL_COLUMNS, target), ("full_masked", ORDER_MODEL_COLUMNS, masked), ("reduced", reduced, masked)]:
        m = RaceOrderModel(columns=list(cols)).fit(train)
        s = m.strengths(tgt); p = np.exp(s - s.max()); p /= p.sum()
        res[name+"_ll"] = -np.log(p[winner][0]); res[name+"_hit"] = int(np.argmax(p) == np.flatnonzero(winner)[0])
    rows.append(res); print(res, flush=True)
df = pd.DataFrame(rows)
print(df.mean(numeric_only=True))
d = df["reduced_ll"] - df["full_masked_ll"]
b = [d.sample(len(d), replace=True, random_state=i).mean() for i in range(2000)]
print("reduced - full_masked log loss:", d.mean(), np.percentile(b,[2.5,97.5]))
df.to_csv("runs/feature_tests/masked_weekend_inputs.csv", index=False)

"""Pace and wear of each tyre compound, measured from race laps.

``apex.features.race_pace`` measures one wear curve per race because Jolpica
lap times carry no compound. OpenF1 stints do (2023 on): each lap gets its
compound and the real age of its set (a used set starts above zero). Model,
fitted per race on clean laps with one intercept per driver::

    lap_time = driver_pace + progress * lap_no
               + offset[compound] + deg[compound] * tyre_age

with the MEDIUM offset fixed at 0. A compound needs MIN_COMPOUND_LAPS clean
laps from MIN_COMPOUND_DRIVERS drivers to be estimated; otherwise its laps
are left out of that race's fit.

What this cannot remove: teams choose compounds, so a compound run only by
fast cars or only in clean air looks better than it is; the driver
intercepts take out car pace but not those choices. Medians over many races
(``compound_table``) damp single-race noise, not that selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from apex.features.race_pace import _solve

DRY = ("SOFT", "MEDIUM", "HARD")
MIN_COMPOUND_LAPS = 40
MIN_COMPOUND_DRIVERS = 3
SHRINK_RACES = 2.0   # circuit median weight n / (n + SHRINK_RACES) against the all-circuit median


def add_compounds(cleaned: pd.DataFrame, stint_table: pd.DataFrame) -> pd.DataFrame:
    """Compound and real tyre age for each lap of ``clean_race_laps`` output.

    Laps outside every OpenF1 stint of their driver get no compound and are
    marked invalid, and so are all laps of a driver whose pit stops in the
    timing data do not each have an OpenF1 stint starting within a lap (the
    two sources disagree on when the tyres changed; Miami 2025 has several).
    ``tyre_age`` is replaced by the set's real age.
    """
    frame = cleaned.copy()
    frame["compound"] = pd.NA
    frame["set_age"] = np.nan
    for driver, rows in frame.groupby("driver").groups.items():
        own = stint_table[stint_table["driver"].eq(driver)].dropna(subset=["lap_start"])
        lap_no = frame.loc[rows, "lap_no"].to_numpy()
        for stint in own.itertuples():
            end = stint.lap_end if pd.notna(stint.lap_end) else np.inf
            inside = (lap_no >= stint.lap_start) & (lap_no <= end)
            if not inside.any():
                continue
            index = rows[inside]
            start_age = stint.tyre_age_at_start if pd.notna(stint.tyre_age_at_start) else 0
            frame.loc[index, "compound"] = str(stint.compound)
            frame.loc[index, "set_age"] = start_age + lap_no[inside] - stint.lap_start
    frame["tyre_age"] = frame["set_age"]
    frame["stints_agree"] = True
    for driver, rows in frame.groupby("driver").groups.items():
        out_laps = sorted(frame.loc[rows].groupby("stint_id")["lap_no"].min())[1:]
        own = stint_table[stint_table["driver"].eq(driver)].dropna(subset=["lap_start"])
        starts = sorted(int(start) for start in own["lap_start"])[1:]
        # Every pit stop in the timing data needs an OpenF1 stint starting within a lap of it.
        if any(min((abs(start - lap) for start in starts), default=99) > 1 for lap in out_laps):
            frame.loc[rows, "stints_agree"] = False
    frame["valid"] = (frame["valid"] & frame["compound"].isin(DRY) & frame["set_age"].notna()
                      & frame["stints_agree"])
    return frame


def fit_compound_pace(laps: pd.DataFrame) -> dict:
    """Per-race compound offsets (s, against MEDIUM) and wear (s per lap of age).

    Raises ValueError when MEDIUM, the reference, is not estimable.
    """
    clean = laps[laps["valid"]].copy()
    counts = clean.groupby("compound").agg(laps=("lap_no", "size"), drivers=("driver", "nunique"))
    usable = [c for c in DRY if c in counts.index
              and counts.loc[c, "laps"] >= MIN_COMPOUND_LAPS and counts.loc[c, "drivers"] >= MIN_COMPOUND_DRIVERS]
    if "MEDIUM" not in usable or len(usable) < 2:
        raise ValueError(f"compounds with enough laps: {usable}; need MEDIUM and one other")
    clean = clean[clean["compound"].isin(usable)]
    drivers = sorted(clean["driver"].unique())
    columns = [(clean["driver"].to_numpy() == driver).astype(float) for driver in drivers]
    names = list(drivers)
    columns.append(clean["lap_no"].to_numpy(float))
    names.append("progress")
    age = clean["tyre_age"].to_numpy(float)
    for compound in usable:
        mask = (clean["compound"].to_numpy() == compound).astype(float)
        if compound != "MEDIUM":
            columns.append(mask)
            names.append(f"offset_{compound}")
        columns.append(mask * age)
        names.append(f"deg_{compound}")
    beta = _solve(np.column_stack(columns), clean["lap_time_s"].to_numpy(float))
    coef = dict(zip(names, beta))
    first_stops = laps[laps["stint_id"].eq(1)].groupby("driver")["lap_no"].min() if "stint_id" in laps else pd.Series()
    result = {"clean_laps": int(len(clean)), "progress_s_per_lap": float(coef["progress"]),
              # Spread of first-stop laps: small when the field stops together (e.g. under a safety
              # car), which leaves progress and wear poorly separated in that race.
              "first_stop_iqr_laps": float(first_stops.quantile(0.75) - first_stops.quantile(0.25))
              if len(first_stops) >= 4 else float("nan"),
              "drivers_dropped_stint_mismatch": int((~laps.drop_duplicates("driver")["stints_agree"]).sum())
              if "stints_agree" in laps else 0}
    for compound in DRY:
        result[f"laps_{compound}"] = int(counts.loc[compound, "laps"]) if compound in counts.index else 0
        result[f"offset_{compound}"] = 0.0 if compound == "MEDIUM" else coef.get(f"offset_{compound}", np.nan)
        result[f"deg_{compound}"] = coef.get(f"deg_{compound}", np.nan)
    return result


def compound_table(rows: pd.DataFrame, circuit: str | None = None) -> dict[str, float]:
    """Offsets and wear differences against MEDIUM, from earlier races.

    Medians over all races, moved towards the circuit's own median by
    n / (n + SHRINK_RACES) when the circuit has n measured races. Wear is
    returned as a difference to MEDIUM (``deg_diff_SOFT``), which is more
    stable across circuits than the level.
    """
    frame = rows.copy()
    for compound in ("SOFT", "HARD"):
        frame[f"deg_diff_{compound}"] = frame[f"deg_{compound}"] - frame["deg_MEDIUM"]
    keys = ["offset_SOFT", "offset_HARD", "deg_diff_SOFT", "deg_diff_HARD"]
    out = {}
    for key in keys:
        values = frame[key].dropna()
        if values.empty:
            out[key] = np.nan
            continue
        overall = float(values.median())
        if circuit is not None:
            own = frame.loc[frame["circuit"].eq(circuit), key].dropna()
            if not own.empty:
                weight = len(own) / (len(own) + SHRINK_RACES)
                overall = (1 - weight) * overall + weight * float(own.median())
        out[key] = overall
    out["races"] = int(len(frame))
    return out


__all__ = ["add_compounds", "fit_compound_pace", "compound_table"]

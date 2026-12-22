"""Long-run pace in practice: who is quick on a race-like run, not over one lap.

One feature, ``long_run_gap_pct``, fixed before any score was looked at
(docs/plans/2026-12-22-laptop-lapdata-benchmarks.md, task 5): a driver's
median corrected lap time over the dry practice stints with at least
``MIN_STINT_LAPS`` clean laps, as a percentage gap to the best driver of the
same weekend, capped at ``GAP_CAP_PCT`` like the other gaps.

The choices behind it:

* Clean lap: ``valid`` in the lap contract (timed, no in- or out-lap, no safety
  car or red flag) and no slower than ``SLOW_LAP_RATIO`` times the stint's own
  fastest lap. The fastest lap, not the median, is the reference because in a
  push-and-cool stint most laps are slow and the median would keep them. The
  five laps are counted after this filter, so such stints drop out.
* Fuel: practice fuel loads are not public, and the contract's ``fuel_kg`` (a
  linear burn over the session) means nothing in practice. Only the burn
  *within* a stint is corrected, back to the stint's first lap. The load a
  team starts a run with stays in the number and cannot be removed.
* Compound: each lap loses its compound's measured offset against MEDIUM
  (``runs/compound_pace/races.csv``), the median over races strictly before the
  target race. With fewer than ``MIN_OFFSET_RACES`` such races, or when no
  table is given, there is no correction. Offsets come from race laps.
* Not corrected: tyre age, traffic, engine modes and the track getting faster
  between sessions.

A driver without a long run has no row, and the model sees a missing value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from apex.features.form_features import GAP_CAP_PCT, race_order
from apex.features.winner_features import add_session_identity
from apex.ingestion.fastf1_loader import START_FUEL_KG

LONG_RUN_COLUMNS = ["long_run_gap_pct"]
PRACTICE = ("Practice 1", "Practice 2", "Practice 3")
DRY = ("SOFT", "MEDIUM", "HARD")
MIN_STINT_LAPS = 5
SLOW_LAP_RATIO = 1.07
FUEL_S_PER_KG = 0.032            # as in build_pre_race_features
REFERENCE_RACE_LAPS = 60         # a typical race distance, for the burn per lap
FUEL_GAIN_S_PER_LAP = FUEL_S_PER_KG * START_FUEL_KG / REFERENCE_RACE_LAPS
MIN_OFFSET_RACES = 5
_OUTPUT = ["race_id", "driver", "long_run_gap_pct", "long_run_laps"]


def compound_offsets_before(race_id: str, measured: pd.DataFrame | None) -> dict[str, float]:
    """Seconds per lap against MEDIUM, from races strictly before ``race_id``."""
    offsets = dict.fromkeys(DRY, 0.0)
    if measured is None or measured.empty:
        return offsets
    target = race_order(pd.Series([race_id])).iloc[0]
    earlier = measured[race_order(measured["race_id"]).lt(target)]
    for compound in ("SOFT", "HARD"):
        values = pd.to_numeric(earlier[f"offset_{compound}"], errors="coerce").dropna()
        if len(values) >= MIN_OFFSET_RACES:
            offsets[compound] = float(values.median())
    return offsets


def long_run_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Clean laps of the dry practice stints long enough to count, with ``stint_lap`` (0 = first lap)."""
    data = add_session_identity(laps)
    data = data[data["session_type"].isin(PRACTICE)].copy()
    stint = ["session_id", "driver", "stint_id"]
    data["stint_lap"] = data["lap_no"] - data.groupby(stint)["lap_no"].transform("min")
    clean = data[
        data["valid"].fillna(False).astype(bool)
        & ~data["is_pit_lap"].fillna(False).astype(bool)
        & data["compound"].isin(DRY)
        & data["lap_time_s"].gt(0)
    ]
    fastest = clean.groupby(stint)["lap_time_s"].transform("min")
    clean = clean[clean["lap_time_s"].le(SLOW_LAP_RATIO * fastest)]
    return clean[clean.groupby(stint)["lap_no"].transform("size").ge(MIN_STINT_LAPS)]


def long_run_pace(laps: pd.DataFrame, compound_races: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per race and driver with a long run: race_id, driver, long_run_gap_pct, long_run_laps.

    ``laps`` is a lap-contract table; sessions other than practice are ignored.
    ``compound_races`` is ``runs/compound_pace/races.csv``, for the compound correction.
    """
    if laps.empty:
        return pd.DataFrame(columns=_OUTPUT)
    clean = long_run_laps(laps)
    if clean.empty:
        return pd.DataFrame(columns=_OUTPUT)
    offsets = {race: compound_offsets_before(race, compound_races) for race in clean["race_id"].unique()}
    offset = np.array([offsets[race][compound] for race, compound in zip(clean["race_id"], clean["compound"])])
    clean = clean.assign(corrected_s=clean["lap_time_s"] + FUEL_GAIN_S_PER_LAP * clean["stint_lap"] - offset)
    result = clean.groupby(["race_id", "driver"], as_index=False).agg(
        pace_s=("corrected_s", "median"), long_run_laps=("corrected_s", "size")
    )
    best = result.groupby("race_id")["pace_s"].transform("min")
    result["long_run_gap_pct"] = ((result["pace_s"] / best - 1.0) * 100.0).clip(upper=GAP_CAP_PCT)
    order = race_order(result["race_id"])
    return result.assign(_order=order).sort_values(["_order", "driver"])[_OUTPUT].reset_index(drop=True)


def add_long_run_pace(features: pd.DataFrame, long_runs: pd.DataFrame) -> pd.DataFrame:
    """Join :data:`LONG_RUN_COLUMNS` by race and driver. No long run, or no lap data, stays NaN."""
    return features.drop(columns=LONG_RUN_COLUMNS, errors="ignore").merge(
        long_runs[["race_id", "driver", *LONG_RUN_COLUMNS]],
        on=["race_id", "driver"], how="left", validate="one_to_one",
    ).set_axis(features.index)


__all__ = ["LONG_RUN_COLUMNS", "add_long_run_pace", "compound_offsets_before", "long_run_laps", "long_run_pace"]

"""Lap-by-lap safety-car hazard estimates from prior races."""
from __future__ import annotations

import numpy as np
import pandas as pd


PRIOR_SESSIONS = 10.0   # how many sessions' worth of weight the base rate gets


def historical_lap_hazard(
    laps: pd.DataFrame,
    *,
    track: str | None = None,
    prior_only_before: int | None = None,
    prior_sessions: float = PRIOR_SESSIONS,
) -> dict[int, float]:
    """Estimate P(safety car starts on this lap) for each lap number.

    Each lap's rate is shrunk towards the base rate of all laps together,
    ``(starts + k * base) / (sessions + k)`` with ``k = prior_sessions``, so
    a lap seen in few sessions is not pulled towards 50%.
    """
    required = {"lap_no", "track_status", "session_id"}
    missing = required - set(laps.columns)
    if missing:
        raise ValueError(f"laps missing columns: {sorted(missing)}")
    frame = laps.copy()
    if track is not None and "track" in frame:
        frame = frame[frame["track"].eq(track)]
    if prior_only_before is not None and "season" in frame:
        frame = frame[frame["season"].lt(prior_only_before)]
    if frame.empty:
        return {}
    frame["sc"] = frame["track_status"].astype(str).str.contains(r"[46]")
    session_laps = (
        frame.groupby(["session_id", "lap_no"], as_index=False)["sc"].any()
    )
    session_laps = session_laps.sort_values(["session_id", "lap_no"])
    session_laps["previous_sc"] = session_laps.groupby("session_id")["sc"].shift(
        fill_value=False
    )
    session_laps["sc_start"] = session_laps["sc"] & ~session_laps["previous_sc"]
    base = float(session_laps["sc_start"].mean())
    rates: dict[int, float] = {}
    for lap, group in session_laps.groupby("lap_no"):
        starts = int(group["sc_start"].sum())
        sessions = int(group["session_id"].nunique())
        rates[int(lap)] = (starts + prior_sessions * base) / (sessions + prior_sessions)
    return rates


def sample_safety_car_starts(
    rng: np.random.Generator,
    laps_remaining: int,
    hazard_by_lap: dict[int, float],
    samples: int,
    first_lap: int = 1,
) -> np.ndarray:
    """Sample an absolute first SC-start lap, or -1 when none occurs."""
    if laps_remaining < 1 or samples < 1 or first_lap < 1:
        raise ValueError("laps_remaining and samples must be positive")
    starts = np.full(samples, -1, dtype=int)
    for offset in range(laps_remaining):
        lap = first_lap + offset
        probability = float(np.clip(hazard_by_lap.get(lap, 0.02), 0.0, 1.0))
        active = starts < 0
        occurred = active & (rng.random(samples) < probability)
        starts[occurred] = lap
    return starts

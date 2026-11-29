"""Check the strategy simulator against what teams actually did.

For each dry race the simulator is set up from earlier races only (the
circuit's measured tyre wear and race progress, the pit-lane time), starts
each driver on the tyre they actually started on, and picks the plan with the
lowest expected race time. That plan is compared with the driver's real one:
number of stops, lap of the first stop and the compounds. Simple baselines
(always one stop; repeat what was done at this circuit the year before) show
whether the simulator knows more than a rule of thumb.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apex.strategy.pace_model import DRY, ParametricPace
from apex.strategy.race_simulator import Assumptions, RaceState, Strategy, candidates, draw, simulate

FUEL_KG_PER_LAP = 1.6
DEFAULT_PIT_LOSS_S = 22.0
RED_FLAG_PIT_S = 60.0


def match_sessions(schedule: list[dict], sessions: pd.DataFrame, max_days: float = 2.0) -> dict[str, int]:
    """Jolpica race id -> OpenF1 session key, nearest race session in time.

    Jolpica gives the local race date with the UTC start time (Las Vegas is a
    day out), so the nearest session within ``max_days`` is taken.
    """
    found = {}
    if sessions.empty:
        return found
    starts = pd.to_datetime(sessions["date_start"], utc=True)
    for race in schedule:
        when = pd.Timestamp(f"{race['date']}T{race.get('time', '12:00:00Z').rstrip('Z')}", tz="UTC")
        gap = (starts - when).abs().dt.total_seconds()
        best = gap.idxmin()
        if gap[best] <= max_days * 86400:
            found[f"{race['season']}_{race['round']}"] = int(sessions.loc[best, "session_key"])
    return found


@dataclass(frozen=True)
class ActualPlan:
    driver: str
    start_compound: str
    start_tyre_age: int
    stops: tuple[tuple[int, str], ...]   # (in-lap, compound fitted)

    @property
    def n_stops(self) -> int:
        return len(self.stops)

    @property
    def first_stop(self) -> int | None:
        return self.stops[0][0] if self.stops else None


def actual_plans(stint_table: pd.DataFrame, pit_stops: pd.DataFrame, finishers: list[str]) -> list[ActualPlan]:
    """Each finisher's real plan, from OpenF1 stints and Jolpica pit laps.

    Drivers with a wet or unknown tyre, a red-flag pit entry, or stints that
    do not line up with their pit stops are left out.
    """
    plans = []
    red_flag = set(pit_stops.loc[pit_stops["pit_lane_s"].gt(RED_FLAG_PIT_S), "driver"])
    for driver in finishers:
        own = stint_table[stint_table["driver"].eq(driver)].sort_values("stint")
        if own.empty or driver in red_flag or not own["compound"].isin(DRY).all():
            continue
        pits = sorted(pit_stops.loc[pit_stops["driver"].eq(driver), "lap_no"].astype(int))
        # A stint change without a stop (OpenF1 sometimes splits a stint) is merged.
        compounds = [own["compound"].iloc[0]]
        changes = []
        for _, row in own.iloc[1:].iterrows():
            changes.append((int(row["lap_start"]) - 1, row["compound"]))
        if len(changes) != len(pits):
            continue
        stops = tuple((lap, compound) for lap, (_, compound) in zip(pits, changes))
        if any(abs(lap - change) > 1 for lap, (change, _) in zip(pits, changes)):
            continue
        plans.append(ActualPlan(
            driver=driver,
            start_compound=compounds[0],
            start_tyre_age=int(own["tyre_age_at_start"].iloc[0] or 0),
            stops=stops,
        ))
    return plans


def pit_loss_estimate(pit_stops: pd.DataFrame) -> float:
    """Median pit-lane time of normal stops (red-flag waits left out)."""
    times = pd.to_numeric(pit_stops["pit_lane_s"], errors="coerce")
    times = times[times.between(10.0, RED_FLAG_PIT_S)]
    return float(times.median()) if not times.empty else DEFAULT_PIT_LOSS_S


def best_plan(
    pace: ParametricPace,
    total_laps: int,
    start_compound: str,
    start_tyre_age: int,
    assumptions: Assumptions,
    *,
    base_pace: float = 90.0,
    n: int = 400,
    seed: int = 0,
    step: int = 2,
    max_stops: int = 3,
    extra: list[Strategy] = (),
) -> tuple[Strategy, dict[Strategy, float]]:
    """Lowest expected race time from lap 1, and the mean time of every plan tried."""
    state = RaceState(1, total_laps, start_compound, start_tyre_age, FUEL_KG_PER_LAP * total_laps, base_pace)
    options = candidates(state, assumptions, step=step, max_stops=min(max_stops, 2))
    if max_stops >= 3:
        options += three_stop_candidates(state, assumptions, step=max(step, 4))
    options += [plan for plan in extra if plan not in options]
    draws = draw(n, state, assumptions, seed)
    means = {plan: float(simulate(plan, state, pace, assumptions, draws).mean()) for plan in options}
    return min(means, key=means.get), means


def three_stop_candidates(state: RaceState, assumptions: Assumptions, step: int = 4, min_gap: int = 8) -> list[Strategy]:
    """Three-stop plans on a coarser lap grid (the full grid is too large)."""
    from itertools import product

    from apex.strategy.race_simulator import is_legal

    grid = range(state.lap + step, state.total_laps - 3, step)
    out = []
    for first, second, third in product(grid, repeat=3):
        if not (second - first >= min_gap and third - second >= min_gap and state.total_laps - third >= 5):
            continue
        for compounds in product(DRY, repeat=3):
            plan = Strategy(tuple(zip((first, second, third), compounds)))
            if is_legal(plan, state, assumptions):
                out.append(plan)
    return out


def as_strategy(plan: ActualPlan) -> Strategy:
    return Strategy(tuple(plan.stops))


__all__ = [
    "ActualPlan",
    "actual_plans",
    "as_strategy",
    "best_plan",
    "match_sessions",
    "pit_loss_estimate",
    "three_stop_candidates",
]

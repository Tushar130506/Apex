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


def _age(value) -> float:
    return float(value) if pd.notna(value) else 0.0


def tyre_changes(own_stints: pd.DataFrame, pit_laps: list[int] = ()) -> list[tuple[int, str]]:
    """(in-lap, compound fitted) for every new set of tyres in one driver's stints.

    OpenF1 also starts a stint when a car passes through the pit lane on the
    same tyres (Canada 2025 finished behind the safety car through the pit
    lane). A stint on the same compound whose tyre age carries on from the
    previous one is the same set and is merged, unless the age drops back and
    the car pitted on that lap: then it is a new set of the same compound
    (Albon, Baku 2025, after a one-lap first stint).
    """
    rows = own_stints.sort_values("stint").to_dict("records")
    changes = []
    age = _age(rows[0]["tyre_age_at_start"])
    previous = rows[0]
    for row in rows[1:]:
        if pd.isna(row["lap_start"]):
            raise ValueError(f"stint without a first lap: {row}")
        in_lap = int(row["lap_start"]) - 1
        laps_run = previous["lap_end"] - previous["lap_start"] + 1 if pd.notna(previous["lap_end"]) else np.nan
        carried = age + laps_run
        start_age = _age(row["tyre_age_at_start"])
        pitted = any(abs(pit - in_lap) <= 1 for pit in pit_laps)
        same_set = (
            row["compound"] == previous["compound"] and pd.notna(carried) and abs(start_age - carried) <= 1
            and not (pitted and start_age < carried)
        )
        if same_set:
            age = carried
        else:
            changes.append((in_lap, str(row["compound"])))
            age = start_age
        previous = row
    return changes


def actual_plans(stint_table: pd.DataFrame, pit_stops: pd.DataFrame, finishers: list[str]) -> list[ActualPlan]:
    """Each finisher's real plan, from OpenF1 stints and Jolpica pit laps.

    Every tyre change must match a pit entry within a lap; pit entries without
    a tyre change (drive-through penalties, passes through the pit lane) are
    not stops. Drivers with a wet or unknown tyre, a red-flag pit entry, a
    stint without a first lap, or a tyre change without a pit entry are left
    out.
    """
    plans = []
    red_flag = set(pit_stops.loc[pit_stops["pit_lane_s"].gt(RED_FLAG_PIT_S), "driver"])
    for driver in finishers:
        own = stint_table[stint_table["driver"].eq(driver)].sort_values("stint")
        if own.empty or driver in red_flag or not own["compound"].isin(DRY).all():
            continue
        pits = sorted(pit_stops.loc[pit_stops["driver"].eq(driver), "lap_no"].astype(int))
        try:
            changes = tyre_changes(own, pits)
        except ValueError:
            continue
        stops = []
        for lap, compound in changes:
            matched = [pit for pit in pits if abs(pit - lap) <= 1]
            if not matched:
                break
            stops.append((matched[0], compound))
            pits.remove(matched[0])
        if len(stops) != len(changes):
            continue
        plans.append(ActualPlan(
            driver=driver,
            start_compound=str(own["compound"].iloc[0]),
            start_tyre_age=int(_age(own["tyre_age_at_start"].iloc[0])),
            stops=tuple(stops),
        ))
    return plans


def red_flag_race(pit_stops: pd.DataFrame, min_cars: int = 5) -> bool:
    """Whether the race was stopped: several cars with a pit-lane time over a minute.

    One long pit-lane time on its own is a repair or a retirement, not a
    stoppage; that driver alone is left out by :func:`actual_plans`.
    """
    long = pit_stops.loc[pd.to_numeric(pit_stops["pit_lane_s"], errors="coerce").gt(RED_FLAG_PIT_S), "driver"]
    return long.nunique() >= min_cars


def pit_loss_estimate(pit_stops: pd.DataFrame) -> float:
    """Median pit-lane time of normal stops (red-flag waits left out)."""
    times = pd.to_numeric(pit_stops["pit_lane_s"], errors="coerce")
    times = times[times.between(10.0, RED_FLAG_PIT_S)]
    return float(times.median()) if not times.empty else DEFAULT_PIT_LOSS_S


def race_setup(
    measured: pd.DataFrame,
    compounds: pd.DataFrame | None,
    target_order: int,
    circuit: str,
    pits_of,
) -> tuple[ParametricPace, float, pd.DataFrame]:
    """Pace model and pit loss for one race, from earlier races only.

    ``measured`` is ``runs/race_pace/races.csv`` and ``compounds``
    ``runs/compound_pace/races.csv`` (or None for the generic compounds), both
    with an ``_order`` column (:func:`apex.features.form_features.race_order`).
    The circuit's wear and race progress come from rows before the target,
    the compound offsets from all earlier races, and the pit loss is the median
    pit-lane time at the circuit in earlier races (``pits_of(race_id)`` gives a
    race's pit stops, or None). Returns the pace model, the pit loss and the
    earlier races at the circuit, oldest first.
    """
    from apex.features.compound_pace import compound_table
    from apex.features.race_pace import circuit_table

    earlier = measured[measured["_order"].lt(target_order)]
    table = circuit_table(earlier).set_index("circuit")
    if circuit in table.index:
        row = table.loc[circuit]
        pace = ParametricPace.from_race_pace(
            float(row["progress_s_per_lap"]), float(row["deg_s_per_lap"]), float(row["deg_quad_s_per_lap2"]),
            provenance=f"race_pace:{circuit}:{int(row['races'])}races_before",
        )
    else:
        pace = ParametricPace()
    if compounds is not None:
        earlier_compounds = compounds[compounds["_order"].lt(target_order)]
        if not earlier_compounds.empty:
            found = compound_table(earlier_compounds, circuit)
            pace = pace.with_compounds(
                {"SOFT": found["offset_SOFT"], "HARD": found["offset_HARD"]},
                {"SOFT": found["deg_diff_SOFT"], "HARD": found["deg_diff_HARD"]},
                provenance=f"{pace.fit_provenance}+compounds:{found['races']}races_before",
            )
    same_circuit = earlier[earlier["circuit"].eq(circuit)].sort_values("_order")
    pit_frames = [frame for frame in (pits_of(rid) for rid in same_circuit["race_id"]) if frame is not None]
    pit_loss = pit_loss_estimate(pd.concat(pit_frames) if pit_frames else pd.DataFrame({"pit_lane_s": []}))
    return pace, pit_loss, same_circuit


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
    from apex.strategy.race_simulator import is_legal

    try:
        options = [plan for plan in candidates(state, assumptions, step=step, max_stops=min(max_stops, 2),
                                               add_stops_for_limit=False)
                   if is_legal(plan, state, assumptions)]
    except ValueError:   # a stint limit no one- or two-stop plan meets
        options = []
    if max_stops >= 3:
        options += three_stop_candidates(state, assumptions, step=max(step, 4))
    options += [plan for plan in extra if plan not in options and is_legal(plan, state, assumptions)]
    if not options:
        raise ValueError("no legal plan with up to three stops")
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
    "tyre_changes",
    "actual_plans",
    "as_strategy",
    "best_plan",
    "match_sessions",
    "pit_loss_estimate",
    "race_setup",
    "red_flag_race",
    "three_stop_candidates",
]

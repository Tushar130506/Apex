"""Transparent Monte-Carlo strategy simulator. Explicit assumptions, common random numbers, no LLM calls."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from itertools import product
import numpy as np
import pandas as pd

from apex.strategy.pace_model import DRY, ParametricPace
from apex.models.safety_hazard import sample_safety_car_starts


MAX_STOPS = 6   # most stops a simulated plan may make


@dataclass(frozen=True)
class RaceState:
    lap: int                 # lap about to be driven (1-based)
    total_laps: int
    compound: str
    tyre_age: int
    fuel_kg: float
    base_pace: float         # session base pace (s), see ParametricPace.estimate_base
    available_compounds: tuple = DRY
    compounds_used: tuple = ()   # dry compounds already run earlier in the race
    # Safety car or VSC out now: this lap and the next ``neutralised_laps - 1``
    # are run slow and a stop on them costs ``sc_pit_loss_factor`` of the pit loss.
    neutralised_laps: int = 0

    def __post_init__(self):
        if self.total_laps < 1 or not 1 <= self.lap <= self.total_laps:
            raise ValueError(f"lap must be between 1 and total_laps ({self.total_laps}), got {self.lap}")
        if self.tyre_age < 0 or self.fuel_kg < 0 or self.neutralised_laps < 0:
            raise ValueError("tyre_age, fuel_kg and neutralised_laps must be non-negative")
        compound = str(self.compound).strip().upper()
        if compound not in DRY:
            raise ValueError(f"compound must be one of {DRY}; wet running is not modelled (got {self.compound!r})")
        object.__setattr__(self, "compound", compound)
        object.__setattr__(self, "available_compounds", tuple(str(c).strip().upper() for c in self.available_compounds))
        object.__setattr__(self, "compounds_used", tuple(str(c).strip().upper() for c in self.compounds_used))


@dataclass(frozen=True)
class Assumptions:
    pit_loss_mean: float = 22.0
    pit_loss_sd: float = 1.2
    lap_noise_sd: float = 0.25
    deg_mult_sigma: float = 0.25      # lognormal sigma on tyre degradation rate (per stint)
    sc_prob_per_race_remaining: float = 0.25   # chance of one safety car in remaining laps
    sc_laps: int = 4
    sc_slowdown: float = 1.35
    sc_pit_loss_factor: float = 0.45
    deg_mult_scale: float = 1.0       # sensitivity knob
    require_two_compounds: bool = True
    sc_hazard_by_lap: tuple[tuple[int, float], ...] = ()
    # Time lost per stop beyond the pit lane: rejoining in traffic and
    # re-passing cars. 0 keeps the plain pit-loss model.
    stop_cost_s: float = 0.0
    # Most laps one set of tyres may run, counting laps it already has (Pirelli
    # stint limits, e.g. Qatar: 25 laps in 2025, 27 in 2026). None: no limit.
    max_stint_laps: int | None = None


@dataclass(frozen=True)
class Strategy:
    stops: tuple = ()        # ((pit_at_end_of_lap, compound_after), ...)

    def label(self, state: RaceState) -> str:
        if not self.stops:
            return "No stop"
        return " / ".join(f"Pit L{l} -> {c[:1]}" for l, c in self.stops)


def is_legal(s: Strategy, st: RaceState, a: Assumptions) -> bool:
    laps = [l for l, _ in s.stops]
    if laps != sorted(set(laps)) or any(not st.lap <= l < st.total_laps for l in laps):
        return False
    if a.require_two_compounds and len({st.compound, *st.compounds_used, *[c for _, c in s.stops]} & set(DRY)) < 2:
        return False
    if a.max_stint_laps is not None:
        first, *rest = stint_lengths(s, st)
        # Recovery rule: a set that would pass the limit whatever happens is
        # legal only if it comes off at the end of this lap (the in-lap may
        # take it one lap over); later sets must stay within the limit.
        first_ok = first <= a.max_stint_laps or (s.stops and s.stops[0][0] == st.lap)
        if not first_ok or any(length > a.max_stint_laps for length in rest):
            return False
    return all(c in st.available_compounds for _, c in s.stops)


def stint_lengths(s: Strategy, st: RaceState) -> list[int]:
    """Laps each set of tyres will have run at the end of its stint.

    The set on the car counts the laps it already has; a stop at the end of
    lap L fits a new set that runs from lap L + 1.
    """
    ends = [l for l, _ in s.stops] + [st.total_laps]
    starts = [st.lap - 1] + [l for l, _ in s.stops]
    lengths = [end - start for start, end in zip(starts, ends)]
    lengths[0] += st.tyre_age
    return lengths


MAX_SEARCH_STOPS = 3   # largest stop count the full grid search will enumerate


def stops_needed(st: RaceState, a: Assumptions) -> int:
    """Fewest stops that can keep every set within the stint limit (0 without one).

    The set on the car can run until it reaches the limit; one already at or
    past it covers this lap only (it comes off at the end of it, see
    :func:`is_legal`).
    """
    if a.max_stint_laps is None:
        return 0
    laps = st.total_laps - st.lap + 1
    first = max(a.max_stint_laps - st.tyre_age, 1)
    if laps <= first:
        return 0
    return -(-(laps - first) // a.max_stint_laps)


def candidates(st: RaceState, a: Assumptions = Assumptions(), step: int = 3, max_stops: int = 2,
               add_stops_for_limit: bool = True) -> list[Strategy]:
    """Legal strategies from this lap on.

    Without a stint limit, when none is legal (the last lap, with the
    two-compound rule still unmet), staying out is the only thing left to do
    and is returned alone. With a stint limit the search adds the stops the
    limit needs (``add_stops_for_limit``) and raises ValueError rather than
    return an illegal plan when the lap grid has none, or when more than
    MAX_SEARCH_STOPS stops would be needed.

    A stint limit can pin a later stop to one exact lap (pit now on lap 7 of
    57 with a 25-lap limit and the next stop must be lap 32), which a coarse
    grid may skip (and a 1-stop plan may exist only off the grid, leaving
    2-stop plans alone). So, with a limit, the laps the limit can pin a stop
    to are tried as well, and a plan using them is added only where the grid
    left a gap: a stop count with no plan, or a grid lap no plan stops first
    at. Every other plan is the grid's, as before.
    """
    grid = list(range(st.lap, st.total_laps, step))
    out = []
    if add_stops_for_limit and a.max_stint_laps is not None:
        needed = stops_needed(st, a)
        if needed > MAX_SEARCH_STOPS:
            raise ValueError(f"a {a.max_stint_laps}-lap stint limit needs {needed} stops; "
                             f"at most {MAX_SEARCH_STOPS} are searched")
        max_stops = max(max_stops, needed)
    for n in range(0, max_stops + 1):
        out += _legal_plans(st, a, [grid] * n)
    if a.max_stint_laps is not None and step > 1:
        out += _fill_grid_gaps(st, a, grid, out, max_stops)
    if not out and a.max_stint_laps is not None:
        raise ValueError(f"no plan on a {step}-lap grid keeps every set within {a.max_stint_laps} laps")
    return out or [Strategy()]


def _legal_plans(st: RaceState, a: Assumptions, lap_choices: list) -> list[Strategy]:
    """Legal plans whose i-th stop is on one of ``lap_choices[i]`` (stops in order, two stops 8+ laps apart)."""
    n, out = len(lap_choices), []
    for laps in product(*lap_choices):
        if list(laps) != sorted(set(laps)) or (n == 2 and laps[1] - laps[0] < 8):
            continue
        for comps in product(st.available_compounds, repeat=n):
            s = Strategy(tuple(zip(laps, comps)))
            if is_legal(s, st, a):
                out.append(s)
    return out


def _boundary_laps(st: RaceState, a: Assumptions) -> list[int]:
    """Laps a stint limit can pin a stop to: the last lap the set on the car may run, and
    the laps that leave exactly one, two or three full-length stints to the flag."""
    last = st.lap - 1 + a.max_stint_laps - st.tyre_age
    laps = {last} | {st.total_laps - j * a.max_stint_laps for j in range(1, MAX_SEARCH_STOPS + 1)}
    return sorted(lap for lap in laps if st.lap <= lap < st.total_laps)


def _fill_grid_gaps(st: RaceState, a: Assumptions, grid: list, found: list, max_stops: int) -> list[Strategy]:
    """Plans that use the limit's boundary laps, kept only where the grid left a gap.

    A plan is added if no plan in ``found`` has its number of stops, or if it
    stops first on a grid lap no plan in ``found`` stops first at.
    """
    fine = sorted(set(grid) | set(_boundary_laps(st, a)))
    if fine == grid:
        return []
    have = set(found)
    stop_counts = {len(plan.stops) for plan in found}
    first_laps = {plan.stops[0][0] for plan in found if plan.stops}
    on_grid = set(grid)
    out = []
    for n in range(1, max_stops + 1):
        for plan in _legal_plans(st, a, [fine] * n):
            first = plan.stops[0][0]
            if plan not in have and (n not in stop_counts or (first in on_grid and first not in first_laps)):
                out.append(plan)
    return out


def draw(n: int, st: RaceState, a: Assumptions, seed: int = 0) -> dict:
    """Shared random draws so strategy comparisons are paired (common random numbers)."""
    r = np.random.default_rng(seed)
    remaining = st.total_laps - st.lap + 1
    hazard = dict(a.sc_hazard_by_lap)
    if not hazard:
        if a.sc_prob_per_race_remaining <= 0:
            hazard = {lap: 0.0 for lap in range(st.lap, st.total_laps + 1)}
        else:
            per_lap = 1.0 - (1.0 - a.sc_prob_per_race_remaining) ** (1.0 / remaining)
            hazard = {
                lap: per_lap for lap in range(st.lap, st.total_laps + 1)
            }
    sc_start = sample_safety_car_starts(
        r, remaining, hazard, n, first_lap=st.lap
    )
    deg_mult = np.exp(r.normal(0, a.deg_mult_sigma, (n, 4))) * a.deg_mult_scale
    pit_loss = r.normal(a.pit_loss_mean, a.pit_loss_sd, (n, 3))
    noise = r.normal(0, a.lap_noise_sd, (n, remaining))
    # Room for up to MAX_STOPS stops. Drawn last so plans of three stops or
    # fewer see exactly the same numbers as before.
    extra = MAX_STOPS - 3
    deg_mult = np.hstack([deg_mult, np.exp(r.normal(0, a.deg_mult_sigma, (n, extra))) * a.deg_mult_scale])
    pit_loss = np.hstack([pit_loss, r.normal(a.pit_loss_mean, a.pit_loss_sd, (n, extra))])
    return dict(deg_mult=deg_mult, pit_loss=pit_loss, noise=noise,
                sc_start=np.where(sc_start >= 0, sc_start, -10**6))


def _under_sc(lap: int, st: RaceState, a: Assumptions, d: dict) -> np.ndarray:
    """Per draw: is this lap neutralised (a drawn safety car, or the one known to be out now)?"""
    drawn = (lap >= d["sc_start"]) & (lap < d["sc_start"] + a.sc_laps)
    return drawn | (lap < st.lap + st.neutralised_laps)


def _hazard_chance(st: RaceState, a: Assumptions) -> float:
    """Chance of at least one safety car in the remaining laps under a hazard table."""
    hazard = dict(a.sc_hazard_by_lap)
    survive = 1.0
    for lap in range(st.lap, st.total_laps + 1):
        survive *= 1.0 - float(np.clip(hazard.get(lap, 0.02), 0.0, 1.0))
    return 1.0 - survive


def simulate(s: Strategy, st: RaceState, pace: ParametricPace, a: Assumptions, d: dict) -> np.ndarray:
    n = d["deg_mult"].shape[0]
    if len(s.stops) > d["pit_loss"].shape[1]:
        raise ValueError(f"at most {d['pit_loss'].shape[1]} stops can be simulated, got {len(s.stops)}")
    total = np.zeros(n)
    comp, age, fuel, stint = st.compound, st.tyre_age, st.fuel_kg, 0
    stops = dict(s.stops)
    for i, lap in enumerate(range(st.lap, st.total_laps + 1)):
        t = st.base_pace + pace.rel(comp, age, fuel, d["deg_mult"][:, stint]) + d["noise"][:, i]
        under_sc = _under_sc(lap, st, a, d)
        t = np.where(under_sc, st.base_pace * a.sc_slowdown, t)
        if lap in stops:
            loss = d["pit_loss"][:, stint] * np.where(under_sc, a.sc_pit_loss_factor, 1.0)
            t = t + loss + a.stop_cost_s
            comp, age, stint = stops[lap], 0, stint + 1
        else:
            age += 1
        total += t
        fuel = max(0.0, fuel - pace.burn_kg_per_lap)
    return total


class _SharedStints:
    """:func:`simulate` for many plans of one race, driving each distinct stint once.

    Given the draws, a lap's time depends on the lap, the compound, the tyre
    age and which stint it is, not on the rest of the plan. Plans share most
    stints, so each stint's running total is kept and a plan is a sum of a few.
    """

    def __init__(self, st: RaceState, pace: ParametricPace, a: Assumptions, d: dict):
        self.st, self.pace, self.a, self.d = st, pace, a, d
        self.laps = range(st.lap, st.total_laps + 1)
        self.fuel = [st.fuel_kg]
        for _ in self.laps:
            self.fuel.append(max(0.0, self.fuel[-1] - pace.burn_kg_per_lap))
        self.under_sc = [_under_sc(lap, st, a, d) for lap in self.laps]
        self.runs: dict[tuple, np.ndarray] = {}

    def _run(self, stint: int, compound: str, first_lap: int, age: int) -> np.ndarray:
        """Total time from ``first_lap`` to the end of each later lap (laps x draws), without stops."""
        key = (stint, compound, first_lap)
        if key not in self.runs:
            st, d = self.st, self.d
            times = []
            for step, i in enumerate(range(first_lap - st.lap, len(self.laps))):
                t = st.base_pace + self.pace.rel(compound, age + step, self.fuel[i], d["deg_mult"][:, stint]) + d["noise"][:, i]
                times.append(np.where(self.under_sc[i], st.base_pace * self.a.sc_slowdown, t))
            self.runs[key] = np.cumsum(times, axis=0)
        return self.runs[key]

    def total(self, s: Strategy) -> np.ndarray:
        room = self.d["pit_loss"].shape[1]
        if len(s.stops) > room:
            raise ValueError(f"at most {room} stops can be simulated, got {len(s.stops)}")
        total = np.zeros(self.d["deg_mult"].shape[0])
        compound, age, first = self.st.compound, self.st.tyre_age, self.st.lap
        for stint, (lap, fitted) in enumerate(s.stops):
            factor = np.where(self.under_sc[lap - self.st.lap], self.a.sc_pit_loss_factor, 1.0)
            total += self._run(stint, compound, first, age)[lap - first] + self.d["pit_loss"][:, stint] * factor + self.a.stop_cost_s
            compound, age, first = fitted, 0, lap + 1
        return total + self._run(len(s.stops), compound, first, age)[-1]


def evaluate(st: RaceState, pace: ParametricPace, a: Assumptions = Assumptions(), n: int = 2000, seed: int = 0,
             strategies: list[Strategy] | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    strategies = strategies or candidates(st, a)
    d = draw(n, st, a, seed)
    shared = _SharedStints(st, pace, a, d)
    sims = {s.label(st): shared.total(s) for s in strategies}
    M = np.column_stack(list(sims.values()))
    best = M.argmin(axis=1)
    p10, p90 = np.quantile(M, [.1, .9], axis=0)
    rows = []
    for j, (lbl, v) in enumerate(sims.items()):
        tail = np.sort(v)[int(0.95 * n):]
        rows.append(dict(strategy=lbl, mean_s=v.mean(), p10_s=p10[j], p90_s=p90[j],
                         cvar95_s=tail.mean(), prob_best=float(np.mean(best == j)),
                         n_stops=len(strategies[j].stops), first_stop=strategies[j].stops[0][0] if strategies[j].stops else None))
    df = pd.DataFrame(rows).sort_values("mean_s").reset_index(drop=True)
    df["delta_vs_best_s"] = df["mean_s"] - df["mean_s"].iloc[0]
    return df, sims


def recommend(st: RaceState, pace: ParametricPace, a: Assumptions = Assumptions(), n: int = 2000, seed: int = 0,
              data_ok: bool = True, data_msg: str = "ok", ood_reasons: list[str] | None = None) -> dict:
    """Ranked, explained recommendation - or an explicit 'insufficient confidence' fallback."""
    if not data_ok or ood_reasons:
        return dict(action="INSUFFICIENT_CONFIDENCE", reasons=[] if data_ok else [data_msg],
                    ood=ood_reasons or [], message="No strategy call: inputs are stale, incomplete or outside the training domain.")
    table, sims = evaluate(st, pace, a, n, seed)
    best = table.iloc[0]
    if len(table) == 1:
        return dict(action="PIT_NOW" if best.first_stop == st.lap else "STAY_OUT", best=best.strategy,
                    confidence="HIGH", p_better_than_second=1.0, expected_gain_vs_second_s=None,
                    table=table, sensitivity_winners={}, would_change_if=[],
                    explanation=f"{best.strategy}: the only legal option from lap {st.lap} of {st.total_laps}.",
                    alternatives_in_sensitivity=[])
    second = table.iloc[1]
    diff = sims[best.strategy] - sims[second.strategy]
    p_better = float(np.mean(diff < 0))
    conf = "HIGH" if p_better >= 0.9 and second.delta_vs_best_s >= 1.0 else "MEDIUM" if p_better >= 0.7 else "LOW"
    action = "PIT_NOW" if best.first_stop == st.lap else "STAY_OUT"
    # sensitivity: does the winner change under harsher/milder assumptions?
    flips = {}
    for name, a2 in {"pit_loss +3s": replace(a, pit_loss_mean=a.pit_loss_mean + 3),
                     "pit_loss -3s": replace(a, pit_loss_mean=a.pit_loss_mean - 3),
                     "degradation x1.3": replace(a, deg_mult_scale=a.deg_mult_scale * 1.3),
                     "degradation x0.7": replace(a, deg_mult_scale=a.deg_mult_scale * 0.7),
                     "no safety car": replace(a, sc_prob_per_race_remaining=0.0, sc_hazard_by_lap=())}.items():
        t2, _ = evaluate(st, pace, a2, max(500, n // 4), seed)
        flips[name] = t2.iloc[0].strategy
    changes = sorted({v for v in flips.values() if v != best.strategy})
    return dict(action=action, best=best.strategy, confidence=conf, p_better_than_second=p_better,
                expected_gain_vs_second_s=float(second.delta_vs_best_s), table=table.head(8),
                sensitivity_winners=flips, would_change_if=[k for k, v in flips.items() if v != best.strategy],
                explanation=(f"{best.strategy}: expected {best.mean_s:.1f}s (P10-P90 {best.p10_s:.1f}-{best.p90_s:.1f}), "
                             f"{second.delta_vs_best_s:.1f}s ahead of '{second.strategy}' in {p_better:.0%} of paired draws. "
                             f"Pace model: {pace.fit_provenance}. Assumes pit loss {a.pit_loss_mean:.0f}±{a.pit_loss_sd:.1f}s, "
                             + (f"SC chance from a per-lap hazard table ({_hazard_chance(st, a):.0%} over the remaining laps)."
                                if a.sc_hazard_by_lap else f"SC chance {a.sc_prob_per_race_remaining:.0%}.")),
                alternatives_in_sensitivity=changes)

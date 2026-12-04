"""FIA-style race and sprint points derived from classified positions."""
from __future__ import annotations

import pandas as pd


GRAND_PRIX_POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
SPRINT_POINTS = (8, 7, 6, 5, 4, 3, 2, 1)
SPRINT_POINTS_2021 = (3, 2, 1)


# Grand Prix stopped short of 75% distance. From 2022 the sporting
# regulations give fixed tables by share of the distance completed; before
# that, half points were awarded below 75%.
SHORTENED_POINTS_2022 = (
    (0.25, (6, 4, 3, 2, 1)),
    (0.50, (13, 10, 8, 6, 5, 4, 3, 2, 1)),
    (0.75, (19, 14, 12, 9, 8, 6, 5, 3, 2, 1)),
)


def _shortened_race_points(fraction: float | None, season: int | None) -> list[float]:
    """Grand Prix points for a race that ran ``fraction`` of its distance.

    The regulations also give no points when fewer than two laps were run
    (2022 on) or no lap was completed behind the leader under green; a
    distance share cannot tell that, so pass ``distance_fraction=0`` for it.
    Without a season the current (2022+) tables are used.
    """
    if fraction is None or fraction >= 0.75:
        return [float(value) for value in GRAND_PRIX_POINTS]
    if fraction < 0:
        raise ValueError("distance_fraction must be non-negative")
    if fraction == 0:
        return [0.0] * len(GRAND_PRIX_POINTS)
    if season is not None and season < 2022:
        return [value / 2 for value in GRAND_PRIX_POINTS]
    for limit, table in SHORTENED_POINTS_2022:
        if fraction < limit:
            return [float(value) for value in table]
    raise AssertionError("unreachable")


# Seasons whose Grand Prix paid one point for the fastest lap (to a top-ten
# finisher). Official points include it; positions alone cannot.
FASTEST_LAP_POINT_SEASONS = range(2019, 2025)


def fastest_lap_point(season: int | None) -> int:
    """The most a fastest lap could add to one Grand Prix result."""
    return 1 if season in FASTEST_LAP_POINT_SEASONS else 0


def sprint_scale(season: int | None) -> tuple[int, ...]:
    """Sprint points for a season: 3-2-1 in 2021, 8 down to 1 since."""
    return SPRINT_POINTS_2021 if season == 2021 else SPRINT_POINTS


def points_for_position(
    position: object,
    *,
    event_type: str = "race",
    classified: bool = True,
    disqualified: bool = False,
    distance_fraction: float | None = None,
    season: int | None = None,
) -> float:
    """Return points from position and event conditions.

    ``distance_fraction`` applies the shortened-race rules of the season to a
    Grand Prix (see :func:`_shortened_race_points`); sprints are scored in
    full. Fastest-lap points are never awarded.
    """
    if not classified or disqualified:
        return 0.0
    numeric = pd.to_numeric(position, errors="coerce")
    if pd.isna(numeric) or numeric < 1:
        return 0.0
    normalized = event_type.strip().lower()
    if normalized in {"sprint", "sprint race"}:
        values = [float(value) for value in sprint_scale(season)]
    elif normalized in {"race", "grand prix", "gp"}:
        values = _shortened_race_points(distance_fraction, season)
    else:
        raise ValueError(f"unsupported event_type: {event_type}")
    index = int(numeric) - 1
    return values[index] if index < len(values) else 0.0


def derive_points(results: pd.DataFrame) -> pd.DataFrame:
    """Add derived event and total points without trusting source point fields."""
    required = {"finish_position", "classified"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results missing columns: {sorted(missing)}")
    output = results.copy()
    event_type = output["event_type"] if "event_type" in output else pd.Series("race", index=output.index)
    distance = output["distance_fraction"] if "distance_fraction" in output else pd.Series(pd.NA, index=output.index)
    disqualified = output["disqualified"] if "disqualified" in output else pd.Series(False, index=output.index)
    if "season" in output:
        seasons = pd.to_numeric(output["season"], errors="coerce")
    elif "race_id" in output:
        seasons = pd.to_numeric(output["race_id"].astype(str).str.extract(r"^(\d{4})_")[0], errors="coerce")
    else:
        seasons = pd.Series(pd.NA, index=output.index)
    output["derived_points"] = [
        points_for_position(
            position,
            event_type=str(kind),
            classified=bool(classified),
            disqualified=bool(dq),
            distance_fraction=None if pd.isna(fraction) else float(fraction),
            season=None if pd.isna(year) else int(year),
        )
        for position, kind, classified, dq, fraction, year in zip(
            output["finish_position"], event_type, output["classified"], disqualified, distance, seasons
        )
    ]
    return output


def aggregate_championship_points(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate derived driver and constructor points, including sprints."""
    required = {"driver", "team", "derived_points"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results missing columns: {sorted(missing)}")
    drivers = results.groupby("driver", as_index=False)["derived_points"].sum()
    drivers = drivers.rename(columns={"derived_points": "points"}).sort_values("points", ascending=False)
    constructors = results.groupby("team", as_index=False)["derived_points"].sum()
    constructors = constructors.rename(columns={"derived_points": "points"}).sort_values(
        "points", ascending=False
    )
    return drivers.reset_index(drop=True), constructors.reset_index(drop=True)

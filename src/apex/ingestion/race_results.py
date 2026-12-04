"""Official race and sprint classifications from FastF1 sessions.

Kept free of any FastF1 import so it can be tested with plain tables.
"""
from __future__ import annotations

import re

import pandas as pd

from apex.models.points import points_for_position

SESSION_NAMES = {"race": "Race", "sprint": "Sprint"}
UNKNOWN_CLASSIFICATION = {"", "nan", "NaN", "None", "<NA>"}


def session_has_run(event: pd.Series, session_name: str, now: pd.Timestamp | None = None) -> bool:
    """True when ``session_name`` is on this event's schedule and already over.

    The schedule lists the whole season, so sessions in the future must be
    skipped instead of being reported as download failures. A session counts
    as over six hours after its scheduled start, or, when the schedule has
    no time for it, from the day after the event date.
    """
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else pd.Timestamp(now)
    for column in event.index:
        if not re.fullmatch(r"Session\d+", str(column)) or str(event[column]).strip() != session_name:
            continue
        start = pd.to_datetime(event.get(f"{column}DateUtc"), errors="coerce")
        if pd.notna(start):
            return bool(start + pd.Timedelta(hours=6) <= now)
        # No session time: the event date is the race day, so wait a full day.
        event_date = pd.to_datetime(event.get("EventDate"), errors="coerce")
        return bool(pd.notna(event_date) and event_date.normalize() + pd.Timedelta(days=1) <= now)
    return False


def completed_rounds(
    schedule: pd.DataFrame, event_type: str = "race", now: pd.Timestamp | None = None
) -> list[tuple[int, str]]:
    """``(round, event name)`` for every finished race, or finished sprint."""
    if event_type not in SESSION_NAMES:
        raise ValueError(f"event_type must be one of {sorted(SESSION_NAMES)}")
    name = SESSION_NAMES[event_type]
    return [
        (int(event["RoundNumber"]), str(event["EventName"]))
        for _, event in schedule.iterrows()
        if int(event["RoundNumber"]) > 0 and session_has_run(event, name, now)
    ]


def result_rows(
    results: pd.DataFrame, year: int, round_number: int, track: str, event_type: str = "race"
) -> list[dict]:
    """One row per driver from a FastF1 ``session.results`` table.

    Points are derived from the classified position (sprints: 8-7-6-5-4-3-2-1,
    or 3-2-1 in 2021); ``source_points`` keeps what the timing source reported.
    """
    rows = []
    for _, row in results.iterrows():
        position = pd.to_numeric(row.get("Position"), errors="coerce")
        classified_text = str(row.get("ClassifiedPosition", "")).strip()
        status = str(row.get("Status", ""))
        disqualified = "disqual" in status.lower()
        running = status.startswith(("Finished", "Lapped", "+"))
        # The official classification decides: a car still running at the flag
        # but too far behind is not classified ("R", Stroll in Australia 2026).
        # Only without one is running at the flag taken as classified.
        if classified_text in UNKNOWN_CLASSIFICATION:
            classified = running
        else:
            classified = bool(pd.notna(pd.to_numeric(classified_text, errors="coerce")))
        points = points_for_position(
            position, event_type=event_type, classified=classified, disqualified=disqualified,
            season=year,
        )
        rows.append({
            "race_id": f"{year}_{round_number}",
            "season": year,
            "track": track,
            "driver": str(row["Abbreviation"]),
            "finish_position": position,
            "grid_position": pd.to_numeric(row.get("GridPosition"), errors="coerce"),
            "classified": classified,
            "running_at_finish": running,
            "points": points,
            "derived_points": points,
            "source_points": pd.to_numeric(row.get("Points"), errors="coerce"),
            "event_type": event_type,
            "status": status,
            "team": str(row.get("TeamName", row.get("Team", "UNKNOWN"))),
        })
    return rows

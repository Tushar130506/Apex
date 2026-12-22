"""Lap tables from the OpenF1 API in the APEX lap contract (source=openf1_real).

OpenF1 (https://openf1.org) needs no account and covers 2023 on, so it stands
in for FastF1 where Formula 1's live-timing service asks for a login. All
requests go through ``apex.ingestion.openf1.fetch`` and are cached on disk, so
an interrupted season download resumes where it stopped.

Differences from FastF1 worth knowing:

* OpenF1 has no round numbers. Meetings are matched to the Jolpica season
  calendar by race date; testing and cancelled meetings match nothing.
* In-laps are the laps before an out-lap. ``pit`` records add those of races;
  in practice and qualifying their lap numbers are not reliable.
* Track status is rebuilt from race-control messages, with FastF1's codes.
* ``tyre_age`` counts the current lap, so a new tyre starts at 1, as FastF1's
  ``TyreLife`` does; OpenF1's own ``tyre_age_at_start`` starts at 0.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from apex.ingestion import jolpica, openf1
from apex.ingestion.fastf1_loader import EXTRA_WEATHER, START_FUEL_KG

SOURCE = "openf1_real"
FIRST_SEASON = 2023
ALL_SESSIONS = (
    "Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying", "Sprint", "Qualifying", "Race",
)
RACE_LIKE = {"Race", "Sprint"}
SESSION_ALIASES = {
    "r": "Race", "q": "Qualifying", "s": "Sprint", "sq": "Sprint Qualifying", "ss": "Sprint Shootout",
    "fp1": "Practice 1", "fp2": "Practice 2", "fp3": "Practice 3",
}
COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
# OpenF1 weather field -> FastF1 name, so that EXTRA_WEATHER stays the one list of column names.
_WEATHER_FIELDS = {
    "humidity": "Humidity", "pressure": "Pressure", "wind_speed": "WindSpeed",
    "wind_direction": "WindDirection", "rainfall": "Rainfall",
}
RACE_DATE_TOLERANCE = timedelta(days=2)
# Laps of an unfinished session must not be cached, and a red-flagged race
# runs past its scheduled end.
PUBLISH_MARGIN = timedelta(hours=3)
LISTING_MAX_AGE_S = 24 * 3600
SECTOR_SUM_TOLERANCE_S = 0.0035   # FastF1 allows 3 ms
FINAL_LAP_IS_IN_LAP_RATIO = 1.03  # a slower last lap, relative to the best, is an in-lap
RESTART_LAP_RATIO = 1.25          # lap time over race median: a lap to the grid, not a racing lap
RESTART_LAP_SHARE = 0.25          # at least this share of the field that slow; one slow car is an incident


def _now() -> datetime:
    return datetime.now(timezone.utc)


def canonical_session(year: int, name: str) -> str:
    """Full FastF1 session name. OpenF1 calls the 2023 Sprint Shootout "Sprint Qualifying"."""
    name = SESSION_ALIASES.get(str(name).strip().lower(), str(name).strip())
    if int(year) == 2023 and name == "Sprint Qualifying":
        return "Sprint Shootout"
    return name


def _listing(cache: Path | None, year: int, load: Callable[[], list[dict]]) -> list[dict]:
    """A season list, refreshed daily while the season can still change."""
    stale = (
        year >= _now().year and cache is not None and cache.exists()
        and time.time() - cache.stat().st_mtime > LISTING_MAX_AGE_S
    )
    if not stale:
        return load()
    kept = cache.with_suffix(".old")
    cache.replace(kept)
    try:
        rows = load()
    except OSError:
        rows = []
    if rows:
        kept.unlink()
        return rows
    kept.replace(cache)
    return load()


def _openf1_listing(endpoint: str, year: int) -> list[dict]:
    return _listing(openf1._cache_file(endpoint, {"year": year}), year, lambda: openf1.fetch(endpoint, year=year))


def _race_start(race: dict) -> pd.Timestamp:
    return pd.Timestamp(f"{race['date']}T{race.get('time') or '12:00:00Z'}").tz_convert("UTC")


def match_rounds(race_starts: dict[int, pd.Timestamp], races: Iterable[dict]) -> dict[int, dict]:
    """``meeting_key -> Jolpica race`` by nearest race start, at most two days apart, one to one."""
    pairs = sorted(
        (abs(start - _race_start(race)), int(race["round"]), key, race)
        for key, start in race_starts.items()
        for race in races
        if abs(start - _race_start(race)) <= RACE_DATE_TOLERANCE
    ) if race_starts else []
    matched: dict[int, dict] = {}
    used: set[int] = set()
    for _, round_number, key, race in pairs:
        if key not in matched and round_number not in used:
            matched[key] = race
            used.add(round_number)
    return matched


def season_sessions(year: int) -> pd.DataFrame:
    """Every session of the season's championship rounds, in date order.

    Columns: round, track, session_name, session_key, meeting_key, date_start, date_end.
    """
    if year < FIRST_SEASON:
        raise ValueError(f"OpenF1 has no lap data before {FIRST_SEASON} (asked for {year})")
    columns = ["round", "track", "session_name", "session_key", "meeting_key", "date_start", "date_end"]
    frame = pd.DataFrame(_openf1_listing("sessions", year))
    if frame.empty:
        return pd.DataFrame(columns=columns)
    if "is_cancelled" in frame:
        frame = frame[~frame["is_cancelled"].eq(True)].copy()
    for column in ("date_start", "date_end"):
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601")
    calendar = _listing(
        jolpica._cache_file(str(year), 0, jolpica.PAGE), year, lambda: jolpica.races(str(year))
    )
    race_rows = frame[frame["session_name"].eq("Race")]
    matched = match_rounds(dict(zip(race_rows["meeting_key"], race_rows["date_start"])), calendar)
    names = {row["meeting_key"]: row.get("meeting_name") for row in _openf1_listing("meetings", year)}
    frame = frame[frame["meeting_key"].isin(matched)].copy()
    frame["round"] = [int(matched[key]["round"]) for key in frame["meeting_key"]]
    # Jolpica appends the host country to a race held elsewhere; the event name is what FastF1 uses.
    frame["track"] = [
        names.get(key) or re.sub(r" in .+$", "", matched[key]["raceName"]) for key in frame["meeting_key"]
    ]
    frame["session_name"] = [canonical_session(year, name) for name in frame["session_name"]]
    return frame.sort_values("date_start")[columns].reset_index(drop=True)


def resolve_round(year: int, event: str | int) -> int:
    """Round number from a number, or from part of the event, circuit or place name ("Monza")."""
    if str(event).strip().isdigit():
        return int(event)
    wanted = str(event).strip().casefold()
    found = {}
    for race in jolpica.races(str(year)):
        circuit = race.get("Circuit", {})
        location = circuit.get("Location", {})
        names = [race["raceName"], circuit.get("circuitName", ""), circuit.get("circuitId", ""),
                 location.get("locality", ""), location.get("country", "")]
        if any(wanted in name.casefold() for name in names):
            found[int(race["round"])] = race["raceName"]
    if len(found) != 1:
        raise ValueError(f"{event!r} matches {len(found)} races of {year}: {found or 'use the round number'}")
    return next(iter(found))


def track_status_segments(messages: list[dict]) -> list[tuple[pd.Timestamp, str]]:
    """``(time, code)`` changes from race control, in FastF1's codes.

    1 clear, 2 yellow, 4 safety car, 5 red flag, 6 virtual safety car, 7 virtual safety car ending.
    """
    rows = sorted(
        ((pd.Timestamp(row["date"]), row) for row in messages if row.get("date")), key=lambda item: item[0]
    )
    yellow: set[object] = set()
    neutral: str | None = None
    segments: list[tuple[pd.Timestamp, str]] = []
    for when, row in rows:
        text = str(row.get("message") or "").upper().strip()
        flag, scope = str(row.get("flag") or "").upper(), str(row.get("scope") or "").title()
        if flag == "RED" or text.startswith("RED FLAG"):   # 2026 races send the text without the flag
            neutral = "5"
        elif re.match(r"(VSC|VIRTUAL SAFETY CAR) DEPLOYED", text):
            neutral = "6"
        elif re.match(r"(VSC|VIRTUAL SAFETY CAR) ENDING", text):
            neutral = "7"
        elif re.match(r"SAFETY CAR (DEPLOYED|LIGHTS ON)|(RACE WILL|FORMATION LAP).* BEHIND (THE )?SAFETY CAR", text):
            neutral = "4"
        elif text in {"STANDING START", "ROLLING START"}:
            # Ends a start or restart behind the safety car, which no CLEAR flag follows.
            neutral = None
        elif flag in {"YELLOW", "DOUBLE YELLOW"}:
            yellow.add(row.get("sector") if scope == "Sector" else "track")
        elif flag in {"CLEAR", "GREEN"} and scope == "Sector":
            yellow.discard(row.get("sector"))
        elif flag == "CLEAR" or (flag == "GREEN" and neutral != "4"):
            # "Green light - pit exit open" while a safety car is out does not end it.
            neutral = None
            yellow.clear()
        else:
            continue
        code = neutral or ("2" if yellow else "1")
        if not segments or segments[-1][1] != code:
            segments.append((when, code))
    return segments


def _lap_status(start: pd.Series, end: pd.Series, segments: list[tuple[pd.Timestamp, str]]) -> list[str]:
    """Every status seen during each lap, in order and without repeats ("12", "4")."""
    times = [when for when, _ in segments]
    codes = [code for _, code in segments]
    result = []
    for lap_start, lap_end in zip(start, end):
        if pd.isna(lap_start) or pd.isna(lap_end):
            result.append("1")
            continue
        seen = ""
        for index in range(-1, len(codes)):
            begins = times[index] if index >= 0 else None
            ends = times[index + 1] if index + 1 < len(times) else None
            if (begins is None or begins < lap_end) and (ends is None or ends > lap_start):
                code = codes[index] if index >= 0 else "1"
                seen += "" if code in seen else code
        result.append(seen or "1")
    return result


def _restart_laps(laps: pd.DataFrame, status: pd.Series, delayed_start: bool) -> pd.Series:
    """Slow race laps straight after a neutralised lap, when much of the field drove them.

    After a red flag or a start behind the safety car the field drives to the
    grid and waits there, sometimes twice ("extra formation lap"). Those laps
    are counted, but race control reports the track as clear. ``delayed_start``:
    the safety car or a red flag was out before lap 1 (Miami 2025 sprint).
    When the field median is slow the whole lap goes; otherwise only the slow
    cars, as lap counts can differ after a red flag (Sao Paulo 2023, lap 4).
    """
    limit = RESTART_LAP_RATIO * laps["lap_time_s"].median()
    pace = laps.groupby("lap_no")["lap_time_s"].median()
    slow_car = laps["lap_time_s"].gt(limit)
    slow = slow_car.groupby(laps["lap_no"]).mean().ge(RESTART_LAP_SHARE)
    neutral = status.str.contains(r"[45]").groupby(laps["lap_no"]).mean().gt(0.5)
    restart, before = set(), delayed_start
    for lap in pace.index:
        if before and slow[lap] and not neutral[lap]:
            restart.add(lap)
        before = bool(neutral[lap]) or lap in restart
    return laps["lap_no"].isin(restart) & (slow_car | laps["lap_no"].map(pace).gt(limit))


def _attach_stints(laps: pd.DataFrame, stints: list[dict]) -> pd.DataFrame:
    """Compound, tyre age and stint number per lap. Where stints overlap, the later one wins."""
    laps = laps.copy()
    laps["compound"], laps["tyre_age"], laps["stint_id"] = "UNKNOWN", 0, 0
    usable = [
        row for row in stints
        if None not in (row.get("driver_number"), row.get("lap_start"), row.get("lap_end"))
    ]
    for row in sorted(usable, key=lambda row: (row["lap_start"], row.get("stint_number") or 0)):
        mask = laps["driver_number"].eq(row["driver_number"]) & laps["lap_no"].between(row["lap_start"], row["lap_end"])
        compound = str(row.get("compound") or "").upper()
        laps.loc[mask, "compound"] = compound if compound in COMPOUNDS else "UNKNOWN"
        laps.loc[mask, "tyre_age"] = (
            int(row.get("tyre_age_at_start") or 0) + laps.loc[mask, "lap_no"] - int(row["lap_start"]) + 1
        )
        laps.loc[mask, "stint_id"] = int(row.get("stint_number") or 0)
    return laps


def _pit_laps(laps: pd.DataFrame, pits: list[dict], race_like: bool) -> pd.Series:
    """In-laps and out-laps. ``laps`` is sorted by driver and lap."""
    driver = laps["driver_number"]
    out_lap = laps["is_pit_out_lap"].eq(True)
    in_lap = out_lap.groupby(driver).shift(-1, fill_value=False)
    if race_like:
        recorded = {(row.get("driver_number"), row.get("lap_number")) for row in pits}
        in_lap |= pd.Series([pair in recorded for pair in zip(driver, laps["lap_no"])], index=laps.index, dtype=bool)
    else:
        # Pit records are not used here: they carry the out-lap's number, and in
        # some sessions (Mexico City 2026 qualifying) that of a flying lap.
        # A run ends in the garage, but the session's last in-lap has no out-lap after it.
        last = laps.groupby("driver_number")["lap_no"].transform("max").eq(laps["lap_no"])
        # It is told from a flying lap by its time against the driver's other laps, or the field's.
        others = laps["lap_time_s"].where(~out_lap & ~last)
        best = others.groupby(driver).transform("min").fillna(others.min())
        in_lap |= last & laps["lap_time_s"].gt(FINAL_LAP_IS_IN_LAP_RATIO * best)
    return in_lap | out_lap


def to_contract(year: int, round_number: int, session_name: str, track: str, *, drivers: list[dict],
                laps: list[dict], stints: list[dict], weather: list[dict], race_control: list[dict],
                pits: list[dict]) -> pd.DataFrame:
    """OpenF1 records of one session -> lap contract."""
    session_name = canonical_session(year, session_name)
    session_id = f"openf1_{year}_{round_number}_{session_name}"
    frame = pd.DataFrame(laps)
    if frame.empty:
        return pd.DataFrame()
    for column in ("date_start", "lap_duration", "is_pit_out_lap",
                   "duration_sector_1", "duration_sector_2", "duration_sector_3"):
        if column not in frame:
            frame[column] = None
    codes = {row["driver_number"]: row["name_acronym"] for row in drivers if row.get("name_acronym")}
    frame["driver"] = frame["driver_number"].map(codes)
    bad = frame["driver"].isna() | frame["lap_number"].isna()
    if bad.any():
        print(f"{session_id}: dropped {int(bad.sum())} laps without a driver code or lap number")
        frame = frame[~bad]
    before = len(frame)
    frame = frame.sort_values(["driver_number", "lap_number"]).drop_duplicates(["driver", "lap_number"])
    if len(frame) < before:
        print(f"{session_id}: dropped {before - len(frame)} repeated laps")
    if frame.empty:
        return pd.DataFrame()
    frame = frame.reset_index(drop=True)
    frame["lap_no"] = frame["lap_number"].astype(int)
    sectors = frame[["duration_sector_1", "duration_sector_2", "duration_sector_3"]].apply(
        pd.to_numeric, errors="coerce")
    frame["lap_time_s"] = pd.to_numeric(frame["lap_duration"], errors="coerce").astype(float)
    frame = _attach_stints(frame, stints)
    pit = _pit_laps(frame, pits, session_name in RACE_LIKE)
    driver = frame["driver_number"]

    # Lap start and end. A missing start is worked out from the neighbouring laps.
    duration = pd.to_timedelta(frame["lap_time_s"], unit="s")
    start = pd.to_datetime(frame["date_start"], utc=True, format="ISO8601")
    # An out-lap starts at the pit exit but its duration includes the stop, so
    # start plus duration is not its end; the next lap's start is.
    out_lap = frame["is_pit_out_lap"].eq(True)
    consecutive = frame["lap_no"].groupby(driver).diff().eq(1)
    previous_end = (start + duration).where(~out_lap).groupby(driver).shift().where(consecutive)
    next_start = start.groupby(driver).shift(-1)
    start = start.fillna(previous_end).fillna(next_start - duration)
    end = (start + duration).where(~out_lap, next_start).fillna(next_start).fillna(start + duration)
    end = end.fillna(start + pd.to_timedelta(frame["lap_time_s"].median(), unit="s"))
    segments = track_status_segments(race_control)
    status = pd.Series(_lap_status(start, end, segments), index=frame.index)

    # The checks of FastF1's IsAccurate: all sectors, adding up to the lap, and
    # not the first lap after a safety car. Its fourth check, no break after the
    # previous lap, is left out: OpenF1's start times sometimes jump for the
    # whole field at once, and the laps concerned are good ones in FastF1.
    accurate = (
        sectors.notna().all(axis=1)
        & (sectors.sum(axis=1) - frame["lap_time_s"]).abs().le(SECTOR_SUM_TOLERANCE_S)
        & ~status.groupby(driver).shift().eq("4")
    )
    if session_name in RACE_LIKE:
        delayed = any(code in "45" for when, code in segments if when <= start.min())
        accurate &= ~_restart_laps(frame, status, delayed)
    reasons = pd.Series(pd.NA, index=frame.index, dtype="object")
    reasons[frame["lap_time_s"].isna()] = "no_time"
    reasons[pit & reasons.isna()] = "pit_lap"
    reasons[status.str.contains(r"[4567]") & reasons.isna()] = "neutralised"
    reasons[~accurate & reasons.isna()] = "not_accurate"

    total_laps = max(1, int(frame["lap_no"].max()))
    out = pd.DataFrame({
        "source": SOURCE, "season": int(year), "session_id": session_id, "track": track,
        "driver": frame["driver"], "lap_no": frame["lap_no"], "lap_time_s": frame["lap_time_s"],
        "valid": reasons.isna(), "exclusion_reason": reasons, "compound": frame["compound"],
        "tyre_age": frame["tyre_age"].astype(int), "stint_id": frame["stint_id"].astype(int),
        "fuel_kg": START_FUEL_KG * (1 - (frame["lap_no"] - 1) / total_laps), "fuel_provenance": "estimated",
        "track_temp": np.nan, "air_temp": np.nan, "track_status": status, "is_pit_lap": pit,
    })
    samples = pd.DataFrame([row for row in weather if row.get("date")])
    if not samples.empty:
        samples["date"] = pd.to_datetime(samples["date"], utc=True, format="ISO8601")
        samples = samples.sort_values("date")
        known = start.notna()
        # First sample at or after the lap start, as in the FastF1 loader.
        index = np.searchsorted(
            samples["date"].dt.tz_localize(None).to_numpy(), start[known].dt.tz_localize(None).to_numpy()
        ).clip(0, len(samples) - 1)
        for field, column in (("track_temperature", "track_temp"), ("air_temperature", "air_temp")):
            if field in samples:
                out.loc[known, column] = pd.to_numeric(samples[field], errors="coerce").to_numpy(float)[index]
        for field, name in _WEATHER_FIELDS.items():
            if field in samples:
                values = pd.to_numeric(samples[field], errors="coerce").to_numpy(float)[index]
                out.loc[known, EXTRA_WEATHER[name]] = values
        if "rainfall" in out:
            out["rainfall"] = out["rainfall"].gt(0)
    return out


def _load(year: int, row) -> pd.DataFrame:
    key = int(row.session_key)
    laps = openf1.fetch("laps", session_key=key)
    if not laps:
        return pd.DataFrame()
    return to_contract(
        year, int(row.round), row.session_name, row.track, laps=laps,
        drivers=openf1.fetch("drivers", session_key=key), stints=openf1.fetch("stints", session_key=key),
        weather=openf1.fetch("weather", session_key=key), race_control=openf1.fetch("race_control", session_key=key),
        pits=openf1.fetch("pit", session_key=key),
    )


def session_laps(year: int, round_number: int, session_name: str) -> pd.DataFrame:
    """One session in the lap contract. ``ValueError`` when it does not exist or has no laps yet."""
    wanted = canonical_session(year, session_name)
    calendar = season_sessions(year)
    found = calendar[calendar["round"].eq(int(round_number)) & calendar["session_name"].eq(wanted)]
    label = f"{year} round {round_number} {wanted}"
    if found.empty:
        raise ValueError(f"OpenF1 has no session {label}")
    row = next(found.itertuples(index=False))
    if row.date_end + PUBLISH_MARGIN > _now():
        raise ValueError(f"{label} is not finished and published yet")
    frame = _load(year, row)
    if frame.empty:
        raise ValueError(f"OpenF1 has no laps for {label}")
    return frame


def load_season(year: int, sessions: Iterable[str] = ("Race",), max_events: int | None = None) -> pd.DataFrame:
    """Every finished session of the named kinds, for the first ``max_events`` rounds.

    Sessions without laps are reported and skipped. Network errors are raised:
    finished sessions are cached, so running again resumes.
    """
    names = [sessions] if isinstance(sessions, str) else list(sessions)
    wanted = {canonical_session(year, name) for name in names}
    calendar = season_sessions(year)
    calendar = calendar[
        calendar["session_name"].isin(wanted) & (calendar["date_end"] + PUBLISH_MARGIN <= _now())
    ]
    if max_events is not None:
        calendar = calendar[calendar["round"].isin(sorted(calendar["round"].unique())[:max_events])]
    frames = []
    for row in calendar.itertuples(index=False):
        frame = _load(year, row)
        if frame.empty:
            print(f"skip {year} round {row.round} {row.session_name}: OpenF1 has no laps")
        else:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


__all__ = [
    "ALL_SESSIONS", "FIRST_SEASON", "canonical_session", "load_season", "match_rounds", "resolve_round",
    "season_sessions", "session_laps", "to_contract", "track_status_segments",
]

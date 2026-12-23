#!/usr/bin/env python
"""Build the website's 3D track models: every 2026 circuit from one OpenF1 race lap.

  python scripts/build_track_models.py [--out website/data/track_models.json]

For each 2026 race on the project calendar (runs/track_layout/race_circuits.csv)
it takes one clean green-flag lap of the race winner from OpenF1 (no account):
car positions (``/v1/location``, x/y/z in tenths of a metre) give the shape and
elevation, the lap's sector times give the sector starts, and the speed trace
(``/v1/car_data``) gives detected corners (speed minima, not official
numbering). APEX's pre-race win probabilities and the real podium come from
runs/race_order_walk_forward/race_prediction_actual.csv. OpenF1 answers are
cached under data/raw/openf1, empty position and speed answers included (the
races are finished, so empty is final), so a rebuild makes no new requests. A
race with no APEX forecast, no laps or no clean lap is listed under
``skipped`` with the reason.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apex.ingestion.openf1 import fetch  # noqa: E402
from apex.site.track_model import detect_corners, resample_loop, track_model  # noqa: E402

YEAR = 2026
HEIGHT_EXAGGERATION = 3
POINTS_PER_TRACK = 400
MAX_SAMPLE_GAP_M = 150.0  # a bigger hole in the position samples means a broken lap
MIN_SAMPLES = 100
GOOD_LAPS = 3  # sound laps compared before choosing one
MAX_LAPS_TRIED = 20  # per driver

# Project circuit id -> OpenF1 circuit_short_name.
CIRCUIT_SESSIONS: dict[str, str] = {
    "albert_park": "Melbourne",
    "shanghai": "Shanghai",
    "suzuka": "Suzuka",
    "miami": "Miami",
    "villeneuve": "Montreal",
    "monaco": "Monte Carlo",
    "catalunya": "Catalunya",
    "red_bull_ring": "Spielberg",
    "silverstone": "Silverstone",
    "spa": "Spa-Francorchamps",
    "hungaroring": "Hungaroring",
    "zandvoort": "Zandvoort",
    "monza": "Monza",
    "madring": "Madring",
    "baku": "Baku",
    "sepang": "Kuala Lumpur",
    "marina_bay": "Singapore",
    "americas": "Austin",
    "rodriguez": "Mexico City",
    "interlagos": "Interlagos",
    "vegas": "Las Vegas",
    "losail": "Lusail",
    "yas_marina": "Yas Marina Circuit",
}


def _clean_laps(laps: list[dict]) -> list[dict]:
    """Green-flag laps near the driver's median pace, best first.

    Not lap 1, not a pit-out lap or the in-lap before one, all sector times
    present, and within 2% of the median lap. The latest such lap before lap
    20 comes first, then earlier ones, then later laps in order.
    """
    timed = [lap for lap in laps if lap.get("lap_duration") and lap.get("lap_number")]
    if not timed:
        return []
    median = float(np.median([lap["lap_duration"] for lap in timed]))
    pit_out = {lap["lap_number"] for lap in laps if lap.get("is_pit_out_lap")}
    clean = [
        lap for lap in timed
        if lap["lap_number"] > 1
        and lap["lap_number"] not in pit_out
        and lap["lap_number"] + 1 not in pit_out
        and all(lap.get(f"duration_sector_{k}") for k in (1, 2, 3))
        and lap.get("date_start")
        and abs(lap["lap_duration"] - median) <= 0.02 * median
    ]
    early = sorted((lap for lap in clean if lap["lap_number"] < 20), key=lambda lap: -lap["lap_number"])
    late = sorted((lap for lap in clean if lap["lap_number"] >= 20), key=lambda lap: lap["lap_number"])
    return early + late


def clean_lap(laps: list[dict]) -> dict | None:
    """The preferred clean lap of one driver's race laps, or None."""
    ranked = _clean_laps(laps)
    return ranked[0] if ranked else None


def read_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def forecast(predictions: pd.DataFrame, race_id: str) -> dict | None:
    """APEX's top three pre-race win picks and the real podium of one race."""
    race = predictions[predictions["race_id"] == race_id]
    if race.empty:
        return None
    picks = race.sort_values("race_probability", ascending=False).head(3)
    podium = race[race["finish_position"].between(1, 3)].sort_values("finish_position")
    return {
        "picks": [
            {"driver": row.driver, "team": row.team, "win": round(float(row.race_probability), 3)}
            for row in picks.itertuples()
        ],
        "podium": list(podium["driver"]),
    }


def _winner(predictions: pd.DataFrame, race_id: str, session_key: int) -> str | None:
    race = predictions[(predictions["race_id"] == race_id) & (predictions["finish_position"] == 1)]
    if not race.empty:
        return str(race.iloc[0]["driver"])
    rows = fetch("session_result", session_key=session_key, position=1)
    if rows:
        number = rows[0].get("driver_number")
        for row in fetch("drivers", session_key=session_key):
            if row.get("driver_number") == number:
                return row.get("name_acronym")
    return None


def _times(rows: list[dict]) -> np.ndarray:
    """Seconds since the epoch (the unit is pinned: pandas may parse to microseconds)."""
    return pd.to_datetime([row["date"] for row in rows], utc=True, format="ISO8601").as_unit("ns").asi8 / 1e9


def _window(lap: dict) -> dict:
    start = pd.Timestamp(lap["date_start"])
    end = start + pd.Timedelta(seconds=float(lap["lap_duration"]))
    return {"date>": start.isoformat(), "date<": end.isoformat()}


def lap_positions(session_key: int, driver_number: int, lap: dict) -> tuple[np.ndarray, np.ndarray]:
    """One lap's car positions in metres and their times (s), stale repeats removed.

    OpenF1 sometimes repeats a position for a few samples and then jumps;
    only the first of each repeated x/y is kept.
    """
    rows = [
        row for row in fetch("location", cache_empty=True, session_key=session_key, driver_number=driver_number,
                         **_window(lap))
        if row.get("x") is not None and row.get("y") is not None and row.get("z") is not None
    ]
    if not rows:
        return np.empty((0, 3)), np.empty(0)
    xyz = np.array([[row["x"], row["y"], row["z"]] for row in rows], float) / 10.0
    fresh = np.r_[True, np.any(np.diff(xyz[:, :2], axis=0) != 0, axis=1)]
    return xyz[fresh], _times(rows)[fresh]


def _loop_steps(xyz: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(np.vstack([xyz, xyz[:1]])[:, :2], axis=0), axis=1)


def position_problem(xyz: np.ndarray) -> str | None:
    """Why a lap's positions cannot make a model, or None if they can."""
    if len(xyz) < MIN_SAMPLES:
        return f"only {len(xyz)} position samples"
    gap = float(_loop_steps(xyz).max())
    if gap > MAX_SAMPLE_GAP_M:
        return f"a {gap:.0f} m hole in the position samples"
    return None


def lap_model(lap: dict, xyz: np.ndarray, seconds: np.ndarray, speed_rows: list[dict]) -> dict:
    """Track model of one lap from its positions and speed samples."""
    step = _loop_steps(xyz)
    raw_distance = np.r_[0.0, np.cumsum(step[:-1])]
    raw_length = float(step.sum())

    points = resample_loop(xyz[:, 0], xyz[:, 1], xyz[:, 2], n=POINTS_PER_TRACK)
    loop = np.vstack([points, points[:1]])
    scale = float(np.linalg.norm(np.diff(loop[:, :2], axis=0), axis=1).sum()) / raw_length

    t0 = pd.Timestamp(lap["date_start"]).value / 1e9
    s1 = t0 + float(lap["duration_sector_1"])
    s2 = s1 + float(lap["duration_sector_2"])
    fractions = tuple(float(np.interp(t, seconds, raw_distance)) / raw_length for t in (s1, s2))

    corners: list[float] = []
    speed_rows = [row for row in speed_rows if row.get("speed") is not None]
    if len(speed_rows) >= MIN_SAMPLES:
        speed_distance = np.interp(_times(speed_rows), seconds, raw_distance) * scale
        speed = np.array([row["speed"] for row in speed_rows], float)
        corners = detect_corners(speed_distance, speed)
    return track_model(points, fractions, corners)


def _podium(predictions: pd.DataFrame, race_id: str) -> list[str]:
    race = predictions[(predictions["race_id"] == race_id) & predictions["finish_position"].between(1, 3)]
    return [str(driver) for driver in race.sort_values("finish_position")["driver"]]


def build_track(race_id: str, circuit: str, session_key: int, predictions: pd.DataFrame | None = None) -> dict:
    """One circuit's model from its race session; ``LookupError`` with a reason if none can be built.

    Tries the winner's clean laps first, then the other podium finishers'.
    Up to ``GOOD_LAPS`` laps with sound positions are kept and the one of
    median position-path length is used, so a lap with a glitch is not.
    """
    predictions = predictions if predictions is not None else pd.DataFrame(
        columns=["race_id", "driver", "team", "finish_position", "race_probability"])
    numbers = {
        row.get("name_acronym"): int(row["driver_number"])
        for row in fetch("drivers", session_key=session_key)
        if row.get("driver_number") is not None
    }
    winner = _winner(predictions, race_id, session_key)
    drivers = [winner] + [d for d in _podium(predictions, race_id) if d != winner]
    drivers = [d for d in drivers if d in numbers]
    if not drivers:
        raise LookupError(f"no laps: race winner not found in OpenF1 session {session_key}")

    good, problems, any_laps = [], [], False
    for driver in drivers:
        laps = fetch("laps", session_key=session_key, driver_number=numbers[driver])
        any_laps = any_laps or bool(laps)
        empty = 0
        for lap in _clean_laps(laps)[:MAX_LAPS_TRIED]:
            xyz, seconds = lap_positions(session_key, numbers[driver], lap)
            problem = position_problem(xyz)
            if problem is None:
                good.append((float(_loop_steps(xyz).sum()), driver, lap, xyz, seconds))
                if len(good) >= GOOD_LAPS:
                    break
                continue
            problems.append(f"{driver} lap {lap['lap_number']}: {problem}")
            empty = empty + 1 if len(xyz) == 0 else 0
            if empty >= 3:  # this driver has no position data at all
                break
        if good:
            break
    if not any_laps:
        raise LookupError(f"no laps in OpenF1 session {session_key}")
    if not good:
        if not problems:
            raise LookupError(f"no clean lap for {', '.join(drivers)} in OpenF1 session {session_key}")
        raise LookupError(f"no lap with sound positions ({'; '.join(problems[:3])})")
    good.sort(key=lambda item: item[0])
    _, driver, lap, xyz, seconds = good[len(good) // 2]
    speed_rows = fetch("car_data", cache_empty=True, session_key=session_key, driver_number=numbers[driver], **_window(lap))
    model = lap_model(lap, xyz, seconds, speed_rows)
    return {"lap": {"driver": driver, "lap": int(lap["lap_number"])}, **model}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "website" / "data" / "track_models.json")
    parser.add_argument("--circuits", type=Path, default=ROOT / "runs" / "track_layout" / "race_circuits.csv")
    parser.add_argument(
        "--predictions", type=Path,
        default=ROOT / "runs" / "race_order_walk_forward" / "race_prediction_actual.csv")
    args = parser.parse_args(argv)

    calendar = pd.read_csv(args.circuits)
    calendar = calendar[calendar["race_id"].str.startswith(f"{YEAR}_")].copy()
    calendar["round"] = calendar["race_id"].str.split("_").str[1].astype(int)
    calendar = calendar.sort_values("round")
    predictions = read_predictions(args.predictions)
    sessions = {
        row["circuit_short_name"]: row
        for row in fetch("sessions", year=YEAR, session_name="Race")
        if not row.get("is_cancelled")
    }

    tracks, skipped = [], []
    for row in calendar.itertuples():
        name = CIRCUIT_SESSIONS.get(row.circuit)
        session = sessions.get(name) if name else None
        if session is None:
            skipped.append({"race_id": row.race_id, "reason": f"no OpenF1 race session for {row.circuit}"})
            print(f"{row.race_id} {row.circuit}: skipped (no session)")
            continue
        picks = forecast(predictions, row.race_id)
        if picks is None or "track" not in predictions:
            skipped.append({"race_id": row.race_id, "reason": "no APEX pre-race forecast"})
            print(f"{row.race_id} {row.circuit}: skipped (no forecast)")
            continue
        try:
            model = build_track(row.race_id, row.circuit, int(session["session_key"]), predictions)
        except LookupError as error:
            skipped.append({"race_id": row.race_id, "reason": str(error)})
            print(f"{row.race_id} {row.circuit}: skipped ({error})")
            continue
        race = predictions[predictions["race_id"] == row.race_id]
        tracks.append({
            "id": row.circuit,
            "race_id": row.race_id,
            "name": name,
            "race_name": str(race.iloc[0]["track"]),
            **model,
            "forecast": picks,
        })
        print(f"{row.race_id} {row.circuit}: {model['length_m']} m, {model['elevation_m']} m up, "
              f"{len(model['corners'])} corners")

    output = {
        "source": "OpenF1 car positions, one race lap",
        "height_exaggeration": HEIGHT_EXAGGERATION,
        "tracks": tracks,
        "skipped": skipped,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {len(tracks)} tracks, {len(skipped)} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

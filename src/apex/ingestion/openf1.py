"""Tyre stints from the OpenF1 API (https://openf1.org, no account, 2023 on).

Jolpica has lap times and pit stops but no tyre compounds; OpenF1 has each
driver's stints (compound, first and last lap, tyre age at fitting). Responses
for finished sessions never change, so they are cached on disk.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

BASE_URL = "https://api.openf1.org/v1"
USER_AGENT = "apex-f1-research"
CACHE_DIR = os.environ.get("APEX_OPENF1_CACHE", "data/raw/openf1")
MIN_INTERVAL_S = float(os.environ.get("APEX_OPENF1_INTERVAL", "0.5"))
_last_request = 0.0


def _cache_file(endpoint: str, params: dict) -> Path | None:
    if not CACHE_DIR:
        return None
    key = "_".join(f"{name}-{params[name]}" for name in sorted(params))
    return Path(CACHE_DIR) / endpoint / f"{key}.json"


def fetch(endpoint: str, retries: int = 4, cache_empty: bool = False, **params) -> list[dict]:
    """GET ``/v1/<endpoint>?<params>``, cached. Empty answers are not cached
    unless ``cache_empty`` (data may not be published yet)."""
    global _last_request
    cache = _cache_file(endpoint, params)
    if cache is not None and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    url = f"{BASE_URL}/{endpoint}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries + 1):
        wait = MIN_INTERVAL_S - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            if error.code == 404:
                data = []
                break
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        time.sleep(2.0 * 2**attempt)
    if not isinstance(data, list):
        raise ValueError(f"unexpected OpenF1 answer for {url}: {str(data)[:200]}")
    if cache is not None and (data or cache_empty):
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Write aside and rename, so an interrupted run never leaves half a file.
        partial = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(data), encoding="utf-8")
        partial.replace(cache)
    return data


def race_sessions(year: int) -> pd.DataFrame:
    """Grand Prix race sessions of a season (sprints excluded), in date order."""
    rows = fetch("sessions", year=year, session_name="Race")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame[~frame.get("is_cancelled", pd.Series(False, index=frame.index)).fillna(False).astype(bool)]
    frame["date_start"] = pd.to_datetime(frame["date_start"], utc=True)
    return frame.sort_values("date_start").reset_index(drop=True)


def stints(session_key: int) -> pd.DataFrame:
    """One row per driver stint: driver code, stint number, laps, compound, tyre age at fitting."""
    drivers = {
        int(row["driver_number"]): row.get("name_acronym")
        for row in fetch("drivers", session_key=session_key)
        if row.get("driver_number") is not None
    }
    frame = pd.DataFrame(fetch("stints", session_key=session_key))
    columns = ["driver", "stint", "lap_start", "lap_end", "compound", "tyre_age_at_start"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["driver"] = frame["driver_number"].astype(int).map(drivers)
    frame = frame.rename(columns={"stint_number": "stint"})
    frame["compound"] = frame["compound"].fillna("UNKNOWN").astype(str).str.upper()
    return frame[columns].sort_values(["driver", "stint"]).reset_index(drop=True)


__all__ = ["fetch", "race_sessions", "stints"]

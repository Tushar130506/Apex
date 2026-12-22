#!/usr/bin/env python
"""Download real lap data -> data/processed/laps_<year>.parquet (one file per season).
  python scripts/build_dataset.py season 2023 2024 2025 2026
  python scripts/build_dataset.py season 2026 --sessions all      # practice and qualifying too
  python scripts/build_dataset.py season 2024 --max-events 3      # quick trial
  python scripts/build_dataset.py race 2024 Monza                 # -> laps_2024_Monza.parquet
  python scripts/build_dataset.py cache 2018 2019 2020 --sessions all --telemetry

--source auto (default) uses FastF1 when it returns laps, otherwise OpenF1,
which needs no account and starts in 2023. Downloads are cached, so running
the same command again resumes."""
import argparse, http.client, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from apex.schemas.contracts import quality_report, validate_laps

FIRST_OPENF1 = 2023


class Unavailable(RuntimeError):
    """Laps could not be had; the message is for the user."""


def _short(text: object) -> str:
    return " ".join(str(text).split())[:200]


def _openf1(call, what: str) -> pd.DataFrame:
    try:
        return call()
    except (OSError, http.client.HTTPException) as error:   # OSError covers URLError, HTTPError and timeouts
        raise Unavailable(f"{what}: no answer from OpenF1 or Jolpica ({_short(error)}). "
                          "Check the connection and run the same command again; it resumes.") from error
    except ValueError as error:
        raise Unavailable(f"{what}: {_short(error)}") from error


def season_table(year: int, source: str, sessions: str, max_events: int | None, state: dict) -> pd.DataFrame:
    has_openf1 = year >= FIRST_OPENF1
    if source != "openf1" and not (source == "auto" and has_openf1 and state.get("fastf1_refuses")):
        from apex.ingestion.fastf1_loader import season_laps
        fallback = source == "auto" and has_openf1
        laps, failures, stopped = season_laps(year, sessions, max_events=max_events,
                                              max_failures=1 if fallback else 2)
        if not stopped and (not failures or not fallback):
            for failure in failures:
                print(f"skip {_short(failure)}")
            return laps
        reason = _short(failures[-1])
        if not fallback:
            hint = ("Set F1_USERNAME and F1_PASSWORD"
                    + (", or use --source openf1." if has_openf1 else f"; OpenF1 starts in {FIRST_OPENF1}."))
            raise Unavailable(f"{year}: FastF1 stopped, nothing written ({reason}). {hint}")
        state["fastf1_refuses"] = laps.empty
        print(f"{year}: FastF1 did not return all laps ({reason}); using OpenF1 instead.")
    if not has_openf1:
        raise Unavailable(f"{year}: OpenF1 starts in {FIRST_OPENF1}; earlier seasons need FastF1.")
    from apex.ingestion.openf1_laps import ALL_SESSIONS, load_season
    names = ALL_SESSIONS if sessions == "all" else ("Race",)
    return _openf1(lambda: load_season(year, names, max_events), str(year))


def race_table(year: int, event: str, session: str, source: str) -> pd.DataFrame:
    if source != "openf1":
        from apex.ingestion.fastf1_loader import failure_reason, load_session
        try:
            import fastf1
            fastf1.set_log_level("CRITICAL")
            return load_session(year, int(event) if event.isdigit() else event, session)
        except Exception as error:  # noqa: BLE001 - the feed fails in many ways
            reason = _short(failure_reason(error))
            if source == "fastf1" or year < FIRST_OPENF1:
                raise Unavailable(f"{year} {event}: FastF1 returned no laps ({reason}). "
                                  f"OpenF1 covers {FIRST_OPENF1} on.") from error
            print(f"{year} {event}: FastF1 returned no laps ({reason}); using OpenF1 instead.")
    from apex.ingestion.openf1_laps import resolve_round, session_laps
    return _openf1(lambda: session_laps(year, resolve_round(year, event), session), f"{year} {event}")


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Validate, write aside, then replace: a stopped run never leaves half a table."""
    validate_laps(df)
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(partial)
        os.replace(partial, path)
    except PermissionError as error:
        raise Unavailable(f"cannot replace {path}; close the program that has it open") from error
    finally:
        partial.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/processed")
    sub = ap.add_subparsers(dest="kind", required=True)
    r = sub.add_parser("race"); r.add_argument("year", type=int); r.add_argument("event"); r.add_argument("session", default="R", nargs="?")
    s = sub.add_parser("season"); s.add_argument("years", type=int, nargs="+"); s.add_argument("--max-events", type=int)
    s.add_argument("--sessions", choices=("race-only", "all"), default="race-only")
    for command in (r, s):
        command.add_argument("--source", choices=("auto", "fastf1", "openf1"), default="auto")
    c = sub.add_parser("cache"); c.add_argument("years", type=int, nargs="+")
    c.add_argument("--sessions", choices=("race-only", "all"), default="all")
    c.add_argument("--telemetry", action="store_true")
    c.add_argument("--include-testing", action="store_true")
    c.add_argument("--cache-dir", default=".fastf1-cache")
    a = ap.parse_args(argv)
    if a.kind == "cache":
        from apex.ingestion.fastf1_loader import download_cache
        records = download_cache(a.years, cache_dir=a.cache_dir, sessions=a.sessions,
                                 telemetry=a.telemetry, include_testing=a.include_testing)
        failed = sum(record["status"] == "failed" for record in records)
        print(f"cached {len(records) - failed}/{len(records)} sessions; {failed} failed")
        return 0
    state: dict = {}
    if a.kind == "race":
        jobs = [(f"laps_{a.year}_{a.event}", lambda: race_table(a.year, a.event, a.session, a.source))]
    else:
        jobs = [(f"laps_{y}", lambda y=y: season_table(y, a.source, a.sessions, a.max_events, state)) for y in a.years]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = 0
    for name, load in jobs:   # each season is saved before the next one starts
        try:
            df = load()
            if df.empty:
                print(f"{name}: no data"); continue
            write_table(df, out / f"{name}.parquet")
        except Unavailable as error:
            print(error, file=sys.stderr); problems += 1; continue
        print(name); print(quality_report(df))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

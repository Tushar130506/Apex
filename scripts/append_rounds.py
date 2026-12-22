#!/usr/bin/env python
"""Add finished rounds to the feature table, without rebuilding it.

  python scripts/append_rounds.py --dry-run          # what would be added
  python scripts/append_rounds.py                    # this season
  python scripts/append_rounds.py --season 2026 --verify 17 18 19

The table is normally built from FastF1 laps of every season since 2018
(``scripts/rebuild_data.py``), which needs an F1 account. This script adds the
rounds that are missing after its last race from laps and results that need
none: OpenF1 laps (2023 on) and Jolpica classifications. The features come
from the functions ``scripts/walk_forward_winner.py`` uses, and the history of
earlier races comes from the table's own rows. Existing rows are never
changed, a round already in the table is skipped, and the file is replaced in
one step.

Official results also go to ``data/manual/<race_id>.csv``, and sprints to
``data/manual/sprint_results_<season>.csv``, where those lack them.

``--verify`` recomputes rounds already in the table as if they were missing
and compares every column with the stored value. It writes nothing.
"""
from __future__ import annotations

import argparse
import http.client
from datetime import date
import os
from pathlib import Path
import sys
import urllib.error

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import canonical_team, circuit_key, race_order
from apex.features.winner_features import (
    PRE_RACE_SESSIONS,
    attach_race_results,
    build_pre_race_features,
    build_race_safety_summary,
)
from apex.ingestion import jolpica, openf1_laps
from apex.ingestion.race_results import result_rows
from apex.schemas.contracts import validate_laps

MANUAL_COLUMNS = [
    "race_id", "track", "driver", "team", "grid_position", "finish_position", "status", "qualifying_best_lap_s",
]
SAFETY_RATES = {
    "prior_track_safety_car_lap_rate": "safety_car_lap_rate",
    "prior_track_neutralized_lap_rate": "neutralized_lap_rate",
}
HISTORY_COLUMNS = [
    "race_id", "season", "track", "driver", "team", "grid_position", "finish_position", "classified", "points", "status",
]


# --- official results ---------------------------------------------------------

def classification(race: dict, track: str, event_type: str = "race") -> pd.DataFrame:
    """A Jolpica race object as rows of ``result_rows``; ``source_points`` are the official points."""
    rows = race["SprintResults" if event_type == "sprint" else "Results"]
    table = pd.DataFrame({
        "Abbreviation": [row["Driver"].get("code") or row["Driver"]["driverId"][:3].upper() for row in rows],
        "Position": [row["position"] for row in rows],
        "ClassifiedPosition": [row["positionText"] for row in rows],
        "GridPosition": [row["grid"] for row in rows],
        "Status": [row["status"] for row in rows],
        "Points": [row["points"] for row in rows],
        "TeamName": [row["Constructor"]["name"] for row in rows],
    })
    frame = pd.DataFrame(result_rows(table, int(race["season"]), int(race["round"]), track, event_type))
    number = ["finish_position", "grid_position", "points", "derived_points", "source_points"]
    frame[number] = frame[number].astype(float)
    return frame


def official_results(season: int, round_number: int, track: str) -> pd.DataFrame:
    """Race classification of one round; empty until it is published."""
    # By round, not by season: a cached season-wide list would never gain new rounds.
    found = jolpica.races(f"{season}/{round_number}/results")
    return classification(found[0], track) if found else pd.DataFrame()


def write_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        if path.suffix == ".parquet":
            frame.to_parquet(partial, index=False)
        else:
            frame.to_csv(partial, index=False, encoding="utf-8")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def write_manual(results: pd.DataFrame, folder: Path) -> Path | None:
    """``data/manual/<race_id>.csv`` in the ``--extra-results`` format, unless it exists."""
    race_id = str(results["race_id"].iloc[0])
    path = folder / f"{race_id}.csv"
    if path.exists():
        return None
    season, round_number = (int(part) for part in race_id.split("_"))
    rows = results.assign(team=canonical_team(results["team"])).sort_values("finish_position")
    times = jolpica.qualifying(season, round_number)
    if times.empty:
        rows["qualifying_best_lap_s"] = np.nan
    else:
        rows = rows.merge(times[["driver", "qualifying_best_lap_s"]], on="driver", how="left", validate="one_to_one")
    write_atomic(rows[MANUAL_COLUMNS], path)
    return path


def missing_sprints(season: int, rounds: list[int], tracks: dict[int, str], path: Path) -> pd.DataFrame:
    """Sprint classifications of ``rounds`` that the season's sprint file does not hold yet."""
    held = set(pd.read_csv(path)["race_id"]) if path.exists() else set()
    calendar = {int(race["round"]): race for race in jolpica.races(str(season))}
    frames = []
    for number in rounds:
        if "Sprint" not in calendar.get(number, {}) or f"{season}_{number}" in held:
            continue
        found = jolpica.races(f"{season}/{number}/sprint")
        if found:
            frames.append(classification(found[0], tracks[number], "sprint"))
        else:
            print(f"WARNING: the sprint of {season} round {number} has no published result yet")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- features -----------------------------------------------------------------

def rounds_to_add(table: pd.DataFrame, calendar: pd.DataFrame, season: int) -> list[int]:
    """Rounds of ``calendar`` after the table's last race.

    A gap before the last race cannot be filled here: later rows would keep a
    history without it. That needs a rebuild.
    """
    last = int(race_order(table["race_id"]).max())
    held = set(table["race_id"])
    rounds = sorted(calendar["round"].unique().tolist())
    gaps = [r for r in rounds if season * 100 + r < last and f"{season}_{r}" not in held]
    if gaps:
        print(f"WARNING: rounds {gaps} of {season} are missing before the table's last race; "
              "only a full rebuild (scripts/rebuild_data.py) can add them")
    return [int(r) for r in rounds if season * 100 + r > last]


def prior_safety_rates(table: pd.DataFrame, race: pd.DataFrame, race_laps) -> dict[str, float]:
    """Mean safety-car and neutralised lap rates of the circuit's earlier races.

    A stored value is the mean over the n races before it under the same event
    name (the table was built when circuits were matched by name). The next
    value is therefore ``(n * stored + rate of that race) / (n + 1)``, which
    needs the laps of the circuit's latest race only. ``race_laps(race_id)``
    returns those, or None when they cannot be had; the stored value is then
    carried forward unchanged.
    """
    both = pd.concat([table[["race_id", "track"]], race[["race_id", "track"]]], ignore_index=True)
    races = both.assign(circuit=circuit_key(both), order=race_order(both["race_id"])).drop_duplicates("race_id")
    target = races[races["race_id"].eq(race["race_id"].iloc[0])].iloc[0]
    earlier = races[races["circuit"].eq(target["circuit"]) & (races["order"] < target["order"])]
    if earlier.empty:
        return {column: np.nan for column in SAFETY_RATES}
    latest = earlier.sort_values("order").iloc[-1]
    stored = table[table["race_id"].eq(latest["race_id"])].iloc[0]
    count = int((races["track"].eq(latest["track"]) & (races["order"] < latest["order"])).sum())
    laps = race_laps(str(latest["race_id"]))
    if laps is None or laps.empty:
        print(f"WARNING: no race laps for {latest['race_id']}; its safety-car rate is left out of the average")
        return {column: float(stored[column]) for column in SAFETY_RATES}
    summary = build_race_safety_summary(laps).iloc[0]
    values = {}
    for column, rate in SAFETY_RATES.items():
        before = float(stored[column])
        n = 0 if np.isnan(before) else count
        values[column] = ((0.0 if n == 0 else before * n) + float(summary[rate])) / (n + 1)
    return values


def race_rows(table: pd.DataFrame, laps: pd.DataFrame, results: pd.DataFrame, race_laps) -> pd.DataFrame:
    """Table rows of one race from its pre-race laps, its results and the rows of earlier races.

    Safe against leakage as long as ``table`` holds only races before this one.
    """
    order = race_order(results["race_id"]).unique()
    if len(order) != 1 or int(race_order(table["race_id"]).max()) >= int(order[0]):
        raise ValueError("results must be one race, later than every race in the table")
    features = build_pre_race_features(validate_laps(laps))
    if features["race_id"].nunique() != 1 or features["race_id"].iloc[0] != results["race_id"].iloc[0]:
        raise ValueError("laps and results must be of the same race")
    for column, value in prior_safety_rates(table, features, race_laps).items():
        features[column] = value
    # The stored table holds 0.0 for every race, wet ones included: the FastF1
    # laps it was built from had no rainfall column. The model has therefore
    # only ever seen a constant, and a real value would be an input it was not
    # trained on. The true fraction is a candidate for a full rebuild. It stays
    # missing where the driver has no practice laps, as in the stored rows.
    features["practice_wet_lap_fraction"] = features["practice_wet_lap_fraction"].where(
        features["practice_wet_lap_fraction"].isna(), 0.0)
    # Likewise every stored row says classified, retirements too, and the finish
    # and DNF rates follow from that; reliability is read from ``status``.
    new = results.assign(team=canonical_team(results["team"]), points=results["source_points"], classified=True)
    history = pd.concat([table[HISTORY_COLUMNS], new[HISTORY_COLUMNS]], ignore_index=True)
    rows = attach_race_results(features, history)
    lost = sorted(set(results["driver"]) - set(rows["driver"]))
    if lost:
        print(f"WARNING: {results['race_id'].iloc[0]}: no valid practice or qualifying laps for {lost}; "
              "they get no row, as in a full build")
    if rows["winner"].sum() != 1:
        raise ValueError(f"{results['race_id'].iloc[0]}: the winner has no row")
    absent = [column for column in table.columns if column not in rows]
    if absent:
        raise ValueError(f"columns of the table that were not computed: {absent}")
    return rows[list(table.columns)].astype(table.dtypes.to_dict()).reset_index(drop=True)


def appended(table: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """``table`` with ``rows`` below it; raises if a stored value or type would change."""
    if set(rows["race_id"]) & set(table["race_id"]):
        raise ValueError("race already in the table")
    combined = pd.concat([table, rows], ignore_index=True)
    pd.testing.assert_frame_equal(combined.iloc[: len(table)], table.reset_index(drop=True), check_exact=True)
    return combined


def compare(stored: pd.DataFrame, computed: pd.DataFrame, tolerance: float = 1e-9) -> pd.DataFrame:
    """Per column: rows that agree, and the largest difference."""
    merged = stored.merge(computed, on=["race_id", "driver"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = merged[merged["_merge"].eq("both")]
    rows = []
    for column in stored.columns.drop(["race_id", "driver"]):
        a, b = both[f"{column}_a"], both[f"{column}_b"]
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            gap = (a.astype(float) - b.astype(float)).abs()
            same = gap.le(tolerance) | (a.isna() & b.isna())
            largest = float(gap.max())
        else:
            same, largest = a.eq(b) | (a.isna() & b.isna()), np.nan
        rows.append({"column": column, "rows": len(both), "equal": int(same.sum()), "max_difference": largest})
    result = pd.DataFrame(rows)
    result.attrs["unmatched"] = int(merged["_merge"].ne("both").sum())
    return result


# --- OpenF1 laps --------------------------------------------------------------

def pre_race_laps(season: int, round_number: int, calendar: pd.DataFrame, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Practice and qualifying laps of one round. Qualifying is required, a lost practice is not."""
    names = [name for name in calendar.loc[calendar["round"].eq(round_number), "session_name"]
             if name in PRE_RACE_SESSIONS and name not in skip]
    frames = []
    for name in names:
        try:
            frames.append(openf1_laps.session_laps(season, round_number, name))
        except ValueError as error:   # no laps: a cancelled session
            if name == "Qualifying":
                raise
            print(f"WARNING: {error}")
    if not frames:
        raise ValueError(f"no practice or qualifying laps for {season} round {round_number}")
    return pd.concat(frames, ignore_index=True)


def race_laps(race_id: str) -> pd.DataFrame | None:
    season, round_number = (int(part) for part in race_id.split("_"))
    if season < openf1_laps.FIRST_SEASON:
        return None
    try:
        return openf1_laps.session_laps(season, round_number, "Race")
    except ValueError as error:
        print(f"WARNING: {error}")
        return None


def verify(table: pd.DataFrame, season: int, rounds: list[int], calendar: pd.DataFrame,
           skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Recompute stored rounds from the rows before each, and compare."""
    parts = []
    for number in rounds:
        race_id = f"{season}_{number}"
        stored = table[table["race_id"].eq(race_id)]
        if stored.empty:
            raise ValueError(f"{race_id} is not in the table")
        before = table[race_order(table["race_id"]) < season * 100 + number]
        track = calendar.loc[calendar["round"].eq(number), "track"].iloc[0]
        computed = race_rows(before, pre_race_laps(season, number, calendar, skip),
                             official_results(season, number, track), race_laps)
        found = compare(stored, computed)
        if found.attrs["unmatched"]:
            print(f"{race_id}: {found.attrs['unmatched']} drivers in one table only")
        parts.append(found.assign(race_id=race_id))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--manual", default="data/manual")
    parser.add_argument("--dry-run", action="store_true", help="compute and show the new rows; write nothing")
    parser.add_argument("--verify", type=int, nargs="+", metavar="ROUND", help="recompute stored rounds and compare")
    parser.add_argument("--skip-sessions", nargs="+", default=(), metavar="SESSION",
                        help='with --verify, leave sessions out, e.g. "Practice 3"')
    args = parser.parse_args()
    if args.skip_sessions and not args.verify:
        parser.error("--skip-sessions only goes with --verify")
    path, manual = Path(args.features), Path(args.manual)
    table = pd.read_parquet(path)
    try:
        calendar = openf1_laps.season_sessions(args.season)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read the {args.season} calendar: {error}")

    if args.verify:
        found = verify(table, args.season, args.verify, calendar, tuple(args.skip_sessions))
        different = found[found["equal"] < found["rows"]]
        print(different.to_string(index=False) if not different.empty else "no differences")
        for race_id, group in found.groupby("race_id", sort=False):
            exact = int((group["equal"] == group["rows"]).sum())
            print(f"{race_id}: {exact} of {len(group)} columns equal in every row")
        return

    added, tracks, everything = [], {}, table
    for number in rounds_to_add(table, calendar, args.season):
        sessions = calendar[calendar["round"].eq(number)]
        race = sessions[sessions["session_name"].eq("Race")].iloc[0]
        if race["date_end"] + openf1_laps.PUBLISH_MARGIN > openf1_laps._now():
            break
        label = f"{args.season} round {number} {race['track']}"
        try:
            results = official_results(args.season, number, race["track"])
            if results.empty:
                print(f"{label}: no published classification yet; stopping here")
                break
            rows = race_rows(everything, pre_race_laps(args.season, number, calendar), results, race_laps)
        except (OSError, ValueError) as error:
            # Later rounds need this one in their history, so they wait too.
            print(f"{label}: cannot be added: {error}")
            break
        everything = appended(everything, rows)
        added.append(results)
        tracks[number] = race["track"]
        winner = rows.loc[rows["winner"].eq(1), "driver"].iloc[0]
        print(f"{label}: {len(rows)} drivers, winner {winner}, practice sessions {rows['practice_sessions'].max()}, "
              f"safety-car history {rows['prior_track_safety_car_lap_rate'].iloc[0]:.4f}")
    if not added:
        print(f"nothing to add for {args.season}; the table ends at {table.iloc[race_order(table['race_id']).argmax()]['race_id']}")
        return
    sprint_file = manual / f"sprint_results_{args.season}.csv"
    sprints = missing_sprints(args.season, list(tracks), tracks, sprint_file)
    print(f"{len(sprints)} sprint rows to add to {sprint_file}")
    if args.dry_run:
        print(f"dry run: {len(everything) - len(table)} rows for {len(added)} race(s) not written")
        return
    for results in added:
        written = write_manual(results, manual)
        if written:
            print(f"wrote {written}")
    if not sprints.empty:
        old = [pd.read_csv(sprint_file)] if sprint_file.exists() else []
        write_atomic(pd.concat([*old, sprints], ignore_index=True), sprint_file)
    write_atomic(everything, path)
    print(f"wrote {path}: {len(table)} -> {len(everything)} rows, {everything['race_id'].nunique()} races")


if __name__ == "__main__":
    try:
        main()
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
        raise SystemExit(f"No answer from the results or lap-time service ({error}). Nothing was lost: check the "
                         "internet connection, or wait an hour if it says 429, and run the same command again.")

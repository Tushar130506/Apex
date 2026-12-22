#!/usr/bin/env python
"""Final championship standings of a finished season, checked against the official ones.

  python scripts/final_standings.py --season 2026

Points are worked out from finishing positions with the project's own scoring
code (``apex.models.points``): races from the feature table, sprints from
``data/manual/sprint_results_<season>.csv``. Equal points are separated by
countback of Grand Prix results. The totals are compared with Jolpica's
driver and constructor standings after the last round, and every difference is
reported. Writes ``runs/season_final_<season>/``; the stored season forecast
is left alone.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, "src")
from apex.features.form_features import canonical_team, race_order
from apex.models.points import aggregate_championship_points, derive_points


def season_results(table: pd.DataFrame, sprints: pd.DataFrame, season: int) -> pd.DataFrame:
    """Race and sprint rows of one season with ``derived_points``."""
    columns = ["race_id", "season", "driver", "team", "finish_position", "classified"]
    races = table.loc[table["season"].eq(season), columns].assign(event_type="race")
    parts = [races]
    if not sprints.empty:
        rows = sprints.loc[sprints["season"].eq(season), columns].assign(event_type="sprint")
        unknown = set(rows["race_id"]) - set(races["race_id"])
        if unknown:
            raise ValueError(f"sprints at rounds that are not in the table: {sorted(unknown)}")
        parts.append(rows)
    results = pd.concat(parts, ignore_index=True)
    results["team"] = canonical_team(results["team"])
    return derive_points(results)


def standings(results: pd.DataFrame, key: str) -> pd.DataFrame:
    """position, ``key``, points and wins, with ties split by countback."""
    points = aggregate_championship_points(results)[0 if key == "driver" else 1]
    races = results[results["event_type"].eq("race")]
    finishes = races.groupby([key, "finish_position"]).size().unstack(fill_value=0)
    finishes = finishes.reindex(columns=range(1, int(finishes.columns.max()) + 1), fill_value=0)
    countback = {name: tuple(row) for name, row in zip(finishes.index, finishes.to_numpy().tolist())}
    ranks = sorted(points[key], key=lambda name: (points.set_index(key)["points"][name], countback[name]), reverse=True)
    table = points.set_index(key).loc[ranks].reset_index()
    table.insert(0, "position", range(1, len(table) + 1))
    table["wins"] = [countback[name][0] for name in table[key]]
    return table


def official_standings(season: int, round_number: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jolpica's standings after a round (asked for by round: a season-wide answer is cached and would go stale)."""
    from apex.ingestion import jolpica

    def rows(kind: str) -> list[dict]:
        lists = jolpica.fetch(f"{season}/{round_number}/{kind}")["StandingsTable"]["StandingsLists"]
        if not lists:
            raise ValueError(f"no {kind} for {season} round {round_number}")
        return lists[0]["DriverStandings" if kind == "driverstandings" else "ConstructorStandings"]

    def frame(kind: str, key: str, name) -> pd.DataFrame:
        found = rows(kind)
        # A driver without a classified result has no position, only the text "-".
        return pd.DataFrame({key: [name(row) for row in found],
                             "official_position": [pd.to_numeric(row.get("position"), errors="coerce") for row in found],
                             "official_points": [float(row["points"]) for row in found],
                             "official_wins": [int(row["wins"]) for row in found]})

    drivers = frame("driverstandings", "driver",
                    lambda row: row["Driver"].get("code") or row["Driver"]["driverId"][:3].upper())
    teams = frame("constructorstandings", "team", lambda row: row["Constructor"]["name"])
    teams["team"] = canonical_team(teams["team"])
    return drivers, teams


def check(ours: pd.DataFrame, official: pd.DataFrame, key: str) -> tuple[pd.DataFrame, list[dict]]:
    """Our table with the official columns, and the rows that differ."""
    joined = ours.merge(official, on=key, how="outer", validate="one_to_one").sort_values("position")
    same = pd.Series(True, index=joined.index)
    for column in ("position", "points", "wins"):
        same &= joined[column].eq(joined[f"official_{column}"])
    different = joined[~same].astype(object)
    return joined, different.where(different.notna(), None).to_dict("records")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument("--features", default="runs/walk_forward_championship/input_features.parquet")
    parser.add_argument("--sprints", default=None, help="default data/manual/sprint_results_<season>.csv")
    parser.add_argument("--out", default=None, help="default runs/season_final_<season>")
    args = parser.parse_args()
    from apex.ingestion import jolpica

    table = pd.read_parquet(args.features)
    calendar = jolpica.races(str(args.season))
    held = set(table["race_id"])
    missing = [f"{args.season}_{race['round']}" for race in calendar if f"{args.season}_{race['round']}" not in held]
    if missing or not calendar:
        raise SystemExit(f"the {args.season} season is not complete in the table; missing: {missing or 'all rounds'}")
    path = Path(args.sprints or f"data/manual/sprint_results_{args.season}.csv")
    sprints = pd.read_csv(path) if path.exists() else pd.DataFrame()
    planned = {f"{args.season}_{race['round']}" for race in calendar if "Sprint" in race}
    absent = planned - (set(sprints["race_id"]) if not sprints.empty else set())
    if absent:
        raise SystemExit(f"sprint results missing for {sorted(absent)}; expected in {path}")

    results = season_results(table, sprints, args.season)
    last = int(race_order(results["race_id"]).max()) % 100
    output = Path(args.out or f"runs/season_final_{args.season}")
    summary = {"season": args.season, "races": int(results.loc[results["event_type"].eq("race"), "race_id"].nunique()),
               "sprints": len(planned), "source": "finishing positions scored by apex.models.points"}
    output.mkdir(parents=True, exist_ok=True)
    for name, key, official in zip(("drivers", "constructors"), ("driver", "team"), official_standings(args.season, last)):
        joined, different = check(standings(results, key), official, key)
        if key == "driver":
            teams = (results.assign(_order=race_order(results["race_id"])).sort_values("_order", kind="stable")
                     .drop_duplicates("driver", keep="last").set_index("driver")["team"])
            joined.insert(2, "team", joined["driver"].map(teams))
        joined.to_csv(output / f"{name}.csv", index=False)
        summary[f"{name[:-1]}_champion"] = str(joined[key].iloc[0])
        summary[f"{name}_checked"] = len(joined)
        summary[f"{name}_different_from_official"] = different
        print(joined.to_string(index=False), "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

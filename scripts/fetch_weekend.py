#!/usr/bin/env python
"""Write the entry list for a race once qualifying is published.

  python scripts/fetch_weekend.py --race-id 2026_22
  python scripts/fetch_weekend.py --race-id 2026_22 --grid ANT=6 LEC=20

Writes ``data/manual/<race_id>_grid.csv`` (driver, team, grid_position,
qualifying_best_lap_s) for ``predict_race.py --entries``. The grid is the
qualifying order; grid penalties are announced separately, so pass them with
``--grid DRIVER=SLOT`` (the other cars then close up around them), or
``--grid DRIVER=PIT`` for a pit-lane start (written as grid 0, which the
model places behind the whole field).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, "src")
from apex.ingestion.jolpica import qualifying
from apex.weekend import PIT_LANE, grid_table, parse_grid, starting_grid  # noqa: F401  (re-exported)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race-id", required=True, help="YYYY_round")
    parser.add_argument("--grid", nargs="*", default=[], help="penalties as DRIVER=SLOT or DRIVER=PIT, e.g. ANT=6 LEC=PIT")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    season, round_number = (int(part) for part in args.race_id.split("_"))
    entries = qualifying(season, round_number)
    if entries.empty:
        raise SystemExit(f"no qualifying published yet for {args.race_id}")
    try:
        overrides = parse_grid(args.grid)
    except ValueError as error:
        parser.error(str(error))
    try:
        entries["grid_position"] = starting_grid(entries, overrides)
    except ValueError as error:
        parser.error(str(error))
    out = Path(args.out or f"data/manual/{args.race_id}_grid.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table = grid_table(entries)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}; grid = qualifying order" + (f" with {len(overrides)} penalty change(s)" if overrides else ""))


if __name__ == "__main__":
    main()

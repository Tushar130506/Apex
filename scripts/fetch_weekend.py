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

import pandas as pd

sys.path.insert(0, "src")
from apex.ingestion.jolpica import qualifying


PIT_LANE = 0


def starting_grid(entries: pd.DataFrame, overrides: dict[str, int]) -> pd.Series:
    """Qualifying order with penalised cars moved to their slots.

    A slot of :data:`PIT_LANE` (0) is a pit-lane start: the car gets grid 0
    and the cars on the grid fill slots 1 to field size minus pit starters.
    """
    unknown = set(overrides) - set(entries["driver"])
    if unknown:
        raise ValueError(f"not in qualifying: {sorted(unknown)}")
    pit = {driver for driver, slot in overrides.items() if slot == PIT_LANE}
    placed = {driver: slot for driver, slot in overrides.items() if slot != PIT_LANE}
    on_grid = len(entries) - len(pit)
    slots = sorted(placed.values())
    if len(set(slots)) != len(slots) or not all(1 <= slot <= on_grid for slot in slots):
        raise ValueError(f"grid slots must be distinct and between 1 and {on_grid}")
    order = entries.sort_values("qualifying_position")["driver"]
    rest = iter(driver for driver in order if driver not in overrides)
    taken = {slot: driver for driver, slot in placed.items()}
    grid = {taken[slot] if slot in taken else next(rest): slot for slot in range(1, on_grid + 1)}
    grid.update({driver: PIT_LANE for driver in pit})
    return entries["driver"].map(grid)


def parse_grid(items: list[str]) -> dict[str, int]:
    """``["ANT=6", "LEC=pit"]`` -> ``{"ANT": 6, "LEC": 0}``."""
    overrides = {}
    for item in items:
        driver, sep, slot = item.partition("=")
        if not sep or not driver:
            raise ValueError(f"expected DRIVER=SLOT or DRIVER=PIT, got {item!r}")
        value = slot.strip().upper()
        overrides[driver.strip().upper()] = PIT_LANE if value == "PIT" else int(value)
    return overrides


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
    entries["grid_position"] = starting_grid(entries, overrides)
    out = Path(args.out or f"data/manual/{args.race_id}_grid.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table = entries.assign(_pit=entries["grid_position"].eq(PIT_LANE)).sort_values(["_pit", "grid_position"])[
        ["driver", "team", "grid_position", "qualifying_best_lap_s"]
    ]
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}; grid = qualifying order" + (f" with {len(overrides)} penalty change(s)" if overrides else ""))


if __name__ == "__main__":
    main()

"""Pace model from the committed race measurements in ``runs/``.

The same inputs that ``scripts/validate_strategy.py`` checked against real
strategies: a circuit's tyre wear and race progress (``runs/race_pace``) and
the compounds' pace and wear against MEDIUM (``runs/compound_pace``). The
validation used only races before each target; here every measured race
counts, since the call is about a race still to be run. The validation's two
tuned settings (wear scale, cost per stop) are left at neutral, because their
gain over the untuned simulator is not established (RACE_MODEL_REPORT.md).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.features.compound_pace import compound_table
from apex.features.race_pace import median_race
from apex.strategy.pace_model import ParametricPace

RUNS = Path(__file__).resolve().parents[3] / "runs"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def measured_circuits(runs: Path = RUNS) -> pd.DataFrame:
    """Circuits with measured races, plus how many of them have compound figures."""
    table = _read(Path(runs) / "race_pace" / "circuits.csv")
    if table.empty:
        return table
    compounds = _read(Path(runs) / "compound_pace" / "races.csv")
    counts = compounds["circuit"].value_counts() if not compounds.empty else pd.Series(dtype=int)
    table["compound_races"] = table["circuit"].map(counts).fillna(0).astype(int)
    columns = ["circuit", "track", "races", "compound_races", "progress_s_per_lap", "deg_at_20_laps_s"]
    return table[columns].sort_values("circuit").reset_index(drop=True)


def measured_pace(circuit: str | None = None, runs: Path = RUNS) -> ParametricPace:
    """Measured pace for a circuit, or the all-track median without one.

    Falls back to the built-in assumptions when a file is missing; the
    ``fit_provenance`` of the result says which parts were measured. Raises
    KeyError for a circuit that has no measured race.
    """
    runs = Path(runs)
    circuits, races = runs / "race_pace" / "circuits.csv", runs / "race_pace" / "races.csv"
    if circuit is not None and circuits.exists():
        pace = ParametricPace.for_circuit(str(circuits), circuit)
    elif circuit is None and races.exists():
        dry = pd.read_csv(races)
        dry = dry[~dry["mixed_conditions"].astype(bool)]
        middle = median_race(dry)
        pace = ParametricPace.from_race_pace(
            float(dry["progress_s_per_lap"].median()), float(middle["deg_s_per_lap"].mean()),
            float(middle["deg_quad_s_per_lap2"].mean()), provenance=f"race_pace:all_tracks:{len(dry)}races",
        )
    else:
        pace = ParametricPace()
    compounds = _read(runs / "compound_pace" / "races.csv")
    if compounds.empty:
        return pace
    found = compound_table(compounds, circuit)
    return pace.with_compounds(
        {"SOFT": found["offset_SOFT"], "HARD": found["offset_HARD"]},
        {"SOFT": found["deg_diff_SOFT"], "HARD": found["deg_diff_HARD"]},
        provenance=f"{pace.fit_provenance}+compounds:{found['races']}races",
    )


__all__ = ["measured_circuits", "measured_pace"]

"""Compound-specific dynamic tyre degradation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd



@dataclass(frozen=True)
class CompoundDegradation:
    """Linear and quadratic time loss by tyre compound and age."""

    coefficients: dict[str, tuple[float, float]]
    fallback: tuple[float, float] = (0.05, 0.001)

    def loss(self, compound: str, tyre_age: np.ndarray | float) -> np.ndarray:
        linear, quadratic = self.coefficients.get(compound.upper(), self.fallback)
        age = np.maximum(0.0, np.asarray(tyre_age, dtype=float))
        return linear * age + quadratic * age**2

    @classmethod
    def fit(
        cls, laps: pd.DataFrame, fuel_s_per_kg: float = 0.032, min_laps: int = 8
    ) -> "CompoundDegradation":
        """Linear and quadratic wear per compound, within stints.

        Fuel-corrected lap time is fitted on tyre age and age squared with a
        separate intercept for every stint (session, driver, stint when those
        columns exist, otherwise one intercept per compound), so circuits and
        drivers with different base pace do not show up as wear. One median-absolute-deviation outlier pass;
        both terms are floored at zero.
        """
        required = {"valid", "is_pit_lap", "compound", "tyre_age", "lap_time_s", "fuel_kg"}
        missing = required - set(laps.columns)
        if missing:
            raise ValueError(f"laps missing columns: {sorted(missing)}")
        clean = laps[
            laps["valid"].fillna(False).astype(bool)
            & ~laps["is_pit_lap"].fillna(False).astype(bool)
            & laps["compound"].notna()
        ].dropna(subset=["tyre_age", "lap_time_s", "fuel_kg"])
        keys = [column for column in ("session_id", "driver", "stint_id") if column in clean]
        rows: dict[str, tuple[float, float]] = {}
        for compound, group in clean.groupby(clean["compound"].astype(str).str.upper()):
            if len(group) < min_laps:
                continue
            frame = pd.DataFrame({
                "age": group["tyre_age"].to_numpy(float),
                "pace": (group["lap_time_s"] - fuel_s_per_kg * group["fuel_kg"]).to_numpy(float),
            })
            frame["age2"] = frame["age"] ** 2
            # One intercept per stint; with no stint columns, one for the compound.
            stint = group[keys].astype(str).agg("|".join, axis=1).to_numpy() if keys else np.zeros(len(group))
            frame = frame - frame.groupby(stint).transform("mean")
            x, y = frame[["age", "age2"]].to_numpy(), frame["pace"].to_numpy()
            if np.linalg.matrix_rank(x) < 2:
                continue
            beta, *_ = np.linalg.lstsq(x, y, rcond=None)
            residual = y - x @ beta
            mad = float(np.median(np.abs(residual - np.median(residual))))
            if mad > 0:
                keep = np.abs(residual - np.median(residual)) <= 3.0 * 1.4826 * mad
                if keep.sum() >= min_laps and np.linalg.matrix_rank(x[keep]) == 2:
                    beta, *_ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
            rows[compound] = (max(0.0, float(beta[0])), max(0.0, float(beta[1])))
        return cls(rows)

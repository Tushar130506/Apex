"""Monte Carlo finishing-order simulation from driver strengths.

The earlier version perturbed win probabilities with unvalidated tyre and
fuel noise and then drew one winner per simulation, which produced coarse,
tied and sometimes zero probabilities. Uncertainty about pace, tyres, fuel
and safety cars is already inside the fitted strengths (they are trained on
real finishing orders), so the simulation now does one job: draw complete
Plackett-Luce finishing orders and count where each driver ends up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from apex.models.plackett_luce import position_probabilities


SCORE_TYPES = ("log_strength", "win_probability")


def _log_strengths(scores: np.ndarray, score_type: str) -> np.ndarray:
    """Plackett-Luce log-strengths from scores of a stated type.

    Win probabilities map to ``log p``: under Plackett-Luce a driver's win
    chance is their strength over the field's, so the simulated win
    probabilities reproduce the inputs (normalised within each race).
    """
    if score_type not in SCORE_TYPES:
        raise ValueError(f"score_type must be one of {SCORE_TYPES}")
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if score_type == "win_probability":
        if (values < 0).any():
            raise ValueError("win probabilities must be non-negative")
        return np.log(np.clip(values, 1e-12, None))
    return values


def simulate_finish_distribution(
    data: pd.DataFrame, scores: np.ndarray, *, simulations: int = 20000, seed: int = 0,
    score_type: str = "log_strength",
) -> np.ndarray:
    """Return ``P[row, position]`` for every race in ``data``.

    ``score_type`` says what ``scores`` are: ``"log_strength"`` (the race
    model's strengths) or ``"win_probability"``. It is stated, not guessed,
    so one race's values cannot change how another race is read.
    """
    if simulations < 1:
        raise ValueError("simulations must be positive")
    if len(data) != len(scores):
        raise ValueError("data and scores must have the same length")
    strengths = _log_strengths(scores, score_type)
    sizes = data.groupby("race_id").size()
    matrix = np.zeros((len(data), int(sizes.max())))
    frame = data[["race_id"]].reset_index(drop=True)
    for offset, (_, positions) in enumerate(frame.groupby("race_id", sort=False).groups.items()):
        rows = np.asarray(list(positions), dtype=int)
        matrix[np.ix_(rows, np.arange(len(rows)))] = position_probabilities(
            strengths[rows], simulations=simulations, seed=seed + offset
        )
    return matrix


def monte_carlo_race_probabilities(
    data: pd.DataFrame, scores: np.ndarray, *, simulations: int = 20000, seed: int = 0,
    score_type: str = "log_strength",
) -> np.ndarray:
    """Mutually exclusive race-win probabilities (exact, strictly positive)."""
    return simulate_finish_distribution(
        data, scores, simulations=simulations, seed=seed, score_type=score_type
    )[:, 0]

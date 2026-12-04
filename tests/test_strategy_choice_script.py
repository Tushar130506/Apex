"""scripts/strategy_choice.py: evaluation protocol."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import strategy_choice  # noqa: E402


def recording_method(name, scored):
    """A method that predicts the base rate and records which rows it was scored on."""
    def fit(rows):
        return None

    def predict(state, rows):
        scored.setdefault(name, []).append(np.asarray(rows))
        return np.full((len(rows), 3), 1 / 3)

    return strategy_choice.Method(name, fit, predict)


def test_leave_one_season_out_never_scores_the_simulator_tuning_seasons():
    # The tuned simulator's single answer comes from settings chosen on 2024
    # (scripts/validate_strategy.py), so 2024 rows are in-sample for it.
    seasons = np.array([2024] * 4 + [2025] * 3 + [2026] * 2)
    y = np.zeros(len(seasons), dtype=int)
    scored = {}
    result = strategy_choice.leave_one_season_out(
        [recording_method("simulator, tuned single answer", scored)], y, seasons, tuned_seasons=[2024])
    rows = np.concatenate(scored["simulator, tuned single answer"])
    assert not np.isin(seasons[rows], [2024]).any()
    assert set(result) == {"2024", "2025", "2026"}
    assert result["2025"]["scored_seasons"] == [2026]
    assert result["2026"]["scored_seasons"] == [2025]
    assert result["2024"]["scored_seasons"] == [2025, 2026]
    assert result["2025"]["drivers"] == 2


def test_tuning_seasons_read_from_the_validation_summary(tmp_path):
    assert strategy_choice.tuning_seasons(tmp_path, [2024]) == [2024]
    (tmp_path / "summary.json").write_text('{"calibration_seasons": [2023, 2024]}', encoding="utf-8")
    assert strategy_choice.tuning_seasons(tmp_path, [2024]) == [2023, 2024]

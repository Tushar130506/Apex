"""Beta calibration of the places behind the winner (the adopted default; a temperature is the alternative)."""
import numpy as np
import pandas as pd
import pytest

from apex.features.form_features import build_order_features, race_order
from apex.models.plackett_luce import build_layout, win_probabilities
from apex.models.race_order import (
    MIN_CALIBRATION_RACES,
    beta_later_strengths,
    fit_beta_map,
    walk_forward_order,
)
from test_race_order import _table


def _softmax_by_race(race_id: np.ndarray, values: np.ndarray) -> np.ndarray:
    return win_probabilities(pd.Series(race_id), values)


def test_identity_map_reproduces_the_plain_softmax():
    rng = np.random.default_rng(0)
    race_id = np.repeat(["r1", "r2", "r3"], 7)
    raw = rng.normal(scale=2.0, size=len(race_id))
    mapped = beta_later_strengths(raw, race_id, 1.0, 0.0)
    np.testing.assert_allclose(
        _softmax_by_race(race_id, mapped), _softmax_by_race(race_id, raw), atol=1e-9
    )


def _synthetic_history(a: float, b: float, races: int, drivers: int, seed: int) -> pd.DataFrame:
    """Winner drawn from the raw softmax, places behind from the known beta map."""
    rng = np.random.default_rng(seed)
    frames = []
    for number in range(races):
        raw = rng.normal(scale=1.5, size=drivers)
        race_id = np.full(drivers, f"r{number:05d}")
        later = beta_later_strengths(raw, race_id, a, b)
        winner = np.argmax(raw + rng.gumbel(size=drivers))
        keys = later + rng.gumbel(size=drivers)
        keys[winner] = np.inf
        finish = np.empty(drivers)
        finish[np.argsort(-keys, kind="stable")] = np.arange(1, drivers + 1)
        frames.append(pd.DataFrame({"race_id": race_id, "raw_strength": raw, "finish_position": finish}))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("a, b", [(1.6, -0.8), (0.7, 0.5)])
def test_fit_recovers_a_known_map(a, b):
    history = _synthetic_history(a, b, races=3000, drivers=10, seed=1)
    layout = build_layout(history["race_id"], history["finish_position"])
    fitted_a, fitted_b = fit_beta_map(
        history["raw_strength"].to_numpy(), history["race_id"].to_numpy(), layout
    )
    assert fitted_a == pytest.approx(a, abs=0.15)
    assert fitted_b == pytest.approx(b, abs=0.25)


def test_short_history_is_shrunk_towards_the_identity():
    history = _synthetic_history(2.0, -1.5, races=15, drivers=10, seed=2)
    layout = build_layout(history["race_id"], history["finish_position"])
    a, b = fit_beta_map(history["raw_strength"].to_numpy(), history["race_id"].to_numpy(), layout)
    long = _synthetic_history(2.0, -1.5, races=1500, drivers=10, seed=2)
    long_layout = build_layout(long["race_id"], long["finish_position"])
    long_a, long_b = fit_beta_map(long["raw_strength"].to_numpy(), long["race_id"].to_numpy(), long_layout)
    assert abs(np.log(a)) + abs(b) < abs(np.log(long_a)) + abs(long_b)


@pytest.fixture(scope="module")
def synthetic_runs():
    table = _table(36)
    features = build_order_features(table)
    orders = sorted(race_order(features["race_id"]).unique())
    targets = orders[4:]
    kwargs = dict(use_boosting=False, simulations=4000)
    temperature = walk_forward_order(features, targets, later_calibration="temperature", **kwargs)
    beta = walk_forward_order(features, targets, later_calibration="beta", **kwargs)
    return features, targets, kwargs, temperature, beta


def test_beta_option_leaves_the_win_untouched(synthetic_runs):
    _, targets, _, temperature, beta = synthetic_runs
    np.testing.assert_array_equal(temperature["race_probability"], beta["race_probability"])
    np.testing.assert_array_equal(temperature["temperature"], beta["temperature"])
    assert beta["later_calibration"].eq("beta").all()
    # Too little history: the identity map. Enough: the places behind the winner change.
    position = race_order(beta["race_id"]).map({order: k for k, order in enumerate(sorted(targets))})
    early = position.lt(MIN_CALIBRATION_RACES)
    assert beta.loc[early, "beta_a"].eq(1.0).all() and beta.loc[early, "beta_b"].eq(0.0).all()
    assert not np.allclose(
        temperature.loc[~early, "podium_probability"], beta.loc[~early, "podium_probability"]
    )


def test_default_is_the_adopted_beta_map(synthetic_runs):
    features, targets, kwargs, _, beta = synthetic_runs
    default = walk_forward_order(features, targets[:14], **kwargs)
    assert default["later_calibration"].eq("beta").all()
    explicit = beta[beta["race_id"].isin(default["race_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(default, explicit)


def test_no_future_race_enters_the_beta_fit(synthetic_runs):
    features, targets, kwargs, _, beta = synthetic_runs
    last = features["race_id"].eq(features["race_id"].iloc[-1])
    changed = features.copy()
    changed.loc[last, "finish_position"] = changed.loc[last, "finish_position"].to_numpy()[::-1]
    rerun = walk_forward_order(changed, targets, later_calibration="beta", **kwargs)
    earlier = ~rerun["race_id"].eq(features["race_id"].iloc[-1])
    for column in ("beta_a", "beta_b", "podium_probability", "race_probability"):
        np.testing.assert_array_equal(rerun.loc[earlier, column], beta.loc[earlier, column])
    # And each race's map is the one fitted on strictly earlier scored races.
    fitted = beta.groupby("race_id", sort=False)[["beta_a", "beta_b"]].first()
    assert fitted["beta_a"].nunique() > 1


def test_unknown_calibration_is_refused(synthetic_runs):
    features, targets, kwargs, _, _ = synthetic_runs
    with pytest.raises(ValueError):
        walk_forward_order(features, targets[:1], later_calibration="isotonic", **kwargs)


def test_published_forecast_path_can_use_the_beta_map():
    from apex.models.forecast import add_upcoming_race, predict_race

    table = add_upcoming_race(_table(40), "2024_1", "Track 1")
    beta = predict_race(table, "2024_1", calibration_races=14, later_calibration="beta", simulations=4000)
    plain = predict_race(
        table, "2024_1", calibration_races=14, later_calibration="temperature", simulations=4000
    )
    assert beta["later_calibration"].eq("beta").all() and beta["beta_a"].ne(1.0).all()
    assert "beta_a" not in plain
    # The default forecast is the adopted beta map.
    default = predict_race(table, "2024_1", calibration_races=14, simulations=4000)
    pd.testing.assert_frame_equal(default, beta)
    np.testing.assert_allclose(
        beta.set_index("driver")["race_probability"],
        plain.set_index("driver").loc[beta["driver"], "race_probability"],
    )


def _scored(podium_shift: float, races: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(races):
        win = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        podium = np.clip(np.array([0.9, 0.7, 0.6, 0.5, 0.3]) + podium_shift * np.array([1, 1, 1, -1, -1]), 0.01, 0.99)
        finish = rng.permutation(5) + 1
        for driver in range(5):
            rows.append({"race_id": f"2021_{number + 1}", "season": 2021, "driver": f"D{driver}",
                         "finish_position": float(finish[driver]), "race_probability": win[driver],
                         "podium_probability": podium[driver]})
    return pd.DataFrame(rows)


def test_decision_rule_needs_a_podium_gain_and_an_unchanged_win():
    import importlib.util, pathlib

    path = pathlib.Path(__file__).parents[1] / "scripts" / "compare_later_calibration.py"
    spec = importlib.util.spec_from_file_location("compare_later_calibration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    baseline = _scored(0.0)
    same = module.compare(baseline, baseline.copy())
    assert same["podium_log_loss"]["difference"]["mean_difference"] == 0.0
    assert not same["decision"]["adopt_beta"] and same["decision"]["b_winner_unchanged"]
    # Podium probabilities pushed towards what happened: rule (a) passes.
    hits = baseline["finish_position"].le(3).to_numpy()
    better = baseline.assign(podium_probability=np.where(hits, 0.95, 0.05))
    adopted = module.compare(baseline, better)["decision"]
    assert adopted == {"a_podium_interval_below_zero": True, "b_winner_unchanged": True, "adopt_beta": True}
    # Same podium gain, but the win probability moved: rule (b) fails.
    moved = better.assign(race_probability=better["race_probability"] * 0.9 + 0.02)
    refused = module.compare(baseline, moved)["decision"]
    assert refused["a_podium_interval_below_zero"] and not refused["adopt_beta"]


def test_comparison_leaves_out_only_races_added_later():
    import importlib.util, pathlib

    path = pathlib.Path(__file__).parents[1] / "scripts" / "compare_later_calibration.py"
    spec = importlib.util.spec_from_file_location("compare_later_calibration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    full = _scored(0.0)
    first_28 = full[~full["race_id"].isin(["2021_29", "2021_30"])]
    assert module.compare(first_28, full) == module.compare(first_28, first_28)
    with pytest.raises(ValueError, match="same races"):   # the stored run misses a race in the middle
        module.compare(full[full["race_id"].ne("2021_5")], full)
    with pytest.raises(ValueError, match="same races"):   # the published run misses one
        module.compare(full, first_28)

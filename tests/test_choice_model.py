import numpy as np
import pytest

from apex.strategy.choice_model import (
    StopCountLogit,
    history_feature,
    log_loss,
    outcome_index,
    ranked_probability_score,
    time_gaps,
)


def synthetic(n=6000, seed=1, params=(-0.5, -2.0, 1.5, 0.8)):
    rng = np.random.default_rng(seed)
    gaps = np.abs(rng.normal(0, 15, size=(n, 3)))
    gaps -= gaps.min(axis=1, keepdims=True)
    counts = rng.integers(0, 12, size=(n, 3)).astype(float)
    history = history_feature(counts)
    model = StopCountLogit(l2=0.0)
    design = model._design(gaps, history)
    utility = design @ np.asarray(params)
    p = np.exp(utility - utility.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    outcome = np.array([rng.choice(3, p=row) for row in p])
    return gaps, history, outcome


def test_gradient_matches_finite_differences():
    gaps, history, outcome = synthetic(n=200)
    model = StopCountLogit(l2=0.05)
    design = model._design(gaps, history)
    theta = np.array([0.3, -0.7, 0.9, 0.4])
    _, grad = model.objective(theta, design, outcome)
    step = 1e-6
    numeric = [(model.objective(theta + step * e, design, outcome)[0]
                - model.objective(theta - step * e, design, outcome)[0]) / (2 * step) for e in np.eye(4)]
    assert np.allclose(grad, numeric, atol=1e-6)


def test_fit_recovers_parameters():
    truth = (-0.5, -2.0, 1.5, 0.8)
    gaps, history, outcome = synthetic(params=truth)
    model = StopCountLogit(l2=0.0).fit(outcome, gaps, history)
    assert np.allclose(model.params_, truth, atol=0.2)
    probs = model.predict_proba(gaps, history)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert set(model.named_params()) == {"prefer_2_stops", "prefer_3_stops", "time_weight", "history_weight"}


def test_constants_only_reproduce_shares():
    outcome = np.array([0] * 60 + [1] * 30 + [2] * 10)
    gaps = np.zeros((100, 3))
    model = StopCountLogit(use_times=False, use_history=False, l2=0.0).fit(outcome, gaps)
    assert np.allclose(model.predict_proba(gaps)[0], [0.6, 0.3, 0.1], atol=1e-4)


def test_time_gaps_and_history_handle_missing():
    gaps = time_gaps(np.array([[5000.0, 5010.0, np.nan], [5003.0, 5001.0, 5030.0]]))
    assert np.allclose(gaps, [[0.0, 10.0, 10.0], [2.0, 0.0, 29.0]])
    with pytest.raises(ValueError):
        time_gaps(np.array([[np.nan, np.nan, np.nan]]))
    history = history_feature(np.array([[3.0, 1.0, 0.0], [np.nan, np.nan, np.nan]]))
    assert np.allclose(np.exp(history[0]), [4 / 7, 2 / 7, 1 / 7])
    assert np.all(history[1] == 0.0)


def test_scores():
    probs = np.array([[1.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.5, 0.0, 0.5]])
    outcome = np.array([0, 2, 2])
    assert ranked_probability_score(probs[:1], outcome[:1])[0] == 0.0
    # Cumulative forecast (0.2, 0.7) against observed (0, 0): (0.04 + 0.49) / 2.
    assert ranked_probability_score(probs[1:2], outcome[1:2])[0] == pytest.approx(0.265)
    assert log_loss(probs, outcome)[1] == pytest.approx(-np.log(0.3))
    # RPS is ordinal: forecasting 2 stops when it was 3 scores better than forecasting 1.
    near = ranked_probability_score(np.array([[0.0, 1.0, 0.0]]), np.array([2]))[0]
    far = ranked_probability_score(np.array([[1.0, 0.0, 0.0]]), np.array([2]))[0]
    assert near < far
    assert list(outcome_index([1, 2, 3, 4, 0])) == [0, 1, 2, 2, 0]

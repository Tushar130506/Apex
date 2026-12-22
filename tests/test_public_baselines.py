import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.features.form_features import build_order_features, race_order
from apex.models.points import GRAND_PRIX_POINTS
from apex.models.public_baselines import (
    BASELINES,
    FITTED,
    add_probabilities,
    elo_ratings,
    elo_update,
    race_scores,
    walk_forward_baseline,
)

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = [f"D{index:02d}" for index in range(10)]


def _set_results(rows: pd.DataFrame, finish: np.ndarray) -> pd.DataFrame:
    points = np.array([0.0, *GRAND_PRIX_POINTS])
    return rows.assign(
        finish_position=finish.astype(float), points=points[finish],
        status=np.where(finish < 10, "Finished", "Engine"),
    )


def _table(races: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    skill = np.linspace(1.5, -1.5, len(DRIVERS))
    blocks = []
    for number in range(races):
        season, rnd = 2020 + number // 10, number % 10 + 1
        grid, finish = (
            np.argsort(np.argsort(-(skill + rng.gumbel(size=len(DRIVERS)) * scale))) + 1 for scale in (0.5, 1.0)
        )
        rows = pd.DataFrame(
            {
                "race_id": f"{season}_{rnd}", "season": season, "track": f"Track {rnd}", "driver": DRIVERS,
                "team": [f"T{index // 2}" for index in range(len(DRIVERS))],
                "grid_position": grid.astype(float), "qualifying_best_lap_s": 80.0 + 0.1 * grid,
            }
        )
        blocks.append(_set_results(rows, finish))
    return pd.concat(blocks, ignore_index=True)


def _reverse_results(table: pd.DataFrame, chosen: pd.Series) -> pd.DataFrame:
    """Turn the finishing order of the chosen races upside down."""
    changed = table.copy()
    reversed_finish = (len(DRIVERS) + 1 - table.loc[chosen, "finish_position"]).to_numpy(dtype=int)
    updated = _set_results(table[chosen], reversed_finish)
    changed.loc[chosen, updated.columns] = updated
    return changed


def _predict(name: str, table: pd.DataFrame, targets: list[int]) -> pd.DataFrame:
    return walk_forward_baseline(name, build_order_features(table), targets).drop(columns="finish_position")


def _targets(name: str, table: pd.DataFrame) -> list[int]:
    """Enough races to reach calibration, fewer for the slow fitted models."""
    orders = sorted(race_order(table["race_id"]).unique().tolist())
    return orders[-16:] if name not in FITTED or name == "logistic_regression" else orders[-4:]


@pytest.mark.parametrize("name", BASELINES)
def test_a_race_is_predicted_without_its_own_or_later_results(name):
    table = _table()
    order = race_order(table["race_id"])
    targets = _targets(name, table)
    changed_from = targets[-2]
    before = _predict(name, table, targets)
    after = _predict(name, _reverse_results(table, order.ge(changed_from)), targets)
    unaffected = race_order(before["race_id"]).le(changed_from)
    pd.testing.assert_frame_equal(before[unaffected], after[unaffected])
    if name != "pole_sitter":
        # The change is visible to the race after it, so the check is not empty.
        assert not np.allclose(before.loc[~unaffected, "raw_strength"], after.loc[~unaffected, "raw_strength"])


@pytest.mark.parametrize("name", BASELINES)
def test_probabilities_sum_to_one_ranks_are_strict_and_runs_repeat(name):
    table = _table()
    targets = _targets(name, table)[-3:]
    first = _predict(name, table, targets)
    for column in ("raw_probability", "win_probability"):
        assert first[column].gt(0).all()
        assert np.allclose(first.groupby("race_id")[column].sum(), 1.0)
    for column in ("win_rank", "podium_rank", "finish_rank"):
        assert first.groupby("race_id")[column].apply(lambda rank: sorted(rank) == list(range(1, 11))).all()
    pd.testing.assert_frame_equal(first, _predict(name, table, targets))
    shuffled = _predict(name, table.sample(frac=1.0, random_state=1), targets)
    pd.testing.assert_frame_equal(first, shuffled)


def test_rules_pick_pole_leader_and_last_winner():
    table = _table()
    order = race_order(table["race_id"])
    target, past = order.max(), table[order.lt(order.max())]
    race = table[order.eq(target)]
    season = past[past["race_id"].str[:4].eq(str(target // 100))]
    expected = {
        "pole_sitter": race.loc[race["grid_position"].idxmin(), "driver"],
        "championship_leader": season.groupby("driver")["points"].sum().idxmax(),
        "last_winner": past.loc[past["finish_position"].eq(1), "driver"].iloc[-1],
    }
    for name, driver in expected.items():
        predicted = _predict(name, table, [int(target)])
        assert predicted.loc[predicted["win_rank"].eq(1), "driver"].item() == driver


def test_leader_before_round_one_is_last_seasons_champion():
    table = _table()
    season = table[table["season"].eq(2022)]
    predicted = _predict("championship_leader", table, [202301])
    assert predicted.loc[predicted["win_rank"].eq(1), "driver"].item() == season.groupby("driver")["points"].sum().idxmax()


def test_elo_update_rewards_beating_the_field():
    level = elo_update(np.full(4, 1500.0), np.array([1, 2, 3, 4]), 32.0)
    assert level[0] == pytest.approx(16.0) and level.sum() == pytest.approx(0.0)
    assert np.all(np.diff(level) < 0)
    # A win by the favourite is worth less than the same win by the outsider.
    favourite = elo_update(np.array([1800.0, 1500.0]), np.array([1, 2]), 32.0)[0]
    outsider = elo_update(np.array([1500.0, 1800.0]), np.array([1, 2]), 32.0)[0]
    assert 0 < favourite < 16 < outsider
    # A non-starter is left out.
    assert elo_update(np.full(3, 1500.0), np.array([1, 2, np.nan]), 32.0)[2] == 0.0


def test_elo_ratings_are_pre_race_and_shared_with_the_team():
    frame = pd.DataFrame(
        {
            "_order": [202001] * 4 + [202002] * 4, "driver": ["A", "B", "C", "D"] * 2,
            "team_canonical": ["X", "X", "Y", "Y"] * 2, "finish_position": [1.0, 4.0, 2.0, 3.0] * 2,
        }
    )
    ratings = elo_ratings(frame, 32.0)
    assert np.allclose(ratings[:4], 0.0)
    assert ratings[4] > ratings[6] > ratings[7] > ratings[5]
    newcomer = frame.assign(driver=["A", "B", "C", "D", "E", "F", "C", "D"], finish_position=[1.0, 2, 3, 4] * 2)
    # Two new drivers in the winning team inherit only the team's share.
    changed = elo_ratings(newcomer, 32.0)
    assert changed[4] == changed[5] > changed[6]


def test_calibration_uses_only_earlier_races():
    rng = np.random.default_rng(3)
    scored = pd.DataFrame(
        {
            "race_id": np.repeat([f"2024_{value}" for value in range(1, 21)], 5),
            "driver": list("ABCDE") * 20, "finish_position": np.concatenate([rng.permutation(5) + 1.0 for _ in range(20)]),
            "raw_strength": np.tile(np.linspace(3, -3, 5), 20),
        }
    )
    before = add_probabilities(scored)
    late = race_order(scored["race_id"]).ge(202415)
    changed = scored.copy()
    changed.loc[late, "finish_position"] = 6 - changed.loc[late, "finish_position"]
    after = add_probabilities(changed)
    same = race_order(scored["race_id"]).le(202415)
    assert np.array_equal(before.loc[same, "win_probability"], after.loc[same, "win_probability"])
    assert not np.array_equal(before["win_probability"], after["win_probability"])
    assert before["temperature"].iloc[:60].eq(1.0).all()
    # Overconfident scores are flattened.
    assert before["temperature"].iloc[-1] > 1.5


def test_race_scores_by_hand():
    race = pd.DataFrame(
        {
            "race_id": "2024_1", "driver": list("ABCD"), "finish_position": [2.0, 1.0, 4.0, 3.0],
            "win_probability": [0.5, 0.25, 0.15, 0.1], "win_rank": [1, 2, 3, 4],
            "podium_rank": [1, 2, 3, 4], "finish_rank": [1, 2, 3, 4],
        }
    )
    row = race_scores(race).loc["2024_1"]
    assert (row["pick"], row["actual"]) == ("A", "B")
    assert row["winner_accuracy"] == 0 and row["winner_in_top_three"] == 1
    assert row["winner_log_loss"] == pytest.approx(np.log(4))
    assert row["podium_overlap"] == pytest.approx(2 / 3)
    assert row["finish_order_spearman"] == pytest.approx(0.6)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("benchmark_models", ROOT / "scripts" / "benchmark_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verdict_sign_and_zero_intervals(script):
    good = pd.DataFrame({metric: np.ones(30) for metric in script.METRICS})
    bad = good * 0.0
    result = script.compare(good, bad)
    assert result["winner_accuracy"]["verdict"] == "APEX better"
    assert result["winner_accuracy"]["apex_minus_model"] == 1.0
    assert result["winner_log_loss"]["verdict"] == "APEX worse"
    assert {row["verdict"] for row in script.compare(good, good).values()} == {"not established"}


def test_stored_apex_predictions_reproduce_the_stored_metrics(script):
    predictions, stored = script.load_apex(ROOT / "runs" / "race_order_walk_forward")
    scores = script.means(script.race_scores(predictions))
    assert scores["races"] == stored["races"]
    for name, old in script.STORED_NAMES.items():
        assert scores[name] == pytest.approx(stored[old], abs=1e-3)


def test_stored_benchmark_matches_its_race_table():
    folder = ROOT / "runs" / "model_benchmark"
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    races = pd.read_csv(folder / "races.csv")
    assert set(races["model"]) == {"apex", *BASELINES} == {"apex", *(model["id"] for model in report["models"])}
    assert races.groupby("model")["race_id"].nunique().eq(report["protocol"]["races"]).all()
    means = races.groupby("model")[list(report["metrics"])].mean()
    for model in [report["apex"], *report["models"]]:
        for metric in report["metrics"]:
            assert means.loc[model["id"], metric] == pytest.approx(model["overall"][metric], abs=1e-4)

import pandas as pd
import pytest

from apex.models.season_walk_forward import expanding_season_predictions


def _fixture() -> pd.DataFrame:
    rows = []
    for season, race in [(2018, 1), (2018, 2), (2025, 1), (2025, 2), (2025, 3)]:
        for position, driver in enumerate(("A", "B", "C"), start=1):
            rows.append(
                {
                    "season": season,
                    "race_id": f"{season}_{race}",
                    "track": f"Track {race}",
                    "driver": driver,
                    "team": {"A": "X", "B": "Y", "C": "Y"}[driver],
                    "grid_position": position,
                    "finish_position": position,
                    "status": "Finished",
                    "points": {1: 25, 2: 18, 3: 15}[position],
                }
            )
    return pd.DataFrame(rows)


def test_expanding_predictions_append_each_race():
    predictions, checkpoints = expanding_season_predictions(
        _fixture(),
        seed_seasons=[2018],
        forecast_seasons=[2025],
        championship_simulations=200,
    )
    assert predictions.groupby("race_id")["prediction_order"].first().tolist() == [1, 2, 3]
    assert predictions.groupby("race_id")["training_races"].first().tolist() == [2, 3, 4]
    assert checkpoints["before_race_id"].unique().tolist() == ["2025_1", "2025_2", "2025_3"]
    assert checkpoints.groupby("before_race_id")["remaining_races"].first().tolist() == [3, 2, 1]
    assert checkpoints.groupby("before_race_id")["win_probability"].sum().tolist() == pytest.approx([1.0] * 3)
    # Before the last round A leads 50-36: second place is enough, so A cannot lose.
    last = checkpoints[checkpoints["before_race_id"].eq("2025_3")].set_index("driver")
    assert last.loc["A", "win_probability"] == pytest.approx(1.0)


def test_checkpoint_ignores_results_of_simulated_races():
    base = _fixture()
    flipped = base.copy()
    final = flipped["race_id"].eq("2025_3")
    flipped.loc[final, "finish_position"] = flipped.loc[final, "finish_position"].map({1: 3, 2: 2, 3: 1})
    kwargs = dict(seed_seasons=[2018], forecast_seasons=[2025], championship_simulations=200)
    _, first = expanding_season_predictions(base, **kwargs)
    _, second = expanding_season_predictions(flipped, **kwargs)
    pd.testing.assert_frame_equal(first, second)


def _load_championship_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "walk_forward_championship.py"
    spec = importlib.util.spec_from_file_location("walk_forward_championship", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoints_simulate_calendar_rounds_missing_from_the_table():
    # The table stops after 2025_3, but the calendar has five rounds: every
    # checkpoint must simulate the rounds still to come, not just the table's.
    calendar = pd.DataFrame({"race_id": [f"2025_{race}" for race in range(1, 6)]})
    _, checkpoints = expanding_season_predictions(
        _fixture(),
        seed_seasons=[2018],
        forecast_seasons=[2025],
        championship_simulations=200,
        calendar=calendar,
    )
    assert checkpoints.groupby("before_race_id", sort=False)["remaining_races"].first().tolist() == [5, 4, 3]
    assert checkpoints.groupby("before_race_id")["win_probability"].sum().tolist() == pytest.approx([1.0] * 3)
    # Before 2025_3 A leads 50-36 with three rounds left: not yet decided.
    last = checkpoints[checkpoints["before_race_id"].eq("2025_3")].set_index("driver")
    assert last.loc["A", "title_status"] == "contender"
    assert last.loc["B", "title_status"] == "contender"


def test_checkpoint_scores_skip_a_season_the_table_has_not_finished():
    module = _load_championship_script()
    data = _fixture()
    _, checkpoints = expanding_season_predictions(
        data, seed_seasons=[2018], forecast_seasons=[2025], championship_simulations=200
    )
    finished = pd.DataFrame({"race_id": [f"2025_{race}" for race in range(1, 4)]})
    assert module.checkpoint_scores(checkpoints, data, finished)["checkpoints"] == 3
    # Two more rounds on the calendar: the table's points leader is not yet the champion.
    unfinished = pd.DataFrame({"race_id": [f"2025_{race}" for race in range(1, 6)]})
    assert module.checkpoint_scores(checkpoints, data, unfinished) == {"checkpoints": 0}


def _season(orders: list[list[str]], season: int = 2025) -> pd.DataFrame:
    """Grand Prix rows of one season from each race's finishing order."""
    points = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
    rows = []
    for race, order in enumerate(orders, start=1):
        for position, driver in enumerate(order, start=1):
            rows.append({
                "season": season, "race_id": f"{season}_{race}", "driver": driver,
                "finish_position": position, "points": points[position - 1] if position <= 10 else 0,
            })
    return pd.DataFrame(rows)


def _checkpoints(data: pd.DataFrame, probabilities: dict[str, float]) -> pd.DataFrame:
    """One checkpoint before every race of the table, all with the same title odds."""
    races = list(dict.fromkeys(data["race_id"]))
    return pd.DataFrame([
        {"season": int(data["season"].iloc[0]), "before_race_id": race_id, "remaining_races": len(races) - number,
         "driver": driver, "win_probability": probability}
        for number, race_id in enumerate(races) for driver, probability in probabilities.items()
    ])


def test_checkpoint_scores_count_sprint_points_towards_the_champion():
    module = _load_championship_script()
    # Grand Prix points: A 50, B 36. B wins both sprints (16 points) and A
    # scores none in them, so B is champion 52-50.
    drivers = ["A", "B", *"CDEFGHIJ"]
    data = _season([drivers, drivers])
    sprint_order = ["B", *"CDEFGHI", "A", "J"]
    sprints = pd.DataFrame([
        {"season": 2025, "race_id": race_id, "driver": driver, "finish_position": position,
         "points": (8, 7, 6, 5, 4, 3, 2, 1)[position - 1] if position <= 8 else 0}
        for race_id in ("2025_1", "2025_2") for position, driver in enumerate(sprint_order, start=1)
    ])
    checkpoints = _checkpoints(data, {"A": 0.7, "B": 0.3})
    scores = module.checkpoint_scores(checkpoints, data, sprints=sprints)
    assert scores["checkpoints"] == 2
    assert scores["champion_was_favourite"] == 0.0
    assert scores["mean_champion_probability"] == pytest.approx(0.3)


def test_checkpoint_scores_settle_a_points_tie_by_countback():
    module = _load_championship_script()
    # A: win, 4th, 4th = 49. B: win, 2nd, 7th = 49. Level on points and on
    # wins; B has more second places, so B is champion.
    data = _season([
        ["A", "P", "Q", "R", "S", "T", "B"],
        ["B", "U", "V", "A"],
        ["W", "B", "X", "A"],
    ])
    totals = data.groupby("driver")["points"].sum().sort_values(ascending=False)
    assert totals.iloc[:2].to_dict() == {"A": 49, "B": 49}
    checkpoints = _checkpoints(data, {"A": 0.6, "B": 0.4})
    scores = module.checkpoint_scores(checkpoints, data)
    assert scores["champion_was_favourite"] == 0.0
    assert scores["mean_champion_probability"] == pytest.approx(0.4)

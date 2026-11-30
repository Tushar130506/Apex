import numpy as np
import pandas as pd

from apex.features.dynamic_ratings import (
    DynamicRatings,
    RatingParams,
    add_dynamic_ratings,
    predictive_log_loss,
)
from apex.features.form_features import DYNAMIC_COLUMNS, build_order_features


def _table(races=30, seed=0, swap_cars_after=None):
    """Six drivers in three teams. Driver skill and car strength both matter.

    With ``swap_cars_after``, the best and worst cars trade places from that
    race on, so a model has to re-learn the cars but not the drivers.
    """
    rng = np.random.default_rng(seed)
    drivers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    skill = np.array([0.8, 0.0, 0.4, -0.4, 0.2, -0.2])
    car = {"T0": 1.5, "T1": 0.0, "T2": -1.5}
    team = ["T0", "T0", "T1", "T1", "T2", "T2"]
    rows = []
    for number in range(races):
        season, rnd = 2020 + number // 10, number % 10 + 1
        cars = dict(car)
        if swap_cars_after is not None and number >= swap_cars_after:
            cars["T0"], cars["T2"] = car["T2"], car["T0"]
        strength = skill + np.array([cars[t] for t in team])
        finish = np.argsort(np.argsort(-(strength + rng.gumbel(size=6))))
        for index, driver in enumerate(drivers):
            rows.append({
                "race_id": f"{season}_{rnd}", "driver": driver, "team": team[index],
                "finish_position": float(finish[index] + 1), "status": "Finished",
                "grid_position": float(index + 1),
            })
    return pd.DataFrame(rows)


def test_ratings_never_use_the_target_race_result():
    table = _table()
    changed = table.copy()
    target = changed["race_id"].eq("2022_5")
    changed.loc[target, "finish_position"] = changed.loc[target, "finish_position"].to_numpy()[::-1]
    first, second = add_dynamic_ratings(table), add_dynamic_ratings(changed)
    rows = first["race_id"].eq("2022_5").to_numpy()
    pd.testing.assert_frame_equal(first.loc[rows, DYNAMIC_COLUMNS], second.loc[rows, DYNAMIC_COLUMNS])
    # Later races do see the changed result.
    later = first["race_id"].eq("2022_6").to_numpy()
    assert not np.allclose(first.loc[later, "dyn_team_strength"], second.loc[later, "dyn_team_strength"])


def test_first_race_has_neutral_ratings_and_unrun_races_are_still_rated():
    table = _table(races=12)
    table.loc[table["race_id"].eq("2021_2"), ["finish_position", "status"]] = np.nan
    rated = add_dynamic_ratings(table)
    first = rated[rated["race_id"].eq("2020_1")]
    assert np.allclose(first[["dyn_driver_skill", "dyn_team_strength"]], 0.0)
    unrun = rated[rated["race_id"].eq("2021_2")]
    assert unrun[DYNAMIC_COLUMNS].notna().all().all()
    # An unrun race leaves the ratings where they were.
    after = rated[rated["race_id"].eq("2021_1")].set_index("driver")["dyn_team_strength"]
    following = add_dynamic_ratings(table[~table["race_id"].eq("2021_2")])
    following = following[following["race_id"].eq("2021_1")].set_index("driver")["dyn_team_strength"]
    pd.testing.assert_series_equal(after, following)


def test_filter_separates_car_from_driver():
    rated = add_dynamic_ratings(_table(races=60), RatingParams())
    last = rated[rated["race_id"].eq(rated["race_id"].iloc[-1])].set_index("driver")
    team = last.groupby("team")["dyn_team_strength"].first()
    assert team["T0"] > team["T1"] > team["T2"]
    # Team-mates share a car, so the faster driver of each pair rates higher.
    assert last.loc["AAA", "dyn_driver_skill"] > last.loc["BBB", "dyn_driver_skill"]
    assert last.loc["CCC", "dyn_driver_skill"] > last.loc["DDD", "dyn_driver_skill"]


def test_season_variance_lets_the_car_order_flip_after_a_reset():
    table = _table(races=40, swap_cars_after=20)
    sticky = RatingParams(team_race_var=1e-4, team_season_var=1e-3)
    loose = RatingParams(team_race_var=1e-4, team_season_var=1.0)
    window = dict(first_order=202201, last_order=202310)
    assert predictive_log_loss(table, loose, **window) < predictive_log_loss(table, sticky, **window)


def test_regulation_reset_adds_team_variance():
    filt = DynamicRatings(RatingParams(team_season_var=0.1, team_prior_var=5.0, reset_factor=3.0))
    key = ("t", "T0")
    filt._commit(key, 1.0, 0.2, 2020, 202010)
    _, normal = filt._prior(key, 2021, 202101)
    filt._commit(key, 1.0, 0.2, 2021, 202110)
    _, reset = filt._prior(key, 2022, 202201)
    assert reset > normal


def test_order_features_include_dynamic_columns():
    features = build_order_features(_table(races=12))
    assert set(DYNAMIC_COLUMNS) <= set(features.columns)

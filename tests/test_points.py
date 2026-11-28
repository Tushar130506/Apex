import pandas as pd
import pytest

from apex.models.points import aggregate_championship_points, derive_points, points_for_position


def test_grand_prix_and_sprint_points_have_no_fastest_lap_bonus():
    assert points_for_position(1) == 25
    assert points_for_position(1, event_type="sprint") == 8
    assert points_for_position(11) == 0


def test_shortened_race_and_disqualification():
    # 2022+ tables by distance completed
    assert [points_for_position(p, distance_fraction=0.2, season=2024) for p in (1, 5, 6)] == [6, 1, 0]
    assert [points_for_position(p, distance_fraction=0.3, season=2024) for p in (1, 2, 3, 4)] == [13, 10, 8, 6]
    assert [points_for_position(p, distance_fraction=0.6, season=2024) for p in (1, 4, 9, 10)] == [19, 9, 2, 1]
    assert points_for_position(1, distance_fraction=0.75, season=2024) == 25
    assert points_for_position(1, distance_fraction=0.4) == 13          # no season: current tables
    # before 2022: half points below 75%, not rounded (Belgium 2021)
    assert [points_for_position(p, distance_fraction=0.03, season=2021) for p in (1, 2, 3, 10)] == [12.5, 9, 7.5, 0.5]
    assert points_for_position(1, distance_fraction=0.0, season=2021) == 0
    assert points_for_position(1, event_type="sprint", distance_fraction=0.3, season=2024) == 8
    assert points_for_position(1, disqualified=True) == 0
    with pytest.raises(ValueError):
        points_for_position(1, event_type="qualifying")


def test_sprint_points_aggregate_to_constructors():
    rows = pd.DataFrame(
        [
            {"driver": "A", "team": "X", "finish_position": 1, "classified": True, "event_type": "race"},
            {"driver": "B", "team": "X", "finish_position": 2, "classified": True, "event_type": "sprint"},
            {"driver": "C", "team": "Y", "finish_position": 1, "classified": True, "event_type": "sprint"},
        ]
    )
    derived = derive_points(rows)
    drivers, teams = aggregate_championship_points(derived)
    assert drivers.set_index("driver").loc["A", "points"] == 25
    assert drivers.set_index("driver").loc["B", "points"] == 7
    assert teams.set_index("team").loc["X", "points"] == 32

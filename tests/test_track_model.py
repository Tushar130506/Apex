"""Track models for the website: one OpenF1 lap turned into a compact 3D loop."""
import numpy as np
import pytest

from apex.site.track_model import detect_corners, resample_loop, track_model


def _circle(angles, radius=1000.0):
    return radius * np.cos(angles), radius * np.sin(angles), np.zeros_like(angles)


def _gaps(points):
    closed = np.vstack([points, points[:1]])
    return np.linalg.norm(np.diff(closed, axis=0), axis=1)


def test_resample_loop_even_spacing():
    rng = np.random.default_rng(0)
    angles = np.sort(rng.uniform(0, 2 * np.pi, 97))
    points = resample_loop(*_circle(angles), n=400)
    assert points.shape == (400, 3)
    gaps = _gaps(points)
    assert gaps.std() / gaps.mean() < 0.02
    # Closed: the last point is one spacing from the first.
    assert gaps[-1] == pytest.approx(np.median(gaps[:-1]), rel=0.05)


def test_model_closes_loop_with_gap():
    angles = np.linspace(0, 2 * np.pi, 97, endpoint=False)
    kept = np.r_[angles[:40], angles[55:]]  # a dropout of 15 samples
    points = resample_loop(*_circle(kept), n=400)
    gaps = _gaps(points)
    assert gaps.max() < 2 * np.median(gaps)


def test_crossing_keeps_heights():
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    scale = 1000.0
    denom = 1 + np.sin(t) ** 2
    x = scale * np.cos(t) / denom
    y = scale * np.sin(t) * np.cos(t) / denom
    z = 5 + 5 * np.sin(t)  # +10 m crossing the centre one way, 0 m the other
    model = track_model(resample_loop(x, y, z, n=400), (0.33, 0.66), [])
    points = np.asarray(model["points"])
    near_centre = np.where(np.hypot(points[:, 0], points[:, 1]) < 20)[0]
    heights = points[near_centre, 2]
    assert heights.max() - heights.min() > 8


def test_detect_corners_finds_minima():
    distance = np.arange(0, 5000, 4.0)
    base = np.full_like(distance, 300.0)
    # A slower stretch around 4000 m so the third dip is only 15 kph deep.
    base -= 45 / 2 * (np.tanh((distance - 3300) / 40) - np.tanh((distance - 4700) / 40))

    def dip(centre, depth, width=60.0):
        return depth * np.exp(-(((distance - centre) / width) ** 2))

    speed = base - dip(1000, 210) - dip(2500, 150) - dip(4000, 15)
    corners = detect_corners(distance, speed)
    assert len(corners) == 2
    assert corners[0] == pytest.approx(1000, abs=30)
    assert corners[1] == pytest.approx(2500, abs=30)


def test_track_model_fields():
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x, y, _ = _circle(angles)
    z = 20 + 7.5 * np.sin(angles)
    model = track_model(np.column_stack([x + 500, y - 200, z]), (0.33, 0.66), [100.0, 3000.0])
    assert model["sectors"] == [0, 132, 264]
    assert model["elevation_m"] == pytest.approx(15.0, abs=0.1)
    assert model["length_m"] == pytest.approx(2 * np.pi * 1000, rel=0.01)
    points = np.asarray(model["points"])
    assert abs(points[:, 0].mean()) < 0.5 and abs(points[:, 1].mean()) < 0.5
    assert points[:, 2].min() == 0
    assert [corner["n"] for corner in model["corners"]] == [1, 2]
    spacing = model["length_m"] / 400
    assert model["corners"][0]["index"] == round(100 / spacing)
    assert model["corners"][1]["index"] == round(3000 / spacing)

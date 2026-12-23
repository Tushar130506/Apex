"""Compact 3D track models for the website, from one lap of car positions.

OpenF1's ``/v1/location`` gives a car's x, y, z (tenths of a metre) a few
times a second. One clean lap of those samples, smoothed and resampled evenly
by distance, is the circuit's shape and true elevation. Corners are
*detected* from minima of the same lap's speed trace; they are not the
official corner numbering.
"""
from __future__ import annotations

import numpy as np


def _circular_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average of a closed loop (wraps round the start)."""
    if window <= 1 or len(values) < window:
        return values.astype(float)
    half = window // 2
    padded = np.concatenate([values[-half:], values, values[:half]])
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def resample_loop(x, y, z, n: int = 400) -> np.ndarray:
    """``n`` points evenly spaced by arc length round a closed loop, shape (n, 3).

    Input is in metres, in lap order. A circular moving average (window 5)
    smooths sample noise first. The loop is closed by the segment from the
    last sample back to the first, so a dropout in the samples or a start
    mid-straight becomes a straight chord, resampled like any other part.
    """
    points = np.column_stack([np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)])
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError("need at least 3 position samples for a loop")
    # Drop repeated samples (a stopped or slow-reporting car), then smooth.
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, step > 1e-6]]
    points = np.column_stack([_circular_mean(points[:, k], 5) for k in range(3)])
    closed = np.vstack([points, points[:1]])
    segment = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(segment)]
    length = distance[-1]
    if length <= 0:
        raise ValueError("position samples do not move")
    targets = np.arange(n) * (length / n)
    return np.column_stack([np.interp(targets, distance, closed[:, k]) for k in range(3)])


def detect_corners(
    distance_m: np.ndarray,
    speed_kph: np.ndarray,
    min_gap_m: float = 250.0,
    max_speed_kph: float = 260.0,
    min_drop_kph: float = 25.0,
) -> list[float]:
    """Distances (m from the start line) of the lap's speed minima that look like corners.

    A minimum counts when it is below ``max_speed_kph`` and at least
    ``min_drop_kph`` below the higher of the speed peaks before and after it
    (within ``2 * min_gap_m``, round the loop). Minima closer than
    ``min_gap_m`` keep only the slowest.
    """
    distance = np.asarray(distance_m, float)
    speed = np.asarray(speed_kph, float)
    keep = np.isfinite(distance) & np.isfinite(speed)
    distance, speed = distance[keep], speed[keep]
    if len(distance) < 3:
        return []
    order = np.argsort(distance)
    distance, speed = distance[order], speed[order]
    lap = distance[-1] + (distance[-1] - distance[0]) / max(len(distance) - 1, 1)
    grid_step = 5.0
    grid = np.arange(distance[0], lap, grid_step)
    trace = np.interp(grid, distance, speed)
    trace = _circular_mean(trace, 5)
    count = len(trace)
    window = max(int(round(2 * min_gap_m / grid_step)), 1)

    candidates = []
    for i in range(count):
        before, after = trace[i - 1], trace[(i + 1) % count]
        if not (trace[i] <= before and trace[i] < after) or trace[i] >= max_speed_kph:
            continue
        left = np.take(trace, np.arange(i - window, i), mode="wrap").max()
        right = np.take(trace, np.arange(i + 1, i + window + 1), mode="wrap").max()
        if max(left, right) - trace[i] >= min_drop_kph:
            candidates.append(i)

    accepted: list[int] = []
    for i in sorted(candidates, key=lambda k: trace[k]):
        gaps = [min(abs(i - j), count - abs(i - j)) * grid_step for j in accepted]
        if all(gap >= min_gap_m for gap in gaps):
            accepted.append(i)
    return [float(grid[i]) for i in sorted(accepted)]


def track_model(
    points_xyz: np.ndarray, sector_fractions: tuple[float, float], corner_distances: list[float]
) -> dict:
    """The JSON-ready model of one circuit.

    ``points`` are centred so x and y average 0 and the lowest z is 0 (y is
    OpenF1's y, not flipped). ``sectors`` are the point indices where sectors
    1, 2 and 3 start; ``corners`` the nearest point index of each detected
    corner, numbered in lap order.
    """
    points = np.asarray(points_xyz, float)
    n = len(points)
    centred = points - np.array([points[:, 0].mean(), points[:, 1].mean(), points[:, 2].min()])
    closed = np.vstack([points, points[:1]])
    segment = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    along = np.r_[0.0, np.cumsum(segment)[:-1]]
    length = float(segment.sum())
    indices = [int(np.argmin(np.abs(along - d))) for d in sorted(corner_distances)]
    return {
        "points": [[round(float(v), 1) for v in row] for row in centred],
        "length_m": int(round(length)),
        "elevation_m": round(float(points[:, 2].max() - points[:, 2].min()), 1),
        "sectors": [0, int(round(sector_fractions[0] * n)), int(round(sector_fractions[1] * n))],
        "corners": [{"n": k, "index": i} for k, i in enumerate(indices, start=1)],
    }


__all__ = ["detect_corners", "resample_loop", "track_model"]

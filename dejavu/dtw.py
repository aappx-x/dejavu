"""Multivariate time warping with optional diagonal band."""
import numpy as np


def local_costs(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if (left.ndim != 2 or right.ndim != 2 or not left.size or not right.size
            or left.shape[1] != right.shape[1]
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("Expected finite, nonempty matrices with matching feature dimensions")
    return np.sqrt(np.mean((left[:, None] - right[None, :]) ** 2, axis=2))


def dtw_cost(cost, radius=None, return_path=False):
    n, m = cost.shape
    if radius is not None and (not isinstance(radius, (int, np.integer)) or radius < 0):
        raise ValueError("Radius must be a nonnegative integer")
    band = max(n, m) if radius is None else max(radius, abs(n - m))
    scores = np.full((n + 1, m + 1), np.inf)
    scores[0, 0] = 0
    previous = np.zeros((n, m), dtype=np.uint8)
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            best = scores[i - 1, j - 1]
            step = 0
            if scores[i - 1, j] < best:
                best, step = scores[i - 1, j], 1
            if scores[i, j - 1] < best:
                best, step = scores[i, j - 1], 2
            scores[i, j] = cost[i - 1, j - 1] + best
            previous[i - 1, j - 1] = step
    distance = float(scores[n, m] / max(n, m))
    if not return_path:
        return distance
    path = []
    i, j = n, m
    while i and j:
        path.append((i - 1, j - 1))
        step = previous[i - 1, j - 1]
        i -= step != 2
        j -= step != 1
    return distance, path[::-1]


def dtw(left, right, radius=None, return_path=False):
    return dtw_cost(local_costs(left, right), radius, return_path)


def position_distance(left, right):
    def interpolate(values):
        return np.column_stack([
            np.interp(np.linspace(0, 1, 10), np.linspace(0, 1, len(values)), column)
            for column in values.T
        ])
    return float(np.sqrt(np.mean((interpolate(left) - interpolate(right)) ** 2, axis=1)).mean())

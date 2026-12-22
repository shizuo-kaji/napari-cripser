"""Earlier results kept as references for a comparison. No Qt or napari imports."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

# Pair tables of earlier results share this budget, oldest removed first.
HISTORY_LENGTH = 8
HISTORY_BYTES = 256 * 2**20
# The optimal matching uses dense cost matrices.
DISTANCE_POINTS = 2000


@dataclass(frozen=True)
class Snapshot:
    """The pair tables of one run, without its cycles and distance fields."""

    number: int
    name: str
    results: tuple

    @property
    def title(self):
        return f"#{self.number} · {self.name}"

    @property
    def movie(self):
        return self.results[0].frame is not None

    @property
    def nbytes(self):
        return sum(r.pairs.nbytes for r in self.results)

    def at(self, frame):
        """One image serves as the reference for every frame of a movie."""
        if not self.movie:
            return self.results[0]
        return self.results[frame] if frame is not None and frame < len(self.results) else None

    def fits(self, other):
        """Whether this can be a reference for another run."""
        same_rank = len(self.results[0].shape) == len(other.results[0].shape)
        return self is not other and same_rank and (other.movie or not self.movie)


class History:
    def __init__(self):
        self.snapshots = []
        self._number = 0

    def add(self, name, results, keep=None):
        """Record a run. Repeating the last run with the same outcome replaces it."""
        results = tuple(replace(r, cycles=None, field=None) for r in results)
        last = self.snapshots[-1] if self.snapshots else None
        if (
            last is not None
            and last is not keep
            and last.name == name
            and len(last.results) == len(results)
            and all(
                np.array_equal(a.pairs, b.pairs)
                for a, b in zip(last.results, results, strict=True)
            )
        ):
            self.snapshots.pop()
            number = last.number
        else:
            self._number += 1
            number = self._number
        current = Snapshot(number, name, results)
        self.snapshots.append(current)
        self.trim(keep, current)
        return current

    def trim(self, keep=None, current=None):
        """Apply the limits. The tables of the current run are in use in any case."""
        size = sum(s.nbytes for s in self.snapshots if s is not current)
        for old in list(self.snapshots):
            if len(self.snapshots) <= HISTORY_LENGTH and size <= HISTORY_BYTES:
                break
            if old is not keep and old is not current:
                self.snapshots.remove(old)
                size -= old.nbytes

    def references(self, current):
        return [s for s in reversed(self.snapshots) if s.fits(current)]

    def clear(self):
        self.snapshots.clear()


def finite_points(result, rows):
    points = result.pairs[rows, 1:3]
    return points[np.isfinite(points[:, 1])]


def _optimal_matching(between, here, there):
    """Pairs of an optimal matching, for the costs between points and to the diagonal."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, m = between.shape
    # Points can match only where this is cheaper than sending both to the diagonal.
    # Separate groups of such pairs keep long intervals from rounding short ones.
    rows, columns = np.nonzero(between < here[:, None] + there)
    pairs = coo_matrix((np.ones(len(rows), np.int8), (rows, columns + n)), shape=(n + m, n + m))
    labels = connected_components(pairs, directed=False)[1]
    order = np.argsort(labels, kind="stable")
    matches = [np.empty((0, 2), dtype=np.intp)]
    for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        i, j = group[group < n], group[group >= n] - n
        if not (len(i) and len(j)):
            continue
        # One copy of the diagonal per point. Savings against the diagonal would need
        # half the memory, but they round away the differences between long intervals.
        costs = np.zeros((len(group), len(group)))
        costs[: len(i), : len(j)] = between[np.ix_(i, j)]
        costs[: len(i), len(j) :] = here[i, None]
        costs[len(i) :, : len(j)] = there[j]
        row, column = linear_sum_assignment(costs)
        real = (row < len(i)) & (column < len(j))
        matches.append(np.c_[i[row[real]], j[column[real]]])
    return np.concatenate(matches).T


def diagram_distance(points, reference):
    """2-Wasserstein distance between finite intervals, with Euclidean ground metric."""
    if max(len(points), len(reference)) > DISTANCE_POINTS:
        raise ValueError(
            f"The distance accepts up to {DISTANCE_POINTS:,} finite intervals. "
            "Raise Min lifetime."
        )
    points, reference = np.asarray(points, float), np.asarray(reference, float)
    lives = [p[:, 1] - p[:, 0] for p in (points, reference)]
    # The result is at most of this order. Relative costs keep short intervals exact.
    scale = max(life.max(initial=0) for life in lives)
    if scale == 0:
        return 0.0
    here, there = ((life / scale) ** 2 / 2 for life in lives)
    between = sum(
        (np.subtract.outer(points[:, k], reference[:, k]) / scale) ** 2 for k in range(2)
    )
    rows, columns = _optimal_matching(between, here, there)
    cost = between[rows, columns].sum()
    cost += np.delete(here, rows).sum() + np.delete(there, columns).sum()
    return float(scale * sqrt(cost))

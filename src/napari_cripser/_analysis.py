"""Persistence and selection logic. No Qt or napari imports."""

import csv
import os
from dataclasses import dataclass

import cripser
import numpy as np


def validate_image(data):
    """Check shape and dtype before making any copy of the input."""
    if not isinstance(data, np.ndarray):
        raise TypeError("Select an in-memory NumPy array.")
    if data.ndim not in (2, 3) or 0 in data.shape:
        raise ValueError("Choose a nonempty 2D image or 3D volume.")
    if data.dtype.kind not in "buif":
        raise ValueError("The image must have real, scalar values.")


def to_filtration(data, mode):
    """Make one owned float64 buffer for either a full image or a mask plane."""
    validate_image(data)
    f = np.array(data, dtype=np.float64, order="K", copy=True)
    lo, hi = float(f.min()), float(f.max())
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Remove NaN and infinite values before computing.")
    if mode == "probability":
        if lo < 0 or hi > 1:
            raise ValueError("Probabilities must be in [0, 1]. Try Bright first.")
        np.subtract(1.0, f, out=f)
    elif mode == "bright":
        np.negative(f, out=f)
    elif mode != "dark":
        raise ValueError(f"Unknown filtration mode {mode!r}")
    return f


def original_level(value, mode):
    """Convert a finite filtration level back to the input scale."""
    if mode == "probability":
        return 1.0 - value
    if mode == "bright":
        return -value
    return value


def thread_limit():
    """Honour explicit CubicalRipser settings, otherwise leave room for Qt."""
    if os.environ.get("CRIPSER_NUM_THREADS"):
        return 0
    return max(1, (os.cpu_count() or 2) - 1)


@dataclass(frozen=True)
class Result:
    pairs: np.ndarray
    shape: tuple[int, ...]
    mode: str
    construction: str
    low: float
    high: float

    @property
    def creators(self):
        return self.pairs[:, 3 : 3 + len(self.shape)]

    @property
    def destroyers(self):
        # Column six starts the destroyer even for a two-dimensional image.
        return self.pairs[:, 6 : 6 + len(self.shape)]

    def select(self, dimension, minimum=0.0, plane=None):
        """Filter the original row numbers, never renumbering equal intervals."""
        dim, birth, death = self.pairs[:, :3].T
        keep = (dim == dimension) & (death - birth >= minimum)
        if plane is not None:
            axis, index = plane
            if not 0 <= index < self.shape[axis]:
                return np.empty(0, dtype=np.intp)
            # Missing endpoints are all -1, so cannot match a valid index.
            keep &= (self.creators[:, axis] == index) | (self.destroyers[:, axis] == index)
        return np.flatnonzero(keep)

    def nearest_first(self, rows, plane):
        if plane is None or len(rows) < 2:
            return rows
        axis, index = plane
        a = self.creators[rows, axis]
        b = self.destroyers[rows, axis]
        distance = np.minimum(
            np.where(a >= 0, abs(a - index), np.inf),
            np.where(b >= 0, abs(b - index), np.inf),
        )
        return rows[np.argsort(distance, kind="stable")]

    def export(self, path, rows):
        """Write the filtered intervals with input-axis coordinates and row IDs."""
        columns = [
            f"{role}_{i}" for role in ("creator", "destroyer") for i in range(len(self.shape))
        ]
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "row",
                    "dimension",
                    "birth",
                    "death",
                    "lifetime",
                    "birth_level",
                    "death_level",
                    *columns,
                    "mode",
                    "construction",
                    "cripser_version",
                ]
            )
            creators, destroyers = self.creators, self.destroyers
            for row in rows:
                dim, birth, death = self.pairs[row, :3]
                writer.writerow(
                    [
                        int(row),
                        int(dim),
                        birth,
                        death,
                        death - birth,
                        original_level(birth, self.mode),
                        original_level(death, self.mode) if np.isfinite(death) else "",
                        *map(int, creators[row]),
                        *map(int, destroyers[row]),
                        self.mode,
                        self.construction,
                        cripser.__version__,
                    ]
                )


@dataclass(frozen=True)
class Groups:
    """Exact diagram coordinates and the distinct output rows at each point."""

    points: np.ndarray
    counts: np.ndarray
    rows: np.ndarray
    starts: np.ndarray

    @classmethod
    def collect(cls, result, rows):
        xy = result.pairs[rows, 1:3]
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        xy = xy[order]
        starts = np.flatnonzero(np.any(xy[1:] != xy[:-1], axis=1)) + 1
        if len(rows):
            starts = np.insert(starts, 0, 0)
        return cls(xy[starts], np.diff(starts, append=len(rows)), rows[order], starts)

    def members(self, group):
        start = self.starts[group]
        return self.rows[start : start + self.counts[group]]


def analyze(data, mode, construction):
    """Compute full, untruncated intervals in a worker, with no viewer access."""
    f = to_filtration(data, mode)
    # Include cutoffs just outside the observed values (e.g. float32(0.7)
    # versus 0.7) and keep the same axes across probability maps.
    low, high = (0.0, 1.0) if mode == "probability" else (float(f.min()), float(f.max()))
    pairs = cripser.compute_ph(
        f,
        filtration=construction,
        maxdim=f.ndim - 1,
        n_threads=thread_limit(),
    )
    return Result(pairs, f.shape, mode, construction, low, high)

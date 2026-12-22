"""Persistence and selection logic. No Qt or napari imports."""

import csv
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import prod

import cripser
import numpy as np

# Independent frames computed at once, and the voxels they may hold as float64
# copies in total. 2**25 voxels take 256 MiB.
PARALLEL_FRAMES = 4
PARALLEL_VOXELS = 2**25


def validate_image(data):
    """Check shape and dtype without reading any values from a lazy array."""
    shape = getattr(data, "shape", None)
    if shape is None or not hasattr(data, "dtype") or not hasattr(data, "__getitem__"):
        raise TypeError("Select a layer backed by a NumPy or lazy array.")
    if len(shape) not in (2, 3, 4) or 0 in shape:
        raise ValueError("Choose a nonempty 2D, 3D or 4D image.")
    if np.dtype(data.dtype).kind not in "buif":
        raise ValueError("The image must have real, scalar values.")


def is_lazy(data):
    """Dask, Zarr and HDF5 arrays read their values only when indexed."""
    return not isinstance(data, np.ndarray)


def to_filtration(data, mode):
    """Make one owned float64 buffer for either a full image or a mask plane."""
    validate_image(data)
    f = np.array(np.asarray(data), dtype=np.float64, order="K", copy=True)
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
class Options:
    label: int | None = None
    spacing: tuple[float, ...] | None = None
    representatives: bool = False
    by_frame: bool = False
    # None selects thread_limit().
    threads: int | None = None


def frame_plan(shape, options):
    """Split the threads between frames. Return (frames at once, threads per frame)."""
    count, *spatial = shape
    threads = thread_limit() if options.threads is None else options.threads
    if options.representatives:
        # The extra reduction can already dominate the memory of a single frame.
        return 1, threads
    try:
        budget = threads or int(os.environ["CRIPSER_NUM_THREADS"])
    except (KeyError, ValueError):
        return 1, threads
    # CubicalRipser computes H0 and H1 of a 2D image on two threads in any case.
    needed = 2 if len(spatial) == 2 else 1
    at_once = min(PARALLEL_FRAMES, budget // needed, count, PARALLEL_VOXELS // prod(spatial))
    return (at_once, budget // at_once) if at_once > 1 else (1, threads)


def validate_spacing(spacing, rank):
    if len(spacing) != rank or not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Choose one positive, finite spacing for each spatial axis.")


def signed_distance(mask, spacing=None):
    """Negative inside the label. Count the space just outside the image as background."""
    from scipy.ndimage import distance_transform_edt

    if spacing is not None:
        validate_spacing(spacing, mask.ndim)
    inner = distance_transform_edt(np.pad(mask, 1), sampling=spacing)
    outer = distance_transform_edt(~mask, sampling=spacing)
    outer -= inner[(slice(1, -1),) * mask.ndim]
    return outer


@dataclass(frozen=True)
class Result:
    pairs: np.ndarray
    shape: tuple[int, ...]
    mode: str
    construction: str
    low: float
    high: float
    options: Options = Options()
    frame: int | None = None
    cycles: list | None = None
    field: np.ndarray | None = None

    @property
    def creators(self):
        return self.pairs[:, 3 : 3 + len(self.shape)]

    @property
    def destroyers(self):
        # 2D and 3D use three columns per location. Full 4D uses four.
        start = 7 if len(self.shape) == 4 else 6
        return self.pairs[:, start : start + len(self.shape)]

    def betti(self, level):
        """Count the intervals alive at a filtration level, in each dimension."""
        dims, birth, death = self.pairs[:, :3].T
        alive = dims[(birth <= level) & (level < death)].astype(np.intp)
        return np.bincount(alive, minlength=len(self.shape))

    def in_layer(self, coords):
        """Lift spatial coordinates into a movie, preserving the missing sentinel."""
        if self.frame is None:
            return coords
        times = np.where(coords[..., :1] < 0, -1, self.frame)
        return np.concatenate((times, coords), axis=-1)

    def select(self, dimension, minimum=0.0, section=(), roi=None):
        """Require the *same* valid endpoint to satisfy all spatial predicates."""
        dim, birth, death = self.pairs[:, :3].T
        rows = np.flatnonzero((dim == dimension) & (death - birth >= minimum))
        if not section and roi is None:
            return rows

        def inside(locations):
            points = self.in_layer(locations[rows])
            valid = points[:, 0] >= 0
            for axis, index in section:
                valid &= points[:, axis] == index
            if roi is not None:
                valid &= roi.contains(points)
            return valid

        return rows[inside(self.creators) | inside(self.destroyers)]

    def nearest_first(self, rows, section):
        if not section or len(rows) < 2:
            return rows
        axes, indices = zip(*section, strict=True)

        def distance(locations):
            pts = self.in_layer(locations[rows])
            return np.where(pts[:, 0] >= 0, np.sum((pts[:, axes] - indices) ** 2, axis=1), np.inf)

        shortest = np.minimum(distance(self.creators), distance(self.destroyers))
        return rows[np.argsort(shortest, kind="stable")]

    def cycle_rows(self, row):
        """Use the whole diagram: an ROI can hide an equally valid generator."""
        return np.flatnonzero(np.all(self.pairs[:, :3] == self.pairs[row, :3], axis=1))

    def export(self, path, rows):
        export_tables(path, [(self, rows)])


def export_tables(path, tables):
    """One header per file. Within a series (frame, row) identifies a pair."""
    first = tables[0][0]
    columns = [
        f"{role}_{i}" for role in ("creator", "destroyer") for i in range(len(first.shape))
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
                "frame",
                "label",
                "spacing",
            ]
        )
        for result, rows in tables:
            creators, destroyers = result.creators, result.destroyers
            spacing = " ".join(map(str, result.options.spacing or ()))
            for row in rows:
                dim, birth, death = result.pairs[row, :3]
                writer.writerow(
                    [
                        int(row),
                        int(dim),
                        birth,
                        death,
                        death - birth,
                        original_level(birth, result.mode),
                        original_level(death, result.mode) if np.isfinite(death) else "",
                        *map(int, creators[row]),
                        *map(int, destroyers[row]),
                        result.mode,
                        result.construction,
                        cripser.__version__,
                        result.frame,
                        result.options.label,
                        spacing,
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


def _analyze_one(data, mode, construction, options, frame):
    data = np.asarray(data)
    field = None
    if mode in ("binary", "distance"):
        if options.label is None:
            raise ValueError("Choose a label number.")
        mask = data == options.label
        if not mask.any():
            if frame is None:
                raise ValueError(f"Label {options.label} is absent from this image.")
            # Do not invent a component at a background level in a missing frame.
            cycles = [] if options.representatives else None
            empty = np.empty((0, 9))
            return Result(empty, data.shape, mode, construction, 0, 0, options, frame, cycles)
        if mode == "binary":
            f = (~mask).astype(np.float64)
        else:
            f = field = signed_distance(mask, options.spacing)
    else:
        f = to_filtration(data, mode)
    low, high = (
        (0.0, 1.0) if mode in ("probability", "binary") else (float(f.min()), float(f.max()))
    )
    if mode == "distance":
        # Keep the original mask accessible even for a completely filled image.
        high = max(high, 0.0)
    output = cripser.compute_ph(
        f,
        filtration=construction,
        maxdim=f.ndim - 1,
        n_threads=thread_limit() if options.threads is None else options.threads,
        representatives=options.representatives,
    )
    pairs, cycles = output if options.representatives else (output, None)
    return Result(pairs, f.shape, mode, construction, low, high, options, frame, cycles, field)


def iter_frames(data, mode, construction, options, stopped=lambda: False):
    """Yield independently computed frames in order, reading one at a time.

    A few frames are computed at once. Closing the generator, or a true value of
    ``stopped()``, waits for these and starts no others.
    """
    validate_image(data)
    count, *spatial = data.shape
    if len(spatial) not in (2, 3):
        raise ValueError("Use a (t, y, x) or (t, z, y, x) image.")
    at_once, threads = frame_plan(data.shape, options)
    options = replace(options, threads=threads)
    if at_once == 1:
        for i in range(count):
            if stopped():
                return
            yield _analyze_one(np.asarray(data[i]), mode, construction, options, i)
        return
    pending = deque()
    with ThreadPoolExecutor(at_once, thread_name_prefix="cripser-frame") as pool:
        try:
            for i in range(count):
                if stopped():
                    return
                # Read here, since some lazy sources are not safe to share.
                volume = np.asarray(data[i])
                if stopped():
                    return
                pending.append(pool.submit(_analyze_one, volume, mode, construction, options, i))
                if len(pending) == at_once:
                    yield pending.popleft().result()
            while pending and not stopped():
                yield pending.popleft().result()
        finally:
            for frame in pending:
                frame.cancel()


def combine_frames(frames):
    """Use one filtration range for all the diagrams and their shared slider."""
    label = frames[0].options.label
    if label is not None and not any(len(r.pairs) for r in frames):
        raise ValueError(f"Label {label} is absent from all frames.")
    low = min(r.low for r in frames)
    high = max(r.high for r in frames)
    return tuple(replace(r, low=low, high=high) for r in frames)


def analyze(data, mode, construction, options=Options()):
    """One full complex, or independent spatial frames with shared diagram axes."""
    if options.by_frame:
        return combine_frames(list(iter_frames(data, mode, construction, options)))
    validate_image(data)
    return _analyze_one(data, mode, construction, options, None)

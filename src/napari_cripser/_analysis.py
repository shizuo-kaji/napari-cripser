"""Persistence and selection logic. No Qt or napari imports."""

import csv
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from math import prod

import cripser
import numpy as np

# Independent frames computed at once, and the voxels they may hold in total.
# The computation of 2**25 voxels takes about 1 GiB.
PARALLEL_FRAMES = 8
PARALLEL_VOXELS = 2**25
# A larger volume makes good use of several threads itself.
SMALL_VOLUME = 2**18
# An estimate for each voxel of the computation without cycles.
PH_BYTES = 24
# Rows of a table converted at once, which bounds the memory of an export.
EXPORT_ROWS = 2**14
# The most blocks of a lifetime map, by default in one frame and for all frames.
MAP_BLOCKS = 2**12
MOST_BLOCKS = 2**24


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
    """Return the filtration of a full image or a mask plane with its exact values.

    CubicalRipser reads the common types without a float64 copy. In the mode
    ``"dark"`` this is the input itself, which must not be written to.
    """
    validate_image(data)
    f = np.asarray(data)
    lo, hi = float(f.min()), float(f.max())
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Remove NaN and infinite values before computing.")
    if mode == "probability":
        if lo < 0 or hi > 1:
            raise ValueError("Probabilities must be in [0, 1]. Try Bright first.")
        return np.subtract(1.0, f, dtype=np.float64)
    if mode == "bright":
        # float32 holds every integer of up to 16 bits. Subtraction avoids -0.0.
        exact = np.float32 if np.can_cast(f.dtype, np.float32) else np.float64
        return np.subtract(0.0, f, dtype=exact)
    if mode != "dark":
        raise ValueError(f"Unknown filtration mode {mode!r}")
    return f


def sublevel(f, level, out=None):
    """Compare as float64. NumPy would round the level to the type of a float32 image."""
    return np.less_equal(f, level, out=out, signature="dd->?")


def original_level(value, mode):
    """Convert a finite filtration level back to the input scale."""
    if mode == "probability":
        return 1.0 - value
    if mode == "bright":
        return 0.0 - value
    return value


def thread_limit():
    """Honour explicit CubicalRipser settings, otherwise leave room for Qt."""
    if os.environ.get("CRIPSER_NUM_THREADS"):
        return 0
    return max(1, (os.cpu_count() or 2) - 1)


def shared_threads(threads=None):
    """The number of threads to divide between computations, or 1 if it is unknown."""
    threads = thread_limit() if threads is None else threads
    if threads == 0:
        setting = os.environ.get("CRIPSER_NUM_THREADS", "")
        threads = int(setting) if setting.isdecimal() else 0
    return max(1, threads)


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
    budget = shared_threads(threads)
    # CubicalRipser computes H0 and H1 of a 2D image on two threads in any case.
    needed = 2 if len(spatial) == 2 else 1
    size = prod(spatial)
    most = PARALLEL_FRAMES if needed == 2 or size <= SMALL_VOLUME else PARALLEL_FRAMES // 2
    at_once = min(most, budget // needed, count, PARALLEL_VOXELS // size)
    return (at_once, budget // at_once) if at_once > 1 else (1, threads)


def block_size(shape, intervals, frames=1, wanted=0):
    """Choose the edge length of the blocks of a map.

    Zero selects at most as many blocks as there are intervals in a frame.
    """
    most = MOST_BLOCKS // frames
    if not wanted:
        most = min(most, MAP_BLOCKS, intervals)
    block = min(max(1, wanted), max(shape))
    while block < max(shape) and prod(-(-n // block) for n in shape) > most:
        block += 1
    return block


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

    @cached_property
    def order(self):
        """All rows sorted by birth and death. Equal intervals keep their row order."""
        return np.lexsort((self.pairs[:, 2], self.pairs[:, 1]))

    def statistics(self):
        """Summarize the finite intervals of each dimension by 40 numbers.

        The columns are named by ``cripser.PERSISTENCE_STATISTICS``. A dimension
        without finite intervals has a row of zeros.
        """
        return cripser.persistence_statistics(
            self.pairs, homology_dims=range(len(self.shape)), dtype=np.float64
        )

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

    def lifetime_map(self, dimension, rows=None, block=1):
        """Sum the lifetimes of the finite intervals in blocks of pixels.

        A component counts at the pixel of its birth and any other class at the
        pixel of its death, which both lie inside. The blocks have ``block``
        pixels along each axis, or fewer at the end. By default, ``rows`` are all
        intervals of the dimension.
        """
        block = int(block)
        if block < 1:
            raise ValueError("A block must have at least one pixel.")
        rows = self.select(dimension) if rows is None else rows
        life = self.pairs[rows, 2] - self.pairs[rows, 1]
        finite = np.isfinite(life)
        places = (self.creators if dimension == 0 else self.destroyers)[rows][finite]
        grid = tuple(-(-n // block) for n in self.shape)
        cells = np.ravel_multi_index(tuple(places.astype(np.intp).T // block), grid)
        # The same sums as cripser.create_PH_histogram_volume, but without sorting.
        sums = np.bincount(cells, life[finite], minlength=prod(grid)).reshape(grid)
        # NumPy returns integers when there is nothing to count.
        return sums.astype(np.float64, copy=False)

    def cycle_rows(self, row):
        """Use the whole diagram: an ROI can hide an equally valid generator."""
        return np.flatnonzero(np.all(self.pairs[:, :3] == self.pairs[row, :3], axis=1))

    def export(self, path, rows):
        export_tables(path, [(self, rows)])


SOURCE_COLUMNS = ("mode", "construction", "cripser_version", "frame", "label", "spacing")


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
                *SOURCE_COLUMNS,
            ]
        )
        for result, rows in tables:
            rows = np.fromiter(rows, dtype=np.intp)
            source = _source(result)
            for start in range(0, len(rows), EXPORT_ROWS):
                lines = _pair_lines(result, rows[start : start + EXPORT_ROWS])
                writer.writerows((*line, *source) for line in lines)


def _pair_lines(result, rows):
    dim, birth, death = result.pairs[rows, :3].T
    values = [birth, death, death - birth, original_level(birth, result.mode)]
    level = original_level(death, result.mode).tolist()
    places = np.hstack((result.creators[rows], result.destroyers[rows])).astype(np.intp)
    return zip(
        rows.tolist(),
        dim.astype(np.intp).tolist(),
        *(column.tolist() for column in values),
        (x if finite else "" for x, finite in zip(level, np.isfinite(death), strict=True)),
        *places.T.tolist(),
        strict=True,
    )


def _source(result):
    """The values below the columns mode, construction, ..., spacing."""
    return [
        result.mode,
        result.construction,
        cripser.__version__,
        result.frame,
        result.options.label,
        " ".join(map(str, result.options.spacing or ())),
    ]


def export_statistics(path, results):
    """One row per frame and dimension, before any filter of the dock."""
    names = ["dimension", "essential", *cripser.PERSISTENCE_STATISTICS, *SOURCE_COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for result in results:
            dims = result.pairs[np.isinf(result.pairs[:, 2]), 0].astype(np.intp)
            essential = np.bincount(dims, minlength=len(result.shape))
            for dim, row in enumerate(result.statistics().tolist()):
                writer.writerow([dim, essential[dim], *row, *_source(result)])


@dataclass(frozen=True)
class Groups:
    """Exact diagram coordinates and the distinct output rows at each point."""

    points: np.ndarray
    counts: np.ndarray
    rows: np.ndarray
    starts: np.ndarray

    @classmethod
    def collect(cls, result, rows):
        chosen = np.zeros(len(result.pairs), dtype=bool)
        chosen[rows] = True
        rows = result.order[chosen[result.order]]
        xy = result.pairs[rows, 1:3]
        starts = np.flatnonzero(np.any(xy[1:] != xy[:-1], axis=1)) + 1
        if len(rows):
            starts = np.insert(starts, 0, 0)
        return cls(xy[starts], np.diff(starts, append=len(rows)), rows, starts)

    def count_alive(self, levels):
        """Count the intervals with birth <= t < death at increasing levels t."""
        change = np.zeros(len(levels) + 1)
        for ends, sign in zip(self.points.T, (1, -1), strict=True):
            first = np.searchsorted(levels, ends, side="left")
            change += sign * np.bincount(first, self.counts, minlength=len(change))
        return np.cumsum(change[:-1]).astype(np.intp)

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
            f = ~mask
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
    if cycles is not None:
        # The nested lists take about six times the memory.
        cycles = [np.array(cycle, dtype=np.int32) for cycle in cycles]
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
            volume = np.asarray(data[i])
            if stopped():
                return
            yield _analyze_one(volume, mode, construction, options, i)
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

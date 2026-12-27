"""Betti numbers of every label in a segmentation. No Qt or napari imports."""

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from time import perf_counter

import cripser
import numpy as np
from scipy.ndimage import find_objects

from ._analysis import shared_threads, thread_limit, validate_image

# find_objects allocates about 56 bytes for each number up to the largest ID.
DIRECT_IDS = 1_000_000
# Small labels are stacked along axis 0 and computed together. CubicalRipser
# limits an axis of a volume to 32,760 voxels.
BATCH_VOXELS = 2**17
BATCH_LENGTH = 2**14
PARALLEL_BATCHES = 8
# Above this size, labels are computed one at a time on all threads.
LARGE_LABEL = 2**20


@dataclass(frozen=True)
class LabelTable:
    """One row per label, or per frame and label, with one pixel of each label."""

    columns: dict[str, np.ndarray]
    points: np.ndarray
    construction: str

    def __len__(self):
        return len(self.points)

    def export(self, path):
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([*self.columns, "construction", "cripser_version"])
            for values in zip(*self.columns.values(), strict=True):
                writer.writerow([*values, self.construction, cripser.__version__])


def _find_labels(labels):
    """Return the nonzero IDs with their bounding boxes, including sparse IDs."""
    if labels.dtype == bool:
        labels = labels.astype(np.uint8)
    if labels.min() >= 0 and labels.max() <= DIRECT_IDS:
        boxes = find_objects(labels)
        return [(i, box) for i, box in enumerate(boxes, 1) if box is not None]
    flat = labels.ravel()
    where = np.flatnonzero(flat)
    ids, inverse = np.unique(flat[where], return_inverse=True)
    sides, stride = [], labels.size
    for n in labels.shape:
        stride //= n
        positions = where // stride % n
        start, stop = np.full(len(ids), n), np.zeros(len(ids), dtype=np.intp)
        np.minimum.at(start, inverse, positions)
        np.maximum.at(stop, inverse, positions)
        sides.append(
            [slice(a, b + 1) for a, b in zip(start.tolist(), stop.tolist(), strict=True)]
        )
    return list(zip(ids, zip(*sides, strict=True), strict=True))


def _inner_pixel(mask, size):
    """The center of the box if it belongs to the label, or its middle pixel."""
    center = tuple((n - 1) // 2 for n in mask.shape)
    if mask[center]:
        return center
    return np.unravel_index(np.flatnonzero(mask)[size // 2], mask.shape)


def _batches(found):
    """Yield positions in the list of labels whose crops fit into one stack.

    Boxes of similar shape follow each other, which leaves little empty space.
    A label above the limits has a stack of its own.
    """
    sides = [[s.stop - s.start for s in box] for _, box in found]
    batch, length, widest = [], 0, []
    for k in np.lexsort(np.array(sides).T).tolist():
        rows, *widths = sides[k]
        if batch:
            length += rows + 1
            widest = list(map(max, widest, widths))
            if length > BATCH_LENGTH or length * prod(widest) > BATCH_VOXELS:
                yield batch
                batch = []
        if not batch:
            length, widest = rows + 1, widths
        batch.append(k)
    if batch:
        yield batch


def _count_batch(volume, labels, construction, threads):
    """Return (size, Betti numbers) and one pixel for each (ID, bounding box).

    The complex of a label contains no cells outside its box. An empty layer
    separates the boxes, so no cell belongs to two labels. The first
    coordinate of a creator then tells the label of its interval.
    """
    rank = volume.ndim
    crops = [volume[box] for _, box in labels]
    ends = np.cumsum([crop.shape[0] + 1 for crop in crops])
    widest = np.max([crop.shape[1:] for crop in crops], axis=0)
    outside = np.ones((ends[-1] - 1, *widest), dtype=np.uint8)
    sizes, points = [], []
    for (label, box), crop, end in zip(labels, crops, ends.tolist(), strict=True):
        mask = crop == label
        place = (slice(end - 1 - crop.shape[0], end - 1), *(slice(n) for n in crop.shape[1:]))
        outside[place] = ~mask
        size = np.count_nonzero(mask)
        sizes.append(size)
        inner = _inner_pixel(mask, size)
        points.append([s.start + int(i) for s, i in zip(box, inner, strict=True)])
    # The threshold leaves out the background.
    pairs = cripser.compute_ph(
        outside, filtration=construction, maxdim=rank - 1, threshold=1.0, n_threads=threads
    )
    owner = np.searchsorted(ends, pairs[:, 3], side="right")
    index = owner * rank + pairs[:, 0].astype(np.intp)
    betti = np.bincount(index, minlength=len(labels) * rank).reshape(-1, rank)
    return np.column_stack((sizes, betti)), np.array(points)


def _count_unless(stopped, *batch):
    """Return None for a batch that waited in the queue until a stop."""
    return None if stopped() else _count_batch(*batch)


def iter_labels(data, construction="V", by_frame=False, stopped=lambda: False):
    """Yield (finished frames, finished labels) and return a LabelTable.

    A true value of ``stopped()`` waits for the batches in progress, starts no
    others and returns None.
    """
    validate_image(data)
    if np.dtype(data.dtype).kind not in "bui":
        raise ValueError("Choose a Labels layer with integer IDs.")
    rank = len(data.shape) - by_frame
    if rank < 2:
        raise ValueError("Use a (t, y, x) or (t, z, y, x) image.")
    threads = shared_threads()
    # CubicalRipser computes H0 and H1 of a 2D image on two threads in any case.
    workers = min(PARALLEL_BATCHES, max(1, threads // 2 if rank == 2 else threads))
    frames, ids, counts, points = [], [], [np.empty((0, rank + 1), np.int64)], []
    done = 0
    shown = perf_counter()
    with ThreadPoolExecutor(workers, thread_name_prefix="cripser-label") as pool:
        try:
            for t in range(data.shape[0] if by_frame else 1):
                if stopped():
                    return None
                if perf_counter() - shown > 0.1:
                    yield t, done
                    shown = perf_counter()
                volume = np.asarray(data[t] if by_frame else data)
                found = _find_labels(volume)
                if stopped():
                    return None
                if not found:
                    continue
                jobs, large = [], []
                for batch in _batches(found):
                    labels = [found[k] for k in batch]
                    if prod(s.stop - s.start for s in labels[0][1]) > LARGE_LABEL:
                        large.append((labels, batch, None))
                    else:
                        job = pool.submit(_count_unless, stopped, volume, labels, construction, 1)
                        jobs.append((labels, batch, job))
                count = np.empty((len(found), rank + 1), dtype=np.int64)
                inner = np.empty((len(found), rank), dtype=np.intp)
                # Wait for the pool before a large label takes all threads.
                for labels, batch, job in jobs + large:
                    if job is not None:
                        result = job.result()
                    else:
                        result = _count_unless(
                            stopped, volume, labels, construction, thread_limit()
                        )
                    if result is None:
                        return None
                    count[batch], inner[batch] = result
                    done += len(batch)
                    if perf_counter() - shown > 0.1:
                        yield t, done
                        shown = perf_counter()
                frames += [t] * len(found)
                ids += [label for label, _ in found]
                counts.append(count)
                points.append(np.insert(inner, 0, t, axis=1) if by_frame else inner)
        finally:
            # After a stop or an error, only the batches in progress are finished.
            pool.shutdown(cancel_futures=True)
    # IDs above the int64 range are valid in an unsigned layer.
    id_type = np.uint8 if np.dtype(data.dtype) == bool else data.dtype
    columns = {"frame": np.array(frames, dtype=np.int64)} if by_frame else {}
    columns["label"] = np.array(ids, dtype=id_type)
    names = ["size", *(f"betti_{i}" for i in range(rank))]
    columns.update(zip(names, np.concatenate(counts).T, strict=True))
    points = np.concatenate([np.empty((0, len(data.shape)), dtype=np.intp), *points])
    return LabelTable(columns, points, construction)


def summarize_labels(data, construction="V", by_frame=False):
    """Run iter_labels to the end."""
    steps = iter_labels(data, construction, by_frame)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value

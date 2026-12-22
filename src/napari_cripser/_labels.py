"""Betti numbers of every label in a segmentation. No Qt or napari imports."""

import csv
from dataclasses import dataclass
from time import perf_counter

import cripser
import numpy as np
from scipy.ndimage import find_objects

from ._analysis import thread_limit, validate_image

# find_objects allocates about 56 bytes for each number up to the largest ID.
DIRECT_IDS = 1_000_000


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


def iter_labels(data, construction="V", by_frame=False):
    """Yield (finished frames, finished labels) and return a LabelTable.

    The complex of a label contains no cells outside its bounding box. Each
    label is therefore computed on this crop alone.
    """
    validate_image(data)
    if np.dtype(data.dtype).kind not in "bui":
        raise ValueError("Choose a Labels layer with integer IDs.")
    rank = len(data.shape) - by_frame
    if rank < 2:
        raise ValueError("Use a (t, y, x) or (t, z, y, x) image.")
    rows, points = [], []
    shown = perf_counter()
    for t in range(data.shape[0] if by_frame else 1):
        # A stop takes effect here even in a movie without any labels.
        if perf_counter() - shown > 0.1:
            yield t, len(rows)
            shown = perf_counter()
        volume = np.asarray(data[t] if by_frame else data)
        for label, box in _find_labels(volume):
            mask = volume[box] == label
            dims, birth, death = cripser.compute_ph(
                (~mask).astype(np.float64),
                filtration=construction,
                maxdim=rank - 1,
                n_threads=thread_limit() if mask.size > 2**20 else 1,
            )[:, :3].T
            betti = np.bincount(dims[(birth <= 0) & (death > 0)].astype(np.intp), minlength=rank)
            size = np.count_nonzero(mask)
            rows.append((t, label, size, *betti))
            inner = [s.start + int(i) for s, i in zip(box, _inner_pixel(mask, size), strict=True)]
            points.append([t, *inner] if by_frame else inner)
            if perf_counter() - shown > 0.1:
                yield t, len(rows)
                shown = perf_counter()
    names = ["frame", "label", "size", *(f"betti_{i}" for i in range(rank))]
    values = zip(*rows, strict=True) if rows else [()] * len(names)
    # IDs above the int64 range are valid in an unsigned layer.
    id_type = np.uint8 if np.dtype(data.dtype) == bool else data.dtype
    columns = {
        name: np.array(v, dtype=id_type if name == "label" else np.int64)
        for name, v in zip(names, values, strict=True)
    }
    if not by_frame:
        del columns["frame"]
    points = np.array(points, dtype=np.intp).reshape(-1, len(data.shape))
    return LabelTable(columns, points, construction)


def summarize_labels(data, construction="V", by_frame=False):
    """Run iter_labels to the end."""
    steps = iter_labels(data, construction, by_frame)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value

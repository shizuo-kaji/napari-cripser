"""Zigzag persistence at a fixed level of the frame-wise filtration."""

import csv
from itertools import combinations, product
from math import ceil, floor

import cripser
import numpy as np

from ._analysis import original_level, to_filtration, validate_image


def _movie_masks(data, frames, level):
    """Threshold the complete movie at one level of the frame-wise filtration."""
    validate_image(data)
    if (
        len(data.shape) not in (3, 4)
        or len(frames) != data.shape[0]
        or any(r.frame != i or r.shape != data.shape[1:] for i, r in enumerate(frames))
    ):
        raise ValueError("Compute PH for the complete movie before computing a barcode.")
    if not np.isfinite(level):
        raise ValueError("Choose a finite threshold.")

    # Allocate one contiguous Boolean sequence. Read and convert one frame at a
    # time to preserve the exact float64 thresholds used in the diagram.
    masks = np.empty(data.shape, dtype=bool)
    for i, (result, mask) in enumerate(zip(frames, masks, strict=True)):
        if not len(result.pairs):
            # A missing label stays absent even at the background level.
            mask.fill(False)
        elif result.mode == "binary":
            np.not_equal(np.asarray(data[i]), result.options.label, out=mask)
            np.less_equal(mask, level, out=mask)
        elif result.mode == "distance":
            np.less_equal(result.field, level, out=mask)
        else:
            np.less_equal(to_filtration(data[i], result.mode), level, out=mask)
    return masks


def _zigzag(masks, construction, connect):
    return cripser.compute_zigzag(
        masks, filtration=construction, connect=connect, maxdim=masks.ndim - 2
    )


def compute_barcode(data, frames, level, connect):
    """Return all zigzag intervals for the complete sequence, before display filters.

    The native routine uses inclusive first and last positions in units of frames.
    Integer positions denote observations and half-integers denote the union or
    intersection of neighboring cubical complexes.
    """
    return _zigzag(_movie_masks(data, frames, level), frames[0].construction, connect)


def locate_barcode(data, frames, level, connect):
    """Return the zigzag intervals together with changed_pixels."""
    masks = _movie_masks(data, frames, level)
    construction = frames[0].construction
    table = _zigzag(masks, construction, connect)
    return table, changed_pixels(masks, table, construction, connect)


def changed_pixels(masks, table, construction, connect):
    """Return the pixels whose change starts and ends each bar, of shape (n, 2, rank).

    A row of the table gives the anchor of the cell that is added or deleted.
    The pixel that adds or deletes this cell can be a neighbor of the anchor. The
    cell itself follows from its dimension and from the two frames around the
    step. A bar that starts at frame 0 gets a pixel of its cell in this frame. A
    bar that reaches the last frame gets -1 as its second pixel.
    """
    rank = masks.ndim - 1
    result = np.full((len(table), 2, rank), -1, dtype=np.intp)
    shape = np.array(masks.shape[1:])

    def sample(frame, points):
        inside = np.all((points >= 0) & (points < shape), axis=1) & (frame >= 0)
        values = np.zeros(len(points), dtype=bool)
        values[inside] = masks[(frame[inside], *points[inside].T)]
        return values

    for side, first in enumerate((3, 6)):
        anchors = table[:, first : first + rank].astype(np.intp)
        # The position reached by the step that starts the bar, or follows its end.
        position = table[:, 1 + side] + side / 2
        after = np.ceil(position).astype(np.intp)
        # Unions grow on the way to a half step, intersections shrink.
        added = ((position % 1 != 0) == (connect == "union")) | (after == 0)
        # A cell of dimension d creates a class in H_d or destroys one in H_(d-1)
        # when it is added. Its deletion has the opposite effect.
        dimensions = table[:, 0].astype(np.intp) + (added == bool(side))
        valid = np.all(anchors >= 0, axis=1)
        for cell_dim in range(rank + 1):
            left = np.flatnonzero(valid & (dimensions == cell_dim))
            for axes in combinations(range(rank), cell_dim):
                # V: the vertices of the cell. T: the pixels that contain the cell.
                if construction == "V":
                    steps = [(0, 1) if axis in axes else (0,) for axis in range(rank)]
                else:
                    steps = [(0,) if axis in axes else (0, -1) for axis in range(rank)]
                offsets = np.array(list(product(*steps)))
                old, new = (
                    np.array([sample(after[left] - back, anchors[left] + d) for d in offsets])
                    for back in (1, 0)
                )
                contains = np.all if construction == "V" else np.any
                changed = contains(old, axis=0) != contains(new, axis=0)
                pixels = (old != new) & (new == added[left])
                found = changed & pixels.any(axis=0)
                rows = left[found]
                result[rows, side] = anchors[rows] + offsets[pixels.argmax(axis=0)[found]]
                left = left[~found]
    return result


def bar_endpoints(interval, pixels):
    """Return (role, coordinates with time) for the changed pixels of one bar.

    An endpoint at a half step belongs to the change between two observations.
    It is listed on both of these frames. A bar that reaches the last frame has
    no second endpoint.
    """
    points = []
    for role, position, pixel in zip(("start", "end"), interval[1:3], pixels, strict=True):
        if np.all(pixel >= 0):
            points += [(role, (t, *pixel)) for t in sorted({floor(position), ceil(position)})]
    return points


def export_barcode(path, barcode, frames, level, connect, dimension):
    """Save native row identities and positions, including connector-only bars."""
    result = frames[0]
    rank = len(result.shape)
    columns = [f"{role}_{i}" for role in ("creator", "destroyer") for i in range(rank)]
    metadata = [
        level,
        original_level(level, result.mode),
        result.mode,
        result.construction,
        connect,
        len(frames),
        result.options.label,
        " ".join(map(str, result.options.spacing or ())),
        cripser.__version__,
    ]
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "row",
                "dimension",
                "first_position",
                "last_position",
                "first_kind",
                "last_kind",
                "first_frame",
                "last_frame",
                *columns,
                "level",
                "input_level",
                "mode",
                "construction",
                "connect",
                "n_frames",
                "label",
                "spacing",
                "cripser_version",
            ]
        )
        for row in np.flatnonzero(barcode[:, 0] == dimension):
            interval = barcode[row]
            start, end = interval[1:3]
            first, last = ceil(start), floor(end)
            writer.writerow(
                [
                    int(row),
                    dimension,
                    start,
                    end,
                    "frame" if start == first else "connector",
                    "frame" if end == last else "connector",
                    first if first <= last else None,
                    last if first <= last else None,
                    *map(int, interval[3 : 3 + rank]),
                    *map(int, interval[6 : 6 + rank]),
                    *metadata,
                ]
            )


def same_counts():
    """Two four-frame Labels movies with one hole per frame and different barcodes."""
    y, x = np.ogrid[-24:25, -44:45]
    fixed = np.zeros((4, 49, 89), dtype=np.uint8)
    fixed[:, 4:-4, 4:-4] = 1
    fixed[:, (x + 20) ** 2 + y**2 <= 10**2] = 0
    replaced = fixed.copy()
    replaced[2:] = fixed[2:, :, ::-1]
    return [
        (
            data,
            {
                "name": name,
                "axis_labels": ("time", "y", "x"),
                "visible": data is replaced,
                "metadata": {"cripser_time": True, "cripser_same_counts": True},
            },
            "labels",
        )
        for data, name in ((fixed, "Persistent hole"), (replaced, "Replaced hole"))
    ]

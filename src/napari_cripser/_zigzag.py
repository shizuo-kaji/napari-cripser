"""Zigzag persistence at a fixed level of the frame-wise filtration."""

import csv
from math import ceil, floor

import cripser
import numpy as np

from ._analysis import original_level, to_filtration, validate_image


def compute_barcode(data, frames, level, connect):
    """Return all zigzag intervals for the complete sequence, before display filters.

    The native routine uses inclusive first and last positions in units of frames.
    Integer positions denote observations and half-integers denote the union or
    intersection of neighboring cubical complexes.
    """
    validate_image(data)
    if (
        data.ndim not in (3, 4)
        or len(frames) != len(data)
        or any(r.frame != i or r.shape != data.shape[1:] for i, r in enumerate(frames))
    ):
        raise ValueError("Compute PH for the complete movie before computing a barcode.")
    if not np.isfinite(level):
        raise ValueError("Choose a finite threshold.")

    # Allocate one contiguous Boolean sequence. Convert scalar images one frame
    # at a time to preserve the exact float64 thresholds used in the diagram.
    masks = np.empty(data.shape, dtype=bool)
    for volume, result, mask in zip(data, frames, masks, strict=True):
        if not len(result.pairs):
            # A missing label stays absent even at the background level.
            mask.fill(False)
        elif result.mode == "binary":
            np.not_equal(volume, result.options.label, out=mask)
            np.less_equal(mask, level, out=mask)
        elif result.mode == "distance":
            np.less_equal(result.field, level, out=mask)
        else:
            np.less_equal(to_filtration(volume, result.mode), level, out=mask)

    return cripser.compute_zigzag(
        masks, filtration=frames[0].construction, connect=connect, maxdim=data.ndim - 2
    )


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

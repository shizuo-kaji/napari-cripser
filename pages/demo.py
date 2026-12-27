"""Compute the data of the interactive figures with the installed plugin.

Run ``python pages/demo.py`` to write demo.json. The website replays these results.
"""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np

import napari_cripser as nc
from napari_cripser._geometry import cycle_geometry

OUT = Path(__file__).with_name("demo.json")
# The rows and columns of the mask around the pixel (81, 30) of the tutorial.
CROP = slice(75, 88), slice(21, 40)


def trails(segments):
    """Write each closed curve as its first vertex and one digit per unit step.

    The digits 0 to 3 stand for down, right, up and left. Every vertex of a cycle
    has an even degree, so that each component has a closed Eulerian trail.
    """
    steps = {(1, 0): "0", (0, 1): "1", (-1, 0): "2", (0, -1): "3"}
    neighbors = {}
    for start, direction in segments.astype(int):
        a, b = tuple(start.tolist()), tuple((start + direction).tolist())
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    curves = []
    while any(neighbors.values()):
        stack, trail = [next(v for v in neighbors if neighbors[v])], []
        while stack:
            here = stack[-1]
            if neighbors[here]:
                there = neighbors[here].pop()
                neighbors[there].remove(here)
                stack.append(there)
            else:
                trail.append(stack.pop())
        assert trail[0] == trail[-1]
        moves = np.diff(trail, axis=0).tolist()
        curves.append([*trail[0], "".join(steps[tuple(m)] for m in moves)])
    return curves


def retina():
    """All pairs of the contrast image in hundredths, the longest first."""
    layers = nc.load_sample("real-vessels")
    image = np.round(layers["Retina contrast"] * 100).astype(np.int16)
    result = nc.analyze(image, "dark", "V", cycles=True)
    pairs, cycles = [], []
    for dim in (0, 1):
        rows = result.select(dim)
        birth, death = result.pairs[rows, 1], result.pairs[rows, 2]
        rows = rows[np.lexsort((birth, birth - death))]
        table = []
        for row in rows:
            finite = np.isfinite(result.pairs[row, 2])
            ends = *result.creators[row], *(result.destroyers[row] if finite else (-1, -1))
            values = result.pairs[row, 1], result.pairs[row, 2] if finite else None, *ends
            table.append([None if v is None else int(v) for v in values])
            if dim == 1:
                cycles.append(trails(cycle_geometry(result, row)[0]))
        pairs.append(table)
    return {
        "shape": image.shape,
        "image": b64encode(image.astype("<i2").tobytes()).decode(),
        "pairs": pairs,
        "cycles": cycles,
    }


def contact():
    """Loop counts of the vessel mask before and after painting one pixel."""
    mask = nc.load_sample("real-vessels")["Vessel mask"]
    edited = mask.copy()
    edited[81, 30] = 1
    counts = [
        {c: int(nc.analyze(m, "binary", c, label=1).betti(0.5)[1]) for c in "VT"}
        for m in (mask, edited)
    ]
    rows = ["".join(map(str, row)) for row in mask[CROP].tolist()]
    return {"rows": rows, "pixel": [81 - CROP[0].start, 30 - CROP[1].start], "counts": counts}


def movies():
    """The holes and the H1 bars of both movies, for both connections."""
    found = []
    for name, movie in nc.load_sample("same-counts").items():
        frames = nc.analyze(movie, "binary", "V", label=1, by_frame=True)
        assert [int(frame.betti(0.5)[1]) for frame in frames] == [1, 1, 1, 1]
        bars = {}
        for connect in ("union", "intersection"):
            table = nc.zigzag(movie, frames, 0.5, connect)
            bars[connect] = sorted(table[table[:, 0] == 1, 1:3].tolist())
        # The frames show a rectangle with one hole, stored as [row, first, last column].
        holes, sheets = [], set()
        for frame in movie:
            rows, cols = np.nonzero(frame)
            top, left, bottom, right = (
                int(v) for v in (*rows[[0]], cols.min(), rows[-1], cols.max())
            )
            sheets.add((top, left, bottom, right))
            hole = frame[top : bottom + 1] == 0
            hole[:, :left], hole[:, right + 1 :] = False, False
            runs = [
                [top + i, *np.flatnonzero(r)[[0, -1]].tolist()]
                for i, r in enumerate(hole)
                if r.any()
            ]
            assert sum(b - a + 1 for _, a, b in runs) == hole.sum()
            holes.append(runs)
        (sheet,) = sheets
        found.append(
            {"name": name, "shape": movie.shape[1:], "sheet": sheet, "holes": holes, "bars": bars}
        )
    return found


def main():
    data = {"retina": retina(), "contact": contact(), "movies": movies()}
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT.stat().st_size:,} bytes to {OUT}")


if __name__ == "__main__":
    main()

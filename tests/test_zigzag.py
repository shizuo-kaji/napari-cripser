"""Time positions, thresholding and CSV identity for zigzag persistence."""

import csv

import cripser
import numpy as np
import pytest

from napari_cripser._analysis import Options, analyze
from napari_cripser._samples import cavities
from napari_cripser._zigzag import (
    bar_endpoints,
    changed_pixels,
    compute_barcode,
    export_barcode,
    locate_barcode,
    same_counts,
)


def _check_counts(frames, level, barcode):
    # The per-frame PH intervals are half-open. Both positions belong to a
    # zigzag interval, including the last observation and one-frame bars.
    dimensions, starts, ends = barcode[:, :3].T
    for t, r in enumerate(frames):
        dims, birth, death = r.pairs[:, :3].T
        active = dims[(birth <= level) & (level < death)]
        present = dimensions[(starts <= t) & (t <= ends)]
        np.testing.assert_array_equal(np.sort(active), np.sort(present))


@pytest.mark.parametrize("construction", ["V", "T"])
def test_one_hole_per_frame_can_give_one_or_two_bars(construction):
    for (data, properties, layer), replaced in zip(same_counts(), [False, True], strict=True):
        assert layer == "labels" and properties["metadata"]["cripser_time"]
        assert properties["visible"] == replaced
        frames = analyze(data, "binary", construction, Options(label=1, by_frame=True))
        assert [len(f.select(1)) for f in frames] == [1, 1, 1, 1]
        for connect, middle in [("union", (1, 2)), ("intersection", (1.5, 1.5))]:
            zz = compute_barcode(data, frames, 0.5, connect)
            expected = [[0, middle[0]], [middle[1], 3]] if replaced else [[0, 3]]
            np.testing.assert_array_equal(zz[zz[:, 0] == 1, 1:3], expected)
            _check_counts(frames, 0.5, zz)


@pytest.mark.parametrize("mode", ["dark", "bright", "probability"])
def test_exact_scalar_threshold(mode):
    # Using float32 arithmetic for the mask could make these two levels equal.
    data = np.full((3, 6, 8), 0.1, dtype=np.float32)
    x = float(data[0, 0, 0])
    level = {"dark": x, "bright": -x, "probability": 1.0 - x}[mode]
    frames = analyze(data, mode, "V", Options(by_frame=True))
    empty = compute_barcode(data, frames, np.nextafter(level, -np.inf), "intersection")
    assert empty.shape == (0, 9)
    filled = compute_barcode(data, frames, level, "intersection")
    np.testing.assert_array_equal(filled[:, :3], [[0, 0, 2]])


@pytest.mark.parametrize("order", ["C", "F", "strided"])
@pytest.mark.parametrize("construction", ["V", "T"])
def test_three_spatial_dimensions(order, construction):
    data = cavities()[0][0]
    data = data[..., ::-1] if order == "strided" else data.copy(order=order)
    original = data.copy()
    data.flags.writeable = False
    frames = analyze(data, "dark", construction, Options(by_frame=True))
    for connect in ("union", "intersection"):
        expected = cripser.compute_zigzag(
            data <= 2, filtration=construction, connect=connect, maxdim=2
        )
        zz = compute_barcode(data, frames, 2, connect)
        np.testing.assert_array_equal(zz, expected)
        assert np.any(zz[:, 0] == 2)
        _check_counts(frames, 2, zz)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("mode", ["binary", "distance"])
def test_missing_label_remains_empty_at_high_threshold(mode):
    data = np.full((3, 7, 9), 2, dtype=np.uint16)
    data[1, 3, 4] = 301
    opts = Options(label=301, spacing=(2.0, 1.0) if mode == "distance" else None, by_frame=True)
    frames = analyze(data, mode, "T", opts)
    for level in {0, 1, frames[0].high}:
        expected = data == 301
        if level == frames[0].high:
            expected[1] = True
        elif level == 1:
            # With the given spacings, only the horizontal neighbors enter.
            expected[1, 3, 3:6] = True
        for connect in ("union", "intersection"):
            zz = compute_barcode(data, frames, level, connect)
            ref = cripser.compute_zigzag(expected, filtration="T", connect=connect, maxdim=1)
            np.testing.assert_array_equal(zz, ref)
            _check_counts(frames, level, zz)


def test_connector_only_bar_has_no_observed_frame(tmp_path):
    # Each square has a different gap. The union alone contains a loop.
    data = np.zeros((2, 7, 7), dtype=np.uint8)
    data[:, 1:-1, 1:-1] = 255
    data[:, 2:-2, 2:-2] = 0
    data[0, 1, 3] = data[1, 5, 3] = 0
    frames = analyze(data, "bright", "T", Options(by_frame=True))
    zz = compute_barcode(data, frames, -255, "union")
    np.testing.assert_array_equal(zz[:, :3], [[0, 0, 1], [1, 0.5, 0.5]])
    _check_counts(frames, -255, zz)
    path = tmp_path / "connector.csv"
    export_barcode(path, zz, frames, -255, "union", 1)
    with path.open(encoding="utf-8", newline="") as src:
        (row,) = csv.DictReader(src)
    assert row["row"] == row["dimension"] == "1"
    assert row["first_position"] == row["last_position"] == "0.5"
    assert row["first_kind"] == row["last_kind"] == "connector"
    assert row["first_frame"] == row["last_frame"] == ""
    assert row["mode"] == "bright" and row["connect"] == "union"
    assert float(row["input_level"]) == 255 and float(row["level"]) == -255
    assert row["n_frames"] == "2" and "creator_2" not in row
    for i in range(2):
        assert int(row[f"creator_{i}"]) == zz[1, 3 + i]
        assert int(row[f"destroyer_{i}"]) == zz[1, 6 + i]


@pytest.mark.parametrize("connect", ["union", "intersection"])
@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("shape", [(6, 7), (4, 4, 5)])
def test_bars_start_and_end_at_the_pixel_that_changed(shape, construction, connect):
    rng = np.random.default_rng(23)
    masks = np.empty((300, *shape), dtype=bool)
    masks[0] = rng.random(shape) < 0.6
    flips = [None]
    for t in range(1, len(masks)):
        flips.append(tuple(int(rng.integers(n)) for n in shape))
        masks[t] = masks[t - 1]
        masks[t][flips[t]] ^= True
    table = cripser.compute_zigzag(
        masks, filtration=construction, connect=connect, maxdim=len(shape) - 1
    )
    pixels = changed_pixels(masks, table, construction, connect)
    moved = 0
    for (_, start, end, *cells), (first, last) in zip(table, pixels, strict=True):
        if start == 0:
            assert masks[0][tuple(first)]
        else:
            assert tuple(first) == flips[int(np.ceil(start))]
        if end == len(masks) - 1:
            assert np.all(last == -1)
        else:
            assert tuple(last) == flips[int(np.floor(end)) + 1]
            moved += tuple(last) != tuple(map(int, cells[3 : 3 + len(shape)]))
    # The anchor of a cell is often another pixel.
    assert len(table) > 20 and moved


def test_bar_endpoints_change_between_neighboring_frames():
    movie = same_counts()[1][0]
    frames = analyze(movie, "binary", "T", Options(label=1, by_frame=True))
    table, pixels = locate_barcode(movie, frames, 0.5, "union")
    first, second = sorted(np.flatnonzero(table[:, 0] == 1), key=lambda row: table[row, 1])
    # The first hole fills in the union with frame 2. The second one opens
    # when the pixels of frame 1 are removed from that union.
    (_, (role, (t, y, x))) = bar_endpoints(table[first], pixels[first])
    assert (role, t) == ("end", 1) and movie[1:3, y, x].tolist() == [0, 1]
    ((role, (t, y, x)),) = bar_endpoints(table[second], pixels[second])
    assert (role, t) == ("start", 2) and movie[1:3, y, x].tolist() == [1, 0]
    # A half step belongs to both neighbors, a missing end to none.
    ends = bar_endpoints(np.array([1, 0.5, 2]), np.array([[3, 4], [-1, -1]]))
    assert ends == [("start", (0, 3, 4)), ("start", (1, 3, 4))]


def test_single_volume_bar_and_csv(tmp_path):
    data = np.full((1, 5, 5, 5), 19, dtype=np.uint8)
    data[0, 2, 2, 2] = 0
    frames = analyze(
        data, "distance", "V", Options(label=19, spacing=(1.5, 2.0, 3.0), by_frame=True)
    )
    zz = compute_barcode(data, frames, 0, "intersection")
    np.testing.assert_array_equal(zz[:, :3], [[0, 0, 0], [2, 0, 0]])
    _check_counts(frames, 0, zz)
    path = tmp_path / "volume.csv"
    export_barcode(path, zz, frames, 0, "intersection", 2)
    with path.open(encoding="utf-8", newline="") as src:
        (row,) = csv.DictReader(src)
    assert row["first_frame"] == row["last_frame"] == "0"
    assert row["first_kind"] == row["last_kind"] == "frame"
    assert row["label"] == "19" and row["spacing"] == "1.5 2.0 3.0"
    assert row["construction"] == "V" and row["cripser_version"] == cripser.__version__
    assert all(row[f"destroyer_{i}"] == "-1" for i in range(3))
    assert int(row["creator_2"]) == zz[1, 5]


def test_wrong_movie_or_threshold():
    data = np.zeros((3, 4, 5))
    frames = analyze(data, "dark", "V", Options(by_frame=True))
    for source, results in ((data[0], frames), (data, frames[:-1]), (data, frames[::-1])):
        with pytest.raises(ValueError, match="complete movie"):
            compute_barcode(source, results, 0, "union")
    with pytest.raises(ValueError, match="finite"):
        compute_barcode(data, frames, np.nan, "union")

"""Array and cell conventions, using the native Python API as the reference."""

import csv
from itertools import combinations

import cripser
import numpy as np
import pytest

from napari_cripser._analysis import Options, Result, analyze, signed_distance
from napari_cripser._geometry import Region, cycle_geometry, parallelogram
from napari_cripser._samples import cavities, changing_labels


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("construction", ["V", "T"])
def test_four_coordinates_and_export(tmp_path, order, construction):
    image = np.random.default_rng(67).integers(0, 30, (4, 5, 6, 7), dtype=np.uint8)
    image = image.copy(order=order)
    image.flags.writeable = False
    result = analyze(image, "dark", construction)
    expected = cripser.compute_ph(image.astype(float), maxdim=3, filtration=construction)
    np.testing.assert_array_equal(result.pairs, expected)
    assert result.pairs.shape[1] == 11
    assert result.cycles is None
    for locations, values in (
        (result.creators, expected[:, 1]),
        (result.destroyers, expected[:, 2]),
    ):
        valid = np.isfinite(values)
        np.testing.assert_array_equal(image[tuple(locations[valid].T.astype(int))], values[valid])
        assert np.all(locations[~valid] == -1)

    row = np.flatnonzero(np.isfinite(result.pairs[:, 2]))[0]
    path = tmp_path / "four.csv"
    result.export(path, [row])
    with path.open(encoding="utf-8", newline="") as file:
        (record,) = csv.DictReader(file)
    assert record["frame"] == ""
    assert int(record["creator_3"]) == result.pairs[row, 6]
    assert int(record["destroyer_3"]) == result.pairs[row, 10]


@pytest.mark.parametrize("rank", [2, 3, 4])
@pytest.mark.parametrize("construction", ["V", "T"])
def test_cycle_sections_are_closed(rank, construction):
    # At zero this is the boundary of an n-cube. Slice through its middle
    # along each possible pair of axes. Every resulting loop must close.
    image = np.zeros((5,) * rank)
    image[(slice(1, -1),) * rank] = 1
    r = analyze(image, "dark", construction, Options(representatives=True))
    (row,) = r.select(rank - 1)
    np.testing.assert_array_equal(r.pairs[row, 1:3], [0, 1])
    for displayed in combinations(range(rank), 2):
        section = tuple((i, 2) for i in range(rank) if i not in displayed)
        lines, dots = cycle_geometry(r, row, section)
        assert len(lines) and not len(dots)
        assert lines.shape[1:] == (2, rank)
        np.testing.assert_array_equal(lines[:, 1].sum(axis=1), 1)
        for i, index in section:
            assert np.all(lines[:, 0, i] == index)
            assert np.all(lines[:, 1, i] == 0)
        vertices = np.concatenate((lines[:, 0], lines[:, 0] + lines[:, 1]))
        for i in displayed:
            assert np.all(vertices[:, i] % 1 == (0.5 if construction == "T" else 0))
        _, degree = np.unique(vertices, axis=0, return_counts=True)
        assert np.all(degree % 2 == 0)
    (component,) = r.select(0)
    lines, dots = cycle_geometry(r, component)
    assert not len(lines)
    assert dots.shape == (1, rank)
    np.testing.assert_array_equal(
        dots[0], np.asarray(r.cycles[component][0][:rank]) - (0.5 if construction == "T" else 0)
    )


def test_different_sections_and_roi_must_match_one_endpoint():
    rows = np.array(
        [
            [1, 0, 1, 0, 4, 8, 9, 1, 3, 2, 2],
            [1, 0, 1, 0, 3, 8, 9, 0, 4, 2, 2],
            [1, 0, 1, 1, 3, 8, 9, 0, 3, 2, 2],
            [0, 0, np.inf, 1, 3, 8, 9, -1, -1, -1, -1],
        ]
    )
    r = Result(rows, (2, 5, 10, 10), "dark", "V", 0.0, 1.0)
    roi = Region(np.eye(4)[:, 2:], np.zeros(2), [parallelogram(np.zeros(2), 3 * np.eye(2))])
    section = ((0, 0), (1, 3))
    np.testing.assert_array_equal(r.select(1, section=section), [1, 2])
    np.testing.assert_array_equal(r.select(1, section=section, roi=roi), [2])
    np.testing.assert_array_equal(r.cycle_rows(2), [0, 1, 2])
    assert r.nearest_first(np.array([0, 2]), section)[0] == 2
    assert not r.select(0, section=((0, -1),)).size


def test_signed_distance_spacing_and_outside_padding():
    mask = np.zeros((5, 7), dtype=bool)
    mask[2, 3] = True
    field = signed_distance(mask, spacing=(4.0, 2.0))
    assert field[2, 3] == -2
    assert field[2, 4] == 2
    assert field[3, 3] == 4
    assert field[4, 6] == 10
    full = signed_distance(np.ones_like(mask), spacing=(2.0, 1.0))
    assert full[2, 3] == -4
    assert full[0, 3] == -2
    assert full[-1, -1] == -1
    np.testing.assert_array_equal(full, full[::-1, ::-1])
    filled = analyze(np.ones_like(mask), "distance", "V", Options(label=1))
    assert filled.high == 0.0
    assert np.all(filled.field < 0)


@pytest.mark.parametrize("mode", ["binary", "distance"])
@pytest.mark.parametrize("construction", ["V", "T"])
def test_label_series_missing_class_and_cycles(mode, construction):
    labels = changing_labels()[0][0].copy(order="F")
    labels[1] = 2
    labels.flags.writeable = False
    opts = Options(label=1, representatives=True, by_frame=True)
    frames = analyze(labels, mode, construction, opts)
    assert len({(f.low, f.high) for f in frames}) == 1
    for i, r in enumerate(frames):
        assert r.frame == i
        if i == 1:
            assert r.pairs.shape == (0, 9)
            assert r.field is None
            continue
        mask = labels[i] == 1
        expected = (~mask).astype(float) if mode == "binary" else signed_distance(mask)
        np.testing.assert_array_equal(
            r.pairs, cripser.compute_ph(expected, maxdim=1, filtration=construction)
        )
        assert (r.field is None) == (mode == "binary")
        assert np.all(r.in_layer(r.creators)[:, 0] == i)
        assert np.all(r.in_layer(r.destroyers)[~np.isfinite(r.pairs[:, 2])] == -1)
    r = frames[3]
    rows = r.select(1)
    assert len(rows) == 3
    edges, dots = cycle_geometry(r, rows[0], ((0, 3),))
    assert len(edges) and not len(dots)
    assert np.all(edges[:, 0, 0] == 3) and np.all(edges[:, 1, 0] == 0)
    with pytest.raises(ValueError, match="absent from all frames"):
        analyze(labels, mode, construction, Options(label=5, by_frame=True))
    with pytest.raises(ValueError, match="absent from this image"):
        analyze(labels[1], mode, construction, Options(label=1))


def test_time_and_full_4d_are_distinct():
    data = cavities()[0][0]
    movie = analyze(data, "dark", "V", Options(by_frame=True))
    assert [len(r.select(2)) for r in movie] == [0, 1, 2, 1, 0]
    for i, r in enumerate(movie):
        np.testing.assert_array_equal(r.pairs, cripser.compute_ph(data[i], maxdim=2))
    full = analyze(data, "dark", "V")
    np.testing.assert_array_equal(np.sort(full.pairs[full.select(3), 2]), [3, 4])
    with pytest.raises(ValueError, match="t, y, x"):
        analyze(data[0, 0], "dark", "V", Options(by_frame=True))

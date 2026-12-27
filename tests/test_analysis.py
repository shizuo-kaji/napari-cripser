"""Numerical and row-identity contracts for the plugin."""

import csv

import cripser
import numpy as np
import pytest

from napari_cripser import _analysis
from napari_cripser._analysis import (
    Groups,
    Options,
    analyze,
    block_size,
    export_statistics,
    sublevel,
    thread_limit,
    to_filtration,
)
from napari_cripser._samples import same_dice, two_loops


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("shape", [(18, 21), (7, 11, 13)])
@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("mode", ["bright", "dark"])
def test_pairs_match_direct_call(order, shape, construction, mode):
    data = np.random.default_rng(7).integers(0, 17, shape, dtype=np.uint16)
    data = data.copy(order=order)
    original = data.copy()
    data.flags.writeable = False
    f = data.astype(float) * (-1 if mode == "bright" else 1)
    expected = cripser.compute_ph(f, maxdim=len(shape) - 1, filtration=construction)
    result = analyze(data, mode, construction)
    np.testing.assert_array_equal(result.pairs, expected)
    np.testing.assert_array_equal(data, original)
    for points, values in [
        (result.creators, expected[:, 1]),
        (result.destroyers, expected[:, 2]),
    ]:
        valid = np.all(points >= 0, axis=1)
        np.testing.assert_array_equal(f[tuple(points[valid].astype(int).T)], values[valid])
        assert np.isinf(values[~valid]).all()


@pytest.mark.parametrize(
    "bad",
    [
        [[0, 1]],
        np.empty((0, 2)),
        np.zeros(2),
        np.zeros((2, 3, 4, 5, 2)),
        np.ones((3, 3), dtype=complex),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
    ],
)
def test_reject_invalid_data(bad):
    with pytest.raises((TypeError, ValueError)):
        analyze(bad, "dark", "V")


def test_probabilities_and_unsigned_intensities():
    data = np.array([[0, 1, 2, 255]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Probabilities"):
        to_filtration(data, "probability")
    np.testing.assert_array_equal(to_filtration(data, "bright"), [[0, -1, -2, -255]])
    np.testing.assert_array_equal(data, [[0, 1, 2, 255]])


def test_same_dice():
    for (data, props, _), lifetime in zip(same_dice(), (None, 0.46, 0.90), strict=True):
        target = np.zeros((7, 7), bool)
        target[1:6, 1:6] = True
        mask = data >= 0.5
        score = 2 * (mask & target).sum() / (mask.sum() + target.sum())
        assert score == props["metadata"]["napari_cripser"]["dice"] == 48 / 49
        r = analyze(data, "probability", "T")
        holes = r.pairs[r.select(1)]
        if lifetime is None:
            assert holes.size == 0
        else:
            assert len(holes) == 1
            b, d = holes[0, 1:3]
            assert d - b == pytest.approx(lifetime)
            np.testing.assert_array_equal(holes[0, 6:8], (3, 3))


def test_ties_and_essential_endpoints():
    image = two_loops()[0][0]
    r = analyze(image, "dark", "V")
    groups = Groups.collect(r, r.select(1, 1.0))
    np.testing.assert_array_equal(groups.points, [[0.0, 1.0]])
    assert groups.counts.tolist() == [2]
    members = groups.members(0)
    assert len(np.unique(r.destroyers[members], axis=0)) == 2
    left = r.nearest_first(members, ((1, 0),))
    right = r.nearest_first(members, ((1, image.shape[1] - 1),))
    np.testing.assert_array_equal(left, right[::-1])
    assert not len(r.select(0, section=((0, -1),)))
    assert not len(r.select(1, section=((1, image.shape[1]),)))
    assert not len(Groups.collect(r, r.select(1, 1.1)).counts)
    assert np.isinf(r.pairs[r.select(0, 2), 2]).all()


def test_grouping_nonconsecutive_repeated_points():
    data = np.random.default_rng(87).integers(0, 8, (40, 60))
    r = analyze(data, "dark", "V")
    for dim in (0, 1):
        rows = r.select(dim)
        grouped = Groups.collect(r, rows)
        assert 1 < len(grouped.points) < len(rows)
        for i, xy in enumerate(grouped.points):
            mask = np.all(r.pairs[rows, 1:3] == xy, axis=1)
            np.testing.assert_array_equal(grouped.members(i), rows[mask])


def test_export(tmp_path):
    image = same_dice()[2][0]
    r = analyze(image, "probability", "T")
    path = tmp_path / "pairs.csv"
    r.export(path, [1, 0])
    with path.open(encoding="utf-8", newline="") as stream:
        loop, component = csv.DictReader(stream)
    assert loop["row"] == "1"
    assert loop["mode"] == "probability" and loop["construction"] == "T"
    assert loop["cripser_version"] == cripser.__version__
    assert float(loop["birth_level"]) == pytest.approx(0.95)
    assert float(loop["death_level"]) == pytest.approx(0.05)
    assert [loop[f"destroyer_{i}"] for i in range(2)] == ["3", "3"]
    assert "destroyer_2" not in loop
    assert component["death"] == "inf"
    assert component["death_level"] == ""
    assert component["destroyer_0"] == "-1"


def test_respect_explicit_thread_setting(monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "2")
    assert thread_limit() == 0
    monkeypatch.delenv("CRIPSER_NUM_THREADS")
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    assert thread_limit() == 1


EXTREMES = {
    np.bool_: [0, 1],
    np.int8: [-128, 0, 127],
    np.uint8: [0, 255],
    np.int16: [-(2**15), 0, 2**15 - 1],
    np.uint16: [0, 2**16 - 1],
    np.int32: [-(2**31), 0, 2**31 - 1, 2**24 + 1],
    np.uint32: [0, 2**32 - 1],
    np.int64: [-(2**63), 0, 2**53, 2**63 - 1],
    np.uint64: [0, 2**64 - 1],
    np.float16: [-2.5, -0.0, 0.0, 0.1],
    np.float32: [-1e30, -0.0, 0.0, 0.1],
    np.float64: [-1e300, -0.0, 0.0, 0.1],
    ">u2": [0, 1, 2**16 - 1],
    ">f4": [-0.0, 0.1],
}


@pytest.mark.parametrize("kind", EXTREMES)
@pytest.mark.parametrize("mode", ["dark", "bright"])
def test_filtration_equals_a_float64_copy(kind, mode):
    values = np.array(EXTREMES[kind], dtype=kind)
    image = np.random.default_rng(4).choice(values, (9, 8, 7))
    exact = image.astype(np.float64)
    if mode == "bright":
        exact = 0.0 - exact
    f = to_filtration(image, mode)
    np.testing.assert_array_equal(np.asarray(f, dtype=np.float64), exact)
    for level in np.unique(exact):
        for t in (np.nextafter(level, -np.inf), level, np.nextafter(level, np.inf)):
            np.testing.assert_array_equal(sublevel(f, float(t)), exact <= t)
    for construction in ("V", "T"):
        for data in (image, np.asfortranarray(image), image[::-1, ::2]):
            reference = data.astype(np.float64)
            reference = 0.0 - reference if mode == "bright" else reference
            result = analyze(data, mode, construction)
            expected = cripser.compute_ph(reference, maxdim=2, filtration=construction)
            np.testing.assert_array_equal(result.pairs, expected)
            assert (result.low, result.high) == (reference.min(), reference.max())


def test_bright_zero_has_no_sign(tmp_path):
    result = analyze(np.array([[0, 3, 0]], dtype=np.uint8), "bright", "V")
    path = tmp_path / "pairs.csv"
    result.export(path, range(len(result.pairs)))
    assert "-0" not in path.read_text(encoding="utf-8").replace("-0.1", "")


def test_export_streams_any_rows(tmp_path, monkeypatch):
    result = analyze(np.random.default_rng(2).random((20, 21)), "dark", "V")
    rows = result.select(1)
    whole, parts, nothing = (tmp_path / f"{i}.csv" for i in range(3))
    result.export(whole, rows)
    monkeypatch.setattr(_analysis, "EXPORT_ROWS", 7)
    result.export(parts, iter(rows))
    assert len(rows) > 7 and parts.read_bytes() == whole.read_bytes()
    result.export(nothing, [])
    assert nothing.read_bytes() == whole.read_bytes().splitlines(keepends=True)[0]


def test_counts_at_all_levels():
    result = analyze(np.random.default_rng(1).integers(0, 9, (30, 31)), "dark", "V")
    levels = np.linspace(result.low, result.high, 41)
    for dim in (0, 1):
        groups = Groups.collect(result, result.select(dim))
        counts = groups.count_alive(levels)
        np.testing.assert_array_equal(counts, [result.betti(t)[dim] for t in levels])
    nothing = Groups.collect(result, result.select(1, 1000))
    assert not nothing.count_alive(levels).any()
    assert nothing.count_alive(np.zeros(5)).shape == (5,)


def test_cycles_are_arrays():
    image = np.random.default_rng(2).random((12, 13))
    result = analyze(image, "dark", "T", Options(representatives=True))
    _, cycles = cripser.compute_ph(image, maxdim=1, filtration="T", representatives=True)
    assert [c.tolist() for c in result.cycles] == cycles


def test_statistics(tmp_path):
    movie = np.zeros((2, 9, 9), dtype=np.uint8)
    movie[1, 1:8, 1:8] = 1
    movie[1, 3, 3] = movie[1, 5, 5:7] = 0
    frames = analyze(movie, "distance", "T", Options(label=1, by_frame=True))
    path = tmp_path / "statistics.csv"
    export_statistics(path, frames)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["frame"], r["dimension"], r["essential"]) for r in rows] == [
        ("0", "0", "0"),
        ("0", "1", "0"),
        ("1", "0", "1"),
        ("1", "1", "0"),
    ]
    assert float(rows[1]["count"]) == 0 and float(rows[3]["count"]) == 2
    loops = frames[1].pairs[frames[1].select(1)]
    life = loops[:, 2] - loops[:, 1]
    assert float(rows[3]["lifetime_max"]) == life.max()
    assert float(rows[3]["lifetime_sum"]) == pytest.approx(life.sum())
    assert frames[0].statistics().shape == (2, 40)


@pytest.mark.parametrize("shape", [(18, 21), (7, 11, 13), (4, 5, 6, 7)])
@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("block", [1, 3, 30])
def test_lifetime_map(shape, construction, block):
    image = np.random.default_rng(5).integers(0, 50, shape).astype(np.uint8)
    result = analyze(image, "bright", construction)
    for dim in range(len(shape)):
        life = np.diff(result.pairs[result.select(dim), 1:3])
        rows = result.select(dim, np.median(life[np.isfinite(life)]))
        assert np.isfinite(result.pairs[rows, 2]).any()
        sums = result.lifetime_map(dim, rows, block)
        assert sums.shape == tuple(-(-n // block) for n in shape)
        expected = np.zeros(sums.shape)
        for row in rows:
            _, birth, death = result.pairs[row, :3]
            if np.isfinite(death):
                pixel = (result.creators if dim == 0 else result.destroyers)[row]
                # The pixel inside a component or a hole has an extreme value.
                assert -float(image[tuple(pixel.astype(int))]) == (birth if dim == 0 else death)
                expected[tuple(pixel.astype(int) // block)] += death - birth
        np.testing.assert_array_equal(sums, expected)
        whole = cripser.create_PH_histogram_volume(
            result.pairs,
            image_shape=shape,
            homology_dims=(dim,),
            n_life_bins=1,
            n_birth_bins=1,
            location="birth" if dim == 0 else "death",
            stride=block,
            weight_power=1,
            dtype=np.float64,
        )
        np.testing.assert_array_equal(result.lifetime_map(dim, block=block), whole[0])
        # Any selection of rows and any integer are accepted.
        chosen = np.isin(np.arange(len(result.pairs)), rows)
        for same in (rows.tolist(), chosen):
            np.testing.assert_array_equal(result.lifetime_map(dim, same, np.uint8(block)), sums)
    assert not result.lifetime_map(1, [], block).any()
    with pytest.raises(ValueError, match="at least one pixel"):
        result.lifetime_map(1, block=0)


def test_lifetime_map_without_finite_intervals():
    result = analyze(np.ones((5, 6)), "dark", "V")
    assert len(result.pairs) == 1
    for dim in (0, 1):
        sums = result.lifetime_map(dim, block=2)
        assert sums.dtype == np.float64 and sums.shape == (3, 3) and not sums.any()
    movie = np.zeros((2, 5, 6), dtype=np.uint8)
    movie[1, 1:4, 1:4] = 1
    absent = analyze(movie, "binary", "V", Options(label=1, by_frame=True))[0]
    assert absent.lifetime_map(1).shape == (5, 6) and not absent.lifetime_map(1).any()


def test_block_size():
    shapes = (64, 64), (65, 64), (2048, 2048), (192, 192, 192)
    assert [block_size(s, 10**6) for s in shapes] == [1, 2, 32, 12]
    assert block_size((1, 512, 512), 10**6) == 8 and block_size((1, 1, 64, 65), 10**6) == 2
    # There are not more blocks than intervals in a small result.
    assert block_size((100, 200), 200) == 10 and block_size((40, 40, 40), 1000) == 4
    assert block_size((3, 5), 0) == 5 and block_size((1, 1), 0) == 1
    assert block_size((600, 800), 9, wanted=4) == 4 and block_size((30, 20), 9, wanted=50) == 30
    # A map of a long movie stays within 2**24 blocks, whatever is requested.
    assert [block_size((1024, 1024), 9, frames, 1) for frames in (16, 17)] == [1, 2]

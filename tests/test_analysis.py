"""Numerical and row-identity contracts for the plugin."""

import csv

import cripser
import numpy as np
import pytest

from napari_cripser._analysis import Groups, analyze, thread_limit, to_filtration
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

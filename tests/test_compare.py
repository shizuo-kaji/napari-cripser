"""Settings that survive a new run, references, many endpoints and dense diagrams."""

from fractions import Fraction
from functools import cache
from math import sqrt

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from napari.components import ViewerModel
from qtpy.QtCore import QPoint, Qt

from napari_cripser import _compare, _layers
from napari_cripser._analysis import Groups, analyze
from napari_cripser._diagram import DRAWN_POINTS, Diagram
from napari_cripser._real_sample import real_vessels
from napari_cripser._samples import changing_labels, same_dice, two_loops
from napari_cripser._widget import Explorer
from napari_cripser._zigzag import same_counts


@pytest.fixture
def dock(qtbot):
    widget = Explorer(ViewerModel())
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def _run(widget, qtbot):
    assert widget.compute.isEnabled(), widget.info.text()
    widget.compute.click()
    qtbot.waitUntil(lambda: widget.worker is None, timeout=10000)
    assert widget.result is not None, widget.info.text()


def _minimum(dock, value):
    dock.minimum.setText(str(value))
    dock.minimum.editingFinished.emit()


def test_settings_survive_a_new_run(dock, qtbot):
    (image, properties, _), (mask, mask_properties, _) = real_vessels()
    contrast = dock.viewer.add_image(image, **properties)
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(0)
    _minimum(dock, 10)
    dock._set_level(-12)
    dock.construction.setCurrentIndex(1)
    _run(dock, qtbot)
    assert (dock.dimension.currentIndex(), dock.min_life, dock.level) == (0, 10, -12)
    assert dock.minimum.text() == "10" and dock.level_edit.text() == "-12"
    assert dock.lifetime.value() > 0
    # Another filtration has its own scale and settings.
    dock.mode.setCurrentIndex(1)
    _run(dock, qtbot)
    assert dock.dimension.currentIndex() == 1 and dock.min_life == 0
    dock.viewer.add_labels(mask, **mask_properties)
    _run(dock, qtbot)
    assert dock.min_life == 0 and dock.level == 0.5
    dock.sources.setCurrentIndex(0)
    _run(dock, qtbot)
    assert (dock.dimension.currentIndex(), dock.min_life, dock.level) == (0, 10, -12)
    # The old threshold does not exist in the new range of values.
    contrast.data = image + 1000
    _run(dock, qtbot)
    assert dock.level == pytest.approx((image.min() + image.max()) / 2 + 1000)


def test_dimension_after_a_volume_becomes_an_image(dock, qtbot):
    values = np.random.default_rng(8).random((6, 7, 8))
    layer = dock.viewer.add_image(values, rgb=False)
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(2)
    layer.data = values[0]
    _run(dock, qtbot)
    assert dock.dimension.currentIndex() == 1 and dock.dimension.count() == 2


def test_example_moves_to_the_menu(dock, qtbot):
    assert not dock.demo.isHidden() and dock.more.isHidden()
    for data, properties, _ in same_dice():
        dock.viewer.add_image(data, **properties)
    assert not dock.demo.isHidden()
    dock.viewer.add_image(np.zeros((8, 8)))
    assert dock.demo.isHidden() and not dock.more.isHidden()
    dock.demo_action.trigger()
    qtbot.waitUntil(lambda: dock.worker is None, timeout=10000)
    assert dock.image.name == "Long-lived hole" and dock.result is not None


def test_compare_an_edit_and_three_maps(dock, qtbot):
    (_, _, _), (mask, properties, _) = real_vessels()
    layer = dock.viewer.add_labels(mask, **properties)
    dock.construction.setCurrentIndex(0)
    _run(dock, qtbot)
    panel = dock.compare
    assert panel.isHidden()
    # The same outcome again is not a second reference.
    _run(dock, qtbot)
    assert panel.isHidden() and len(panel.history.snapshots) == 1
    layer.brush_size = 1
    layer.paint((81, 30), 1)
    _run(dock, qtbot)
    assert not panel.isHidden() and panel.choices.count() == 2
    assert panel.reference is None and panel.note.isHidden()
    panel.choices.setCurrentIndex(1)
    assert "β1 1 vs 0" in panel.note.text() and "total difference 1" in panel.note.text()
    assert not len(dock.diagram.reference.get_offsets())
    dock.dimension.setCurrentIndex(0)
    assert len(dock.diagram.reference.get_offsets()) == 1
    # Keep the reference for the next run.
    before = panel.reference
    layer.undo()
    qtbot.waitUntil(lambda: dock.result is None)
    _run(dock, qtbot)
    assert panel.reference is before and "total difference 0" in panel.note.text()

    dock.viewer.layers.clear()
    for data, properties, _ in same_dice():
        dock.viewer.add_image(data, **properties)
        _run(dock, qtbot)
    names = [panel.choices.itemText(i) for i in range(panel.choices.count())]
    short = next(i for i, name in enumerate(names) if "Short-lived hole" in name)
    panel.choices.setCurrentIndex(short)
    ((birth, death),) = dock.diagram.reference.get_offsets()
    assert death - birth == pytest.approx(0.46)
    dock._set_level(0.6)
    assert "β1 1 vs 0" in panel.note.text()
    assert "differ, so t" not in panel.note.text()
    dock.close()
    assert not panel.history.snapshots and panel.current is None


def test_reference_follows_filters_and_frames(dock, qtbot):
    data, properties, _ = changing_labels()[0]
    dock.viewer.add_labels(data, **properties)
    dock.viewer.dims.set_point(0, 3)
    _run(dock, qtbot)
    other = data.copy()
    other[4:] = other[3]
    dock.viewer.add_labels(other, **{**properties, "name": "Three holes stay"})
    _run(dock, qtbot)
    dock.compare.choices.setCurrentIndex(1)
    assert dock.timeline.counts == [0, 1, 2, 3, 3, 3, 3]
    assert dock.timeline.reference == [0, 1, 2, 3, 2, 1, 0]
    dock.frame.setValue(5)
    qtbot.waitUntil(lambda: dock.result.frame == 5)
    assert "β1 3 vs 1" in dock.compare.note.text()
    dock.grab()
    _minimum(dock, 2)
    assert not len(dock.diagram.reference.get_offsets())
    # A single frame is a valid reference for a movie, not the reverse.
    dock.viewer.add_labels(data[3])
    _run(dock, qtbot)
    assert dock.compare.reference is None and dock.compare.isHidden()
    dock.sources.setCurrentIndex(0)
    _run(dock, qtbot)
    dock.compare.choices.setCurrentIndex(1)
    assert dock.timeline.reference == [3]
    dock.grab()


def test_short_reference_movie_ends_early(dock, qtbot, monkeypatch):
    data, properties, _ = changing_labels()[0]
    dock.viewer.add_labels(data[3:4], **properties)
    _run(dock, qtbot)
    dock.viewer.add_labels(data, **{**properties, "name": "Complete movie"})
    _run(dock, qtbot)
    dock.compare.choices.setCurrentIndex(1)
    dock.viewer.dims.set_point(0, 5)
    qtbot.waitUntil(lambda: dock.result.frame == 5)
    # One frame of a movie is not a constant reference.
    assert "no such frame" in dock.compare.note.text()
    assert dock.timeline.reference == [3] and not dock.timeline._static
    dock.grab()


def test_history_limits_and_strips_large_fields(monkeypatch):
    history = _compare.History()
    image = two_loops()[0][0]
    keep = history.add("first", [analyze(image, "dark", "V")])
    for i in range(12):
        history.add(str(i), [analyze(image + i, "dark", "V")], keep=keep)
    assert len(history.snapshots) == _compare.HISTORY_LENGTH and keep in history.snapshots
    assert history.references(history.snapshots[-1])[-1] is keep
    monkeypatch.setattr(_compare, "HISTORY_BYTES", 0)
    last = history.add("last", [analyze(image, "bright", "V")])
    assert history.snapshots == [last]
    # Without a current run, its tables count as well.
    history.trim()
    assert not history.snapshots
    volume = history.add("volume", [analyze(np.zeros((3, 4, 5)), "dark", "V")])
    assert not history.references(volume)


def test_removed_input_releases_large_tables(dock, qtbot, monkeypatch):
    monkeypatch.setattr(_compare, "HISTORY_BYTES", 100)
    layer = dock.viewer.add_image(two_loops()[0][0])
    _run(dock, qtbot)
    assert len(dock.compare.history.snapshots) == 1
    dock.viewer.layers.remove(layer)
    assert not dock.compare.history.snapshots and dock.compare.current is None


def test_mark_many_endpoints(dock, qtbot, monkeypatch):
    dock.viewer.add_image(two_loops()[0][0], scale=(2, 3), translate=(5, 7))
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(1)
    births, deaths = dock.overlays.births, dock.overlays.deaths
    np.testing.assert_array_equal(births.data, dock.result.creators[dock.filtered])
    np.testing.assert_array_equal(deaths.data, dock.result.destroyers[dock.filtered])
    np.testing.assert_allclose(births.data_to_world((3, 4)), dock.image.data_to_world((3, 4)))
    dock.marked.setCurrentIndex(2)
    assert births.visible
    dock._set_level(1)
    assert not births.visible and not deaths.visible
    dock._set_level(0.5)
    assert dock.overlays.births is births and births.visible
    # Components that never die have a birth only.
    dock.dimension.setCurrentIndex(0)
    essential = np.isinf(dock.result.pairs[dock.filtered, 2])
    assert len(births.data) - len(deaths.data) == essential.sum()
    monkeypatch.setattr(_layers, "MARKED_PAIRS", 5)
    dock.viewer.add_image(np.random.default_rng(2).random((30, 30)))
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(1)
    life = np.diff(dock.result.pairs[dock.filtered, 1:3])[:, 0]
    longest = dock.filtered[np.argsort(-life)[:5]]
    expected = np.unique(dock.result.creators[longest], axis=0)
    np.testing.assert_array_equal(np.unique(dock.overlays.births.data, axis=0), expected)
    assert "5 longest" in dock.marked_info.text()
    dock.close()
    assert all(not layer.name.startswith("PH") for layer in dock.viewer.layers)


def test_mark_the_ends_of_a_time_bar(dock, qtbot):
    data, properties, _ = same_counts()[1]
    dock.viewer.add_labels(data, scale=(2, 1, 1), **properties)
    _run(dock, qtbot)
    panel = dock.barcode
    panel.run.click()
    qtbot.waitUntil(lambda: panel.worker is None, timeout=10000)
    assert dock.overlays.bar is None
    bars = panel.bars
    qtbot.mouseClick(bars.viewport(), Qt.LeftButton, pos=QPoint(5, 3))
    bar = dock.overlays.bar
    assert bar.visible and list(bar.features["role"]) == ["start", "end"]
    assert bar.data[:, 0].tolist() == [0, 1]
    assert "Bar 0 – 1" in panel.note.text() and "ends at (" in panel.note.text()
    np.testing.assert_allclose(bar.data_to_world((1, 2, 3)), (2, 2, 3))
    # The marks return with the movie after a change of the hidden axis.
    marks = bar.data.copy()
    dock.viewer.dims.order = (1, 0, 2)
    qtbot.waitUntil(dock.movie.isHidden)
    dock.viewer.dims.order = (0, 1, 2)
    qtbot.waitUntil(lambda: not dock.movie.isHidden())
    bar = dock.overlays.bar
    np.testing.assert_array_equal(bar.data, marks)
    bars.grab()
    qtbot.mouseClick(bars.viewport(), Qt.LeftButton, pos=QPoint(5, bars.row_height + 3))
    assert dock.overlays.bar is bar and bar.data[:, 0].tolist() == [2]
    assert "lasts to the end" in panel.note.text()
    dock.dimension.setCurrentIndex(0)
    assert not bar.visible
    dock._set_level(0.25)
    assert not bar.visible and panel.table is None


def _event(canvas, name, xy, **kwargs):
    x, y = canvas.ax.transData.transform(xy)
    canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, **kwargs))


def test_dense_diagram_keeps_every_point_selectable(qtbot):
    result = analyze(np.random.default_rng(4).random((180, 180)), "dark", "V")
    groups = Groups.collect(result, result.select(1))
    n = len(groups.points)
    assert n > DRAWN_POINTS
    canvas = Diagram()
    qtbot.addWidget(canvas)
    canvas.plot_groups(groups, result.low, result.high)
    birth, death = groups.points.T
    assert canvas.highlight(0.4, None) == np.count_nonzero((birth <= 0.4) & (0.4 < death))
    assert len(canvas.drawn) == DRAWN_POINTS and canvas.density is not None
    hidden = np.setdiff1d(np.arange(n), canvas.drawn)
    life = death - birth
    assert life[canvas.drawn].min() >= life[hidden].max()
    counted = np.expm1(canvas.density.get_array().compressed()).sum()
    assert round(counted) == groups.counts[hidden].sum()
    canvas.draw()
    picked = []
    canvas.picked.connect(picked.append)
    target = int(hidden[np.argmax(life[hidden])])
    _event(canvas, "button_press_event", canvas.xy[target], button=1)
    np.testing.assert_allclose(groups.points[picked[0]], groups.points[target], atol=0.02)
    canvas.highlight(0.4, target)
    np.testing.assert_array_equal(canvas.ring.get_offsets(), canvas.xy[[target]])
    for _ in range(12):
        _event(canvas, "scroll_event", canvas.xy[target], step=1)
    # Only points in the view can be chosen.
    left, right = canvas.ax.get_xlim()
    _event(canvas, "button_press_event", (left, canvas.xy[target][1]), button=1)
    assert all(left <= canvas.xy[group][0] <= right for group in picked[1:])
    # Every point in a small view is drawn.
    assert canvas.density is None and target in canvas.drawn
    _event(canvas, "button_press_event", canvas.xy[target], button=1, dblclick=True)
    assert canvas.density is not None and canvas.ax.get_xlim() == canvas.full_x
    # The same rule applies to the reference below another diagram.
    few = Groups.collect(result, result.select(1)[:5])
    canvas.plot_groups(few, result.low, result.high, groups.points)
    canvas.highlight(0.4, None)
    assert len(canvas.reference.get_offsets()) == DRAWN_POINTS and canvas.density is None
    for _ in range(12):
        _event(canvas, "scroll_event", canvas.other[target], step=1)
    assert groups.points[target].tolist() in canvas.reference.get_offsets().tolist()


def _exact_distance(points, reference):
    """Try every matching in rational arithmetic."""
    here, there = ([tuple(map(Fraction, p)) for p in d.tolist()] for d in (points, reference))
    diagonal = [[(death - birth) ** 2 / 2 for birth, death in d] for d in (here, there)]

    @cache
    def best(i, used):
        if i == len(here):
            return sum(c for j, c in enumerate(diagonal[1]) if not used >> j & 1)
        costs = [diagonal[0][i] + best(i + 1, used)]
        for j, (birth, death) in enumerate(there):
            if not used >> j & 1:
                between = (here[i][0] - birth) ** 2 + (here[i][1] - death) ** 2
                costs.append(between + best(i + 1, used | 1 << j))
        return min(costs)

    scale = max(map(max, diagonal))
    return sqrt(best(0, 0) / scale) * sqrt(scale)


@pytest.mark.parametrize("spread", [1, 1e-9, 1e6])
@pytest.mark.parametrize("life", [1, 1e-5, 1e-10])
def test_distance_is_exact_at_every_scale(spread, life):
    rng = np.random.default_rng(12)
    for _ in range(8):
        diagrams = []
        for n in rng.integers(1, 6, 2):
            birth = spread * rng.integers(0, 4, n) / 4
            diagrams.append(np.c_[birth, birth + spread * life * (0.01 + rng.random(n))])
        value = _compare.diagram_distance(*diagrams)
        assert value == pytest.approx(_exact_distance(*diagrams), rel=1e-12, abs=0)
        assert value == pytest.approx(
            _compare.diagram_distance(*diagrams[::-1]), rel=1e-12, abs=0
        )
        assert _compare.diagram_distance(diagrams[0], diagrams[0]) == 0
    empty = np.empty((0, 2))
    assert _compare.diagram_distance(empty, empty) == 0
    for pair in ((np.array([[1, 3]]), empty), (empty, np.array([[1, 3]]))):
        assert _compare.diagram_distance(*pair) == pytest.approx(sqrt(2))


@pytest.mark.parametrize("noise", [1e-3, 1e-7, 1e-9, 1e-12])
def test_distance_between_repeated_long_intervals(noise):
    rng = np.random.default_rng(3)
    for _ in range(12):
        long = np.array([[0, 1], [0.3, 0.9]])[rng.integers(0, 2, 5)]
        diagrams = [long + noise * rng.random((5, 2)), long[::-1] + noise * rng.random((5, 2))]
        value = _compare.diagram_distance(*diagrams)
        assert value == pytest.approx(_exact_distance(*diagrams), rel=1e-12, abs=0)


def test_distance_between_displayed_intervals(dock, qtbot):
    for data, properties, _ in same_dice()[1:]:
        dock.viewer.add_image(data, **properties)
        _run(dock, qtbot)
    panel = dock.compare
    assert not panel.measure.isEnabled()
    panel.choices.setCurrentIndex(1)
    assert panel.measure.isEnabled()
    panel.measure.click()
    qtbot.waitUntil(lambda: panel.worker is None, timeout=10000)
    assert "2-Wasserstein distance 0.44 (1 and 1 intervals)" in panel.note.text()
    dock._set_level(0.3)
    assert "2-Wasserstein" in panel.note.text()
    _minimum(dock, 0.6)
    assert "2-Wasserstein" not in panel.note.text()
    many = np.zeros((_compare.DISTANCE_POINTS + 1, 2))
    with pytest.raises(ValueError, match="Raise Min lifetime"):
        _compare.diagram_distance(many, many)


def test_unreadable_plane_hides_only_the_mask(dock, qtbot, monkeypatch):
    da = pytest.importorskip("dask.array")
    values = np.random.default_rng(6).random((3, 12, 13))
    dock.viewer.add_image(da.from_array(values, chunks=(1, 12, 13)))
    dock.scope.setCurrentIndex(1)
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(1)
    assert dock.result.frame == 1 and dock.overlays.mask.visible
    reads = []

    def unreadable(data, mode):
        reads.append(mode)
        raise OSError("disk removed")

    with monkeypatch.context() as patch:
        patch.setattr(_layers, "to_filtration", unreadable)
        dock.viewer.dims.set_point(0, 0)
        qtbot.waitUntil(lambda: dock.result.frame == 0)
        assert "disk removed" in dock.info.text() and not dock.overlays.mask.visible
        # The diagram and the other marks belong to the new frame.
        assert set(dock.overlays.births.data[:, 0]) == {0}
        dock._set_level(0.3)
        assert len(reads) == 1 and not dock.overlays.mask.visible
    dock.viewer.dims.set_point(0, 2)
    qtbot.waitUntil(lambda: dock.result.frame == 2)
    assert dock.overlays.mask.visible

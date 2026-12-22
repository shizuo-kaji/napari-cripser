"""Exercise the real Qt dock, worker signals, layer transforms and sample data."""

import csv
from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from napari.components import ViewerModel
from napari.layers import Labels
from npe2 import PluginManifest
from qtpy.QtCore import QPoint, Qt

from napari_cripser import _analysis, _widget
from napari_cripser._geometry import Rectangles
from napari_cripser._layers import current_section
from napari_cripser._samples import cavities, same_dice, two_loops
from napari_cripser._widget import Explorer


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


def _ring(dock):
    p = np.zeros((7, 7), np.float32)
    p[1:6, 1:6] = 0.7
    p[2:5, 2:5] = 0
    image = dock.viewer.add_image(p, rgb=False)
    dock.mode.setCurrentIndex(2)
    return image


def test_install_and_open_plugin(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    manifest = PluginManifest.from_distribution("napari-cripser")
    assert manifest.display_name == "CubicalRipser Explorer"
    viewer = make_napari_viewer(show=False)
    container, widget = viewer.window.add_plugin_dock_widget("napari-cripser")
    assert not widget.compute.isEnabled()
    widget.demo.click()
    qtbot.waitUntil(lambda: widget.worker is None, timeout=10000)
    assert widget.result is not None, widget.info.text()
    assert widget.image.name == "Long-lived hole"
    assert widget.mode.currentData() == "probability"
    assert widget.result.construction == "T"
    assert len(viewer.layers) == 5
    assert widget.row is not None
    path = tmp_path / "selected.csv"
    monkeypatch.setattr(_widget.QFileDialog, "getSaveFileName", lambda *a: (str(path), "CSV"))
    widget.save.click()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    widget.sources.setCurrentIndex(0)
    assert widget.result is None
    assert [i.visible for i in viewer.layers] == [True, False, False]
    _run(widget, qtbot)
    assert widget.row is None
    assert widget.overlays.markers is None
    assert not widget.save.isEnabled()
    viewer.open_sample("napari-cripser", "two-loops")
    _run(widget, qtbot)
    assert widget.model.rowCount() == 2
    viewer.window.remove_dock_widget(container)
    assert widget.result is None
    assert len(viewer.layers) == 4
    assert all(layer.name[:2] != "PH" for layer in viewer.layers)


def test_float32_boundary_and_cached_interactions(dock, qtbot, monkeypatch):
    image = _ring(dock)
    _run(dock, qtbot)
    assert dock.result.construction == "T"
    monkeypatch.setattr(_widget, "analyze", lambda *args: pytest.fail("Unexpected recomputation"))
    dock._set_level(1 - 0.7)
    assert dock.overlays.mask.data.sum() == 0
    assert "0 alive" in dock.stats.text()
    dock.at_value[0].click()
    assert dock.overlays.mask.data.sum() == 16
    assert "1 alive" in dock.stats.text()
    dock.at_value[1].click()
    assert dock.overlays.mask.data.sum() == 49
    assert "0 alive" in dock.stats.text()
    assert dock.row is not None
    dock.dimension.setCurrentIndex(0)
    assert len(dock.overlays.markers.data) == 1
    assert not dock.at_value[1].isEnabled()
    dock.threshold.setValue(500)
    dock.show_threshold.click()
    assert not dock.overlays.mask.visible
    dock.dimension.setCurrentIndex(1)
    assert len(dock.overlays.markers.data) == 2
    assert len(dock.viewer.layers) == 3
    assert dock.image == image


def test_multiplicity_pick_and_reuse(dock, qtbot):
    image = dock.viewer.add_image(two_loops()[0][0])
    _run(dock, qtbot)
    markers = dock.overlays.markers
    initial = markers.data.copy()
    assert dock.model.rowCount() == 2
    dock.next.click()
    assert dock.overlays.markers is markers
    assert not np.array_equal(initial, markers.data)
    dock.previous.click()
    np.testing.assert_array_equal(initial, markers.data)
    dock.minimum.setText("1.1")
    dock.minimum.editingFinished.emit()
    assert dock.row is None
    assert not markers.visible
    dock.minimum.setText("0")
    dock.minimum.editingFinished.emit()
    assert markers.visible

    # A click in the essential band must never draw a point at negative indices.
    dock.dimension.setCurrentIndex(0)
    canvas = dock.diagram
    canvas.draw()
    group = np.flatnonzero(np.isinf(dock.groups.points[:, 1]))[0]
    x, y = canvas.ax.transData.transform(canvas.xy[group])
    event = MouseEvent("button_press_event", canvas, x, y, button=1)
    canvas.callbacks.process("button_press_event", event)
    assert dock.group == group
    assert markers.data.shape == (1, 2)
    assert np.all(markers.data >= 0)
    dock.viewer.layers.remove(image)
    assert dock.image is None
    assert not len(dock.viewer.layers)


def test_switch_dimension_plane_and_jump(dock, qtbot):
    v = dock.viewer
    v.add_image(same_dice()[1][0])
    _run(dock, qtbot)
    old = dock.overlays.markers
    v.layers.clear()
    data = np.random.default_rng(323).integers(0, 16, size=(12, 17, 19))
    image = v.add_image(data, rgb=False, scale=(3, 2, 1), translate=(10, 2, 5))
    _run(dock, qtbot)
    assert old not in v.layers
    assert dock.overlays.markers.ndim == 3
    assert dock.dimension.count() == 3
    dock.dimension.setCurrentIndex(2)
    assert len(dock.filtered)
    dock.dimension.setCurrentIndex(1)
    result = dock.result
    pairs = result.select(1)
    differing = pairs[result.creators[pairs, 0] != result.destroyers[pairs, 0]]
    target = differing[0]
    group = next(i for i in range(len(dock.groups.points)) if target in dock.groups.members(i))
    dock._pick(group)
    dock.candidates.setCurrentIndex(int(np.flatnonzero(dock.model.rows == target)[0]))
    for i, endpoint in enumerate((result.creators[target], result.destroyers[target])):
        np.testing.assert_allclose(
            dock.overlays.markers.data_to_world(endpoint), image.data_to_world(endpoint)
        )
        dock.jump[i].click()
        qtbot.waitUntil(lambda ep=endpoint: dock.section == ((0, int(ep[0])),))
        assert dock.row == target
        assert dock.overlays.mask.data.shape == (1, 17, 19)
        assert dock.overlays.mask.translate[0] == 10 + 3 * endpoint[0]

    # Without the endpoint filter, moving a slice must preserve zoom.
    dock.diagram.ax.set_xlim(1.0, 8.0)
    before = dock.groups
    new_index = (dock.section[0][1] + 1) % data.shape[0]
    v.dims.set_point(0, 10 + 3 * new_index)
    qtbot.waitUntil(lambda: dock.section == ((0, new_index),))
    assert dock.groups is before
    np.testing.assert_allclose(dock.diagram.ax.get_xlim(), (1.0, 8.0))

    dock.on_plane.setChecked(True)
    v.dims.order = (2, 0, 1)
    v.dims.set_point(2, 5 + 4)
    qtbot.waitUntil(lambda: dock.section == ((2, 4),))
    np.testing.assert_array_equal(dock.filtered, result.select(1, section=((2, 4),)))
    mask = dock.overlays.mask
    assert mask.data.shape == (12, 17, 1)
    np.testing.assert_array_equal(mask.data[:, :, 0], data[:, :, 4] <= dock.level)
    np.testing.assert_allclose(mask.data_to_world((1, 2, 0)), image.data_to_world((1, 2, 4)))
    v.dims.ndisplay = 3
    qtbot.waitUntil(lambda: not dock.on_plane.isEnabled())
    assert not mask.visible
    np.testing.assert_array_equal(dock.filtered, pairs)
    assert dock.result is result


def test_extra_viewer_axis_and_oblique(dock):
    v = dock.viewer
    v.add_image(np.zeros((6, 7, 8, 9)), rgb=False)
    image = v.add_image(np.zeros((7, 8, 9)), rgb=False)
    v.dims.set_point(1, 3)
    assert current_section(v, image) == ((0, 3),)
    image.shear = [0.1, 0, 0]
    assert current_section(v, image) is None


def test_input_selection_and_range_errors(dock, qtbot):
    v = dock.viewer
    v.add_layer(Labels(np.ones((10, 10), dtype=int)))
    assert dock.compute.isEnabled()
    assert dock.mode.currentData() == "binary"
    v.add_image(np.zeros((8, 8, 3)), rgb=True)
    assert not dock.compute.isEnabled()
    v.add_image([np.zeros((16, 16)), np.zeros((8, 8))], multiscale=True)
    assert not dock.compute.isEnabled()
    da = pytest.importorskip("dask.array")
    v.add_image(da.zeros((10, 10), chunks=(5, 5)))
    assert dock.compute.isEnabled() and "read on Compute" in dock.info.text()
    # A large lazy volume must not be read by accident.
    v.add_image(da.zeros((1024, 1024, 1024), chunks=(1, 1024, 1024)))
    assert not dock.compute.isEnabled() and "8 GiB" in dock.info.text()
    dock.scope.setCurrentIndex(1)
    assert dock.compute.isEnabled() and "one frame at a time" in dock.info.text()
    image = v.add_image(np.ones((6, 6)) * 3)
    dock.mode.setCurrentIndex(2)
    dock.compute.click()
    qtbot.waitUntil(lambda: dock.worker is None)
    assert "Probabilities" in dock.info.text()
    assert dock.compute.isEnabled()
    image.data = np.ones((6, 6)) * 0.2
    dock.mode.setCurrentIndex(0)
    _run(dock, qtbot)
    assert not dock.threshold.isEnabled()
    assert dock.overlays.mask.data.all()


@pytest.mark.parametrize("action", ["replace", "remove", "change", "close"])
def test_ignore_stale_worker(dock, qtbot, monkeypatch, action):
    image = _ring(dock)
    started, finish = Event(), Event()
    analyze = _widget.analyze

    def delayed(*args):
        started.set()
        assert finish.wait(10)
        return analyze(*args)

    monkeypatch.setattr(_widget, "analyze", delayed)
    dock.compute.click()
    try:
        qtbot.waitUntil(started.is_set)
        if action == "replace":
            image.data = np.zeros_like(image.data)
        elif action == "remove":
            dock.viewer.layers.remove(image)
        elif action == "change":
            dock.mode.setCurrentIndex(0)
        else:
            dock.close()
        assert not dock.compute.isEnabled()
    finally:
        finish.set()
    qtbot.waitUntil(lambda: dock.worker is None)
    assert dock.result is None
    assert dock.overlays.markers is None
    assert dock.overlays.mask is None


def test_region_and_tied_cycles(dock, qtbot, monkeypatch):
    v = dock.viewer
    source = v.add_image(two_loops()[0][0], scale=(0.4, 0.6), translate=(3, 20))
    dock.representatives.setChecked(True)
    _run(dock, qtbot)
    result = dock.result
    monkeypatch.setattr(_widget, "analyze", lambda *args: pytest.fail("Unexpected recomputation"))
    assert dock.cycle_choices.count() == 2 and not dock.show_cycle.isChecked()
    assert not dock.candidates.isHidden()
    dock.show_cycle.click()
    assert not dock.overlays.markers.visible and dock.candidates.isHidden()
    assert all(w.text() == "—" for w in dock.locations)
    edges = dock.overlays.wire
    first = edges.data.copy()
    dock.cycle_choices.setCurrentIndex(1)
    assert dock.overlays.wire is edges
    assert abs(first[:, 0, 1].mean() - edges.data[:, 0, 1].mean()) > 40
    np.testing.assert_allclose(edges.data_to_world([3, 5]), source.data_to_world([3, 5]))
    dock.draw_roi.click()
    region = dock.region
    assert region is v.layers.selection.active
    assert not len(dock.filtered)
    assert not edges.visible
    region.add_rectangles([[2, 2], [2, 58], [64, 58], [64, 2]])
    qtbot.waitUntil(lambda: len(dock.filtered) == 1)
    assert dock.model.rowCount() == 1 and dock.cycle_choices.count() == 2
    assert not dock.overlays.markers.visible
    assert "Tied" in dock.cycle_info.text()
    assert dock.result.destroyers[dock.row, 1] < 60
    dock.show_cycle.click()
    assert dock.overlays.markers.visible and not edges.visible
    region.translate = [3, 20 + 60 * 0.6]
    qtbot.waitUntil(lambda: dock.result.destroyers[dock.row, 1] > 60)
    v.layers.remove(region)
    assert dock.region is None
    assert len(dock.filtered) == 2 and dock.result is result
    dock.draw_roi.click()
    drawing = dock.region
    dock.close()
    assert list(v.layers) == [source, drawing]


def test_rectangle_union_in_world_coordinates(dock):
    image = dock.viewer.add_image(np.zeros((4, 15, 15)), scale=(2, 2, 2), translate=(3, 5, 7))
    shapes = dock.viewer.add_shapes(ndim=2, translate=(5, 7))
    shapes.add_rectangles([[0, 4], [4, 8], [8, 4], [4, 0]])
    shapes.add_rectangles([[10, 10], [10, 16], [16, 16], [16, 10]])
    shapes.add_lines([[14, 2], [14, 5]])
    region = Rectangles.from_layer(image, shapes)
    assert len(region.maps) == 2
    probes = np.array([[0, 0, 2], [3, 2, 2], [3, 0, 0], [2, 7, 7], [3, 7, 2]])
    assert region.contains(probes).tolist() == [True, True, False, True, False]
    shapes.rotate = 90
    rotated = Rectangles.from_layer(image, shapes)
    # The rotated diamond still touches the positive x axis at its vertex.
    assert rotated.contains(probes).tolist() == [True, False, False, False, False]


def test_label_controls_scale_paint_and_switch(dock, qtbot):
    labels = np.full((9, 11), 8, dtype=np.uint16)
    labels[1:-1, 2:-2] = 301
    labels[4, 5] = 8
    layer = dock.viewer.add_labels(labels, scale=(3.0, 2.0))
    layer.selected_label = 301
    assert dock.label_id.text() == "301"
    assert dock.mode.currentData() == "binary"
    _run(dock, qtbot)
    np.testing.assert_array_equal(dock.overlays.mask.data, labels == 301)
    assert len(dock.filtered) == 1
    dock.mode.setCurrentIndex(1)
    dock.scaled.setChecked(True)
    dock.representatives.setChecked(True)
    _run(dock, qtbot)
    assert dock.result.options.spacing == (3, 2)
    assert dock.result.field[4, 5] == 2
    assert dock.level == 0
    assert dock.overlays.wire.visible
    assert np.all(dock.overlays.wire.data[:, 0] % 1 == 0.5)
    np.testing.assert_array_equal(dock.overlays.mask.data, labels == 301)
    layer.brush_size = 1
    layer.paint((4, 5), 301)
    assert dock.result is None and len(dock.viewer.layers) == 1
    _run(dock, qtbot)
    assert dock.row is None
    layer.selected_label = 8
    assert dock.result is None and dock.label_id.text() == "8"
    dock.label_id.clear()
    assert not dock.compute.isEnabled()
    dock.label_id.setText("13")
    dock.compute.click()
    qtbot.waitUntil(lambda: dock.worker is None)
    assert "absent" in dock.info.text()
    dock.viewer.add_image(np.zeros((6, 8, 10)))
    assert not dock.representatives.isChecked()
    assert not dock.scope.currentData()
    assert dock.label_panel.isHidden()


def test_movie_timeline_and_csv(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    v = make_napari_viewer(show=False)
    container, widget = v.window.add_plugin_dock_widget("napari-cripser")
    v.open_sample("napari-cripser", "changing-labels")
    assert isinstance(widget.image, Labels)
    widget.image.scale = (7, 2, 1)
    widget.image.translate = (2, 3, 4)
    widget.mode.setCurrentIndex(1)
    widget.scaled.setChecked(True)
    widget.representatives.setChecked(True)
    v.dims.set_point(0, 2 + 3 * 7)
    _run(widget, qtbot)
    assert widget.result.options.spacing == (2, 1)
    assert widget.timeline.counts == [0, 1, 2, 3, 2, 1, 0]
    assert widget.result.frame == 3
    assert widget.frame.value() == 3
    widget.frame.setValue(1)
    qtbot.waitUntil(lambda: widget.result.frame == 1)
    assert v.dims.point[0] == 9 and widget.betti.text() == "β1 = 1"
    assert widget.overlays.mask.translate[0] == 9
    assert widget.overlays.mask.data.shape == (1, 49, 89)
    np.testing.assert_array_equal(widget.overlays.mask.data[0], widget.image.data[1] == 1)
    assert np.all(widget.overlays.markers.data[:, 0] == 1)
    assert np.all(widget.overlays.wire.data[:, 0, 0] == 1)
    widget.at_value[1].click()
    assert widget.timeline.counts[1] == 0
    widget.at_value[0].click()
    assert widget.timeline.counts[1] == 1
    widget._set_level(0)
    widget.minimum.setText("1000")
    widget.minimum.editingFinished.emit()
    assert not widget.filtered.size
    assert widget.timeline.counts == [0, 1, 2, 3, 2, 1, 0]
    assert widget.interval.text() == ""
    file = tmp_path / "movie.csv"
    monkeypatch.setattr(_widget.QFileDialog, "getSaveFileName", lambda *a: (str(file), "CSV"))
    widget.all_csv.click()
    with file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(row["frame"]), int(row["row"])) for row in rows] == [
        (i, j) for i, r in enumerate(widget.frames) for j in range(len(r.pairs))
    ]
    assert {row["label"] for row in rows} == {"1"}
    assert {row["spacing"] for row in rows} == {"2.0 1.0"}
    widget.minimum.setText("0")
    widget.minimum.editingFinished.emit()
    widget.save.click()
    with file.open(encoding="utf-8", newline="") as stream:
        (item,) = csv.DictReader(stream)
    assert item["frame"] == "1" and item["dimension"] == "1"
    qtbot.mouseClick(widget.timeline, Qt.LeftButton, pos=QPoint(widget.timeline.width() - 4, 12))
    qtbot.waitUntil(lambda: widget.result.frame == 6)
    assert widget.row is None
    assert not widget.overlays.markers.visible
    v.dims.set_point(0, 2 + 7 * 4)
    qtbot.waitUntil(lambda: widget.frame.value() == 4)
    assert len(widget.filtered) == 2
    v.window.remove_dock_widget(container)
    assert len(v.layers) == 1


def test_missing_movie_frame_and_axis_order(dock, qtbot):
    a = np.zeros((3, 7, 9), dtype=np.uint8)
    a[1, 1:5, 1:5] = 1
    layer = dock.viewer.add_labels(a)
    dock.scope.setCurrentIndex(1)
    dock.representatives.setChecked(True)
    dock.viewer.dims.set_point(0, 1)
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(0)
    frames = dock.frames
    assert dock.timeline.counts == [0, 1, 0]
    assert dock.overlays.vertices.visible and dock.overlays.mask.visible
    dock.frame.setValue(0)
    qtbot.waitUntil(lambda: dock.result.frame == 0)
    assert dock.betti.text() == "Label absent"
    assert not dock.overlays.mask.visible and not dock.overlays.vertices.visible
    dock.viewer.dims.order = (1, 0, 2)
    qtbot.waitUntil(dock.movie.isHidden)
    assert list(dock.viewer.layers) == [layer] and dock.results.isHidden()
    assert not dock.compute.isEnabled()
    assert "axis 0" in dock.info.text()
    dock.viewer.dims.order = (0, 1, 2)
    dock.viewer.dims.set_point(0, 1)
    qtbot.waitUntil(lambda: not dock.results.isHidden())
    assert dock.result is frames[1] and dock.overlays.vertices.visible
    assert dock.compute.isEnabled()


def test_compute_during_quick_time_axis_change(dock, qtbot):
    v = dock.viewer
    v.add_image(np.zeros((4, 10, 10)), rgb=False)
    dock.scope.setCurrentIndex(1)
    _run(dock, qtbot)
    frames = dock.frames
    # Run before the deferred refresh sees the missing slider. Restore the
    # same view before the timer fires, without ever hiding the movie panel.
    v.dims.ndisplay = 3
    dock._run()
    assert dock.worker is None and dock.frames is frames
    assert not dock.compute.isEnabled()
    v.dims.ndisplay = 2
    qtbot.waitUntil(dock.compute.isEnabled)
    assert dock.frames is frames and not dock.movie.isHidden()


def test_outside_short_movie_while_computing(dock, qtbot, monkeypatch):
    v = dock.viewer
    v.add_image(np.zeros((12, 10, 10)), rgb=False)
    v.add_image(np.ones((4, 10, 10)), rgb=False)
    dock.scope.setCurrentIndex(1)
    v.dims.set_point(0, 9)
    assert not dock.compute.isEnabled() and "axis 0 slider" in dock.info.text()

    # A second, longer layer also lets the user scroll past the last frame
    # while the short layer is being analyzed.
    started, finish = Event(), Event()
    analyze = _analysis._analyze_one

    def delayed(*args):
        started.set()
        assert finish.wait(10)
        return analyze(*args)

    monkeypatch.setattr(_analysis, "_analyze_one", delayed)
    v.dims.set_point(0, 1)
    dock.compute.click()
    try:
        qtbot.waitUntil(started.is_set)
        v.dims.set_point(0, 9)
    finally:
        finish.set()
    qtbot.waitUntil(lambda: dock.worker is None)
    assert dock.results.isHidden() and dock.movie.isHidden()
    assert not dock.compute.isEnabled() and "axis 0 slider" in dock.info.text()
    frames = dock.frames
    v.dims.set_point(0, 3)
    qtbot.waitUntil(dock.compute.isEnabled)
    assert dock.frames is frames and dock.result.frame == 3
    assert not dock.results.isHidden() and not dock.movie.isHidden()


def test_t_corners_do_not_shift_sliders_after_permuting_axes(dock, qtbot):
    v = dock.viewer
    data = np.zeros((5, 6, 7, 9), dtype=np.uint8)
    data[1:4, 1:5, 1:6, 1:8] = 1
    v.add_image(data, scale=(2, 3, 4, 1), translate=(4, 5, 8, -1), rgb=False)
    bounds = v.dims.range
    dock.scope.setCurrentIndex(0)
    dock.construction.setCurrentIndex(1)
    dock.representatives.setChecked(True)
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(3)
    assert dock.overlays.wire.visible and v.dims.range == bounds
    dock.dimension.setCurrentIndex(0)
    dock.cycle_go.click()
    qtbot.waitUntil(lambda: dock.section == ((0, 0), (1, 0)))
    assert np.all(dock.overlays.vertices.data[0, 2:] == -0.5)
    assert v.dims.range == bounds
    v.dims.order = (2, 3, 1, 0)
    for i in range(7):
        v.dims.set_point(2, 8 + 4 * i)
        qtbot.waitUntil(lambda index=i: dict(dock.section).get(2) == index)
        assert v.dims.current_step[2] == i
        assert dock.overlays.mask.translate[2] == 8 + 4 * i
    assert v.dims.range == bounds


@pytest.mark.parametrize("interrupt", ["stop", "relabel", "close"])
def test_stop_movie_between_frames(dock, qtbot, monkeypatch, interrupt):
    layer = dock.viewer.add_labels(np.ones((8, 6, 6), dtype=np.uint8))
    dock.scope.setCurrentIndex(1)
    started, finish = Event(), Event()
    calls = []
    analyze = _analysis._analyze_one

    def delayed(data, mode, construction, options, frame):
        calls.append(frame)
        if frame == 1:
            started.set()
            assert finish.wait(10)
        return analyze(data, mode, construction, options, frame)

    monkeypatch.setattr(_analysis, "_analyze_one", delayed)
    dock.compute.click()
    try:
        qtbot.waitUntil(started.is_set)
        qtbot.waitUntil(lambda: "1 of 8" in dock.info.text())
        assert not dock.stop_movie.isHidden()
        if interrupt == "stop":
            dock.stop_movie.click()
        elif interrupt == "relabel":
            layer.selected_label = 2
        else:
            dock.close()
        assert dock.stop_movie.isHidden()
    finally:
        finish.set()
    qtbot.waitUntil(lambda: dock.worker is None)
    # Frames in progress finish before the worker does. The others never start.
    assert sorted(calls) == list(range(len(calls)))
    assert 2 <= len(calls) <= 1 + _analysis.PARALLEL_FRAMES
    assert dock.result is None and dock.frames is None
    assert list(dock.viewer.layers) == [layer]
    if interrupt == "stop":
        _run(dock, qtbot)
        assert len(dock.frames) == 8


@pytest.mark.parametrize("construction", [0, 1])
def test_cavities_series_then_full_4d(dock, qtbot, construction):
    v = dock.viewer
    array, kwargs, _ = cavities()[0]
    image = v.add_image(array, scale=(2, 3, 1, 1), translate=(7, 5, 0, 0), **kwargs)
    v.dims.set_point([0, 1], [11, 20])
    dock.construction.setCurrentIndex(construction)
    dock.representatives.setChecked(True)
    assert dock.scope.currentData()
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(2)
    assert dock.result.frame == 2 and dock.dimension.count() == 3
    assert dock.timeline.counts == [0, 1, 2, 1, 0]
    assert dock.overlays.mask.data.shape == (1, 1, 13, 25)
    np.testing.assert_array_equal(dock.overlays.mask.data[0, 0], array[2, 5] <= 2)
    dock.scope.setCurrentIndex(0)
    assert dock.frames is None and list(v.layers) == [image]
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(3)
    assert len(dock.filtered) == 2 and dock.movie.isHidden()
    assert dock.result.frame is None and dock.dimension.count() == 4
    assert dock.overlays.wire.visible
    assert dock.overlays.wire.data.shape[1:] == (2, 4)
    for which in (1, 0):
        coords = dock._endpoints[which]
        dock.jump[which].click()
        expected = ((0, int(coords[0])), (1, int(coords[1])))
        qtbot.waitUntil(lambda section=expected: dock.section == section)
        np.testing.assert_allclose(
            dock.overlays.mask.data_to_world((0, 0, *coords[2:])), image.data_to_world(coords)
        )
    dock.cycle_go.click()
    qtbot.waitUntil(lambda: dock.overlays.wire.visible)
    v.dims.order = (3, 1, 2, 0)
    v.dims.set_point([3, 1], [6, 20])
    qtbot.waitUntil(lambda: dock.section == ((3, 6), (1, 5)))
    np.testing.assert_array_equal(dock.overlays.mask.data[:, 0, :, 0], array[:, 5, :, 6] <= 2)
    dock.on_plane.setChecked(True)
    np.testing.assert_array_equal(dock.filtered, dock.result.select(3, section=dock.section))
    v.dims.ndisplay = 3
    qtbot.waitUntil(lambda: dock.section == ((3, 6),))
    assert not dock.overlays.mask.visible and dock.on_plane.isEnabled()

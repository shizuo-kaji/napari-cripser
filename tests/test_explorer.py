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
from napari_cripser._geometry import Region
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
    region = Region.from_layer(image, shapes)
    assert len(region.areas) == 2
    probes = np.array([[0, 0, 2], [3, 2, 2], [3, 0, 0], [2, 7, 7], [3, 7, 2]])
    assert region.contains(probes).tolist() == [True, True, False, True, False]
    shapes.rotate = 90
    rotated = Region.from_layer(image, shapes)
    # The rotated diamond still touches the positive x axis at its vertex.
    assert rotated.contains(probes).tolist() == [True, False, False, False, False]


def test_ellipses_and_polygons_in_world_coordinates(dock):
    image = dock.viewer.add_image(np.zeros((4, 15, 15)), scale=(2, 2, 2), translate=(3, 5, 7))
    shapes = dock.viewer.add_shapes(ndim=3, scale=(2, 2, 2), translate=(3, 5, 7))
    shapes.add_ellipses([[1, 2, 2], [1, 2, 10], [1, 6, 10], [1, 6, 2]])
    shapes.add_polygons([[1, 9, 1], [1, 13, 1], [1, 13, 13], [1, 11, 5]])
    region = Region.from_layer(image, shapes)
    assert len(region.areas) == 2
    grid = np.argwhere(np.ones((4, 15, 15)))
    _, y, x = grid.T
    ellipse = ((y - 4) / 2) ** 2 + ((x - 6) / 4) ** 2 <= 1
    inside = region.contains(grid)
    np.testing.assert_array_equal(inside & (y < 8), ellipse)
    # Shapes extend through the hidden axis.
    assert region.contains(
        np.array([[0, 12, 3], [3, 12, 3], [0, 10, 9], [0, 9, 12]])
    ).tolist() == [
        True,
        True,
        False,
        False,
    ]


SQUARE = np.array([[1, 1], [1, 5], [5, 5], [5, 1]], dtype=float)


@pytest.mark.parametrize("vertices", [SQUARE, SQUARE[::-1]])
@pytest.mark.parametrize("slope", [None, 0, 0.5])
def test_polygon_equals_rectangle(dock, vertices, slope):
    shape = (10, 10)
    if slope is not None:
        # A plane through the volume, tilted for a nonzero slope.
        shape = (5, 10, 10)
        vertices = np.insert(vertices, 0, 1 + slope * vertices[:, 0], axis=1)
    image = dock.viewer.add_image(np.zeros(shape))
    grid = np.argwhere(np.ones(shape))
    inside = []
    for kind in ("rectangle", "polygon"):
        layer = dock.viewer.add_shapes([vertices], shape_type=kind, ndim=len(shape))
        inside.append(Region.from_layer(image, layer).contains(grid))
    np.testing.assert_array_equal(*inside)
    if not slope:
        assert np.count_nonzero(inside[1]) == 25 * (1 if slope is None else 5)


def test_polygon_without_area_is_no_region(dock):
    image = dock.viewer.add_image(np.zeros((9, 9)))
    line = dock.viewer.add_shapes([[[0, 0], [1, 1], [2, 2]]], shape_type="polygon")
    assert Region.from_layer(image, line).areas == []


@pytest.mark.parametrize("scale, shift, size", [(2, 0, 2), (2, 0.5, 2), (1, 0.5, 1), (3, 0, 3)])
def test_label_pixels_cover_equal_areas(dock, scale, shift, size):
    image = dock.viewer.add_image(np.zeros((20, 20)))
    grid = np.argwhere(np.ones((20, 20)))
    for k in range(1, 5):
        labels = np.zeros((6, 6), dtype=np.uint8)
        labels[k, k] = 1
        layer = dock.viewer.add_labels(labels, scale=(scale,) * 2, translate=(shift,) * 2)
        assert Region.from_layer(image, layer).contains(grid).sum() == size**2


@pytest.mark.parametrize("rank", [2, 3])
def test_nonzero_labels_as_region(dock, qtbot, rank):
    values = np.random.default_rng(3).random((5, 20, 24))
    painted = np.zeros((10, 12) if rank == 2 else (5, 10, 12), dtype=np.uint8)
    painted[..., 2:6, 3:9] = 4
    scale = (2, 2) if rank == 2 else (1, 2, 2)
    layer = dock.viewer.add_labels(painted, scale=scale, name="Cell")
    image = dock.viewer.add_image(values)
    dock.sources.setCurrentIndex(1)
    assert dock.image is image and dock.roi.count() == 2
    _run(dock, qtbot)
    everything = dock.filtered
    dock.roi.setCurrentIndex(1)
    assert dock.region is layer and "Nonzero pixels" in dock.roi_info.text()
    assert ("projected" in dock.roi_info.text()) == (rank == 2)

    def expected():
        mask = np.broadcast_to(layer.data, (5, 10, 12)) != 0
        hit = np.zeros(len(everything), dtype=bool)
        for points in (dock.result.creators, dock.result.destroyers):
            p = points[everything].astype(int)
            valid = p[:, 0] >= 0
            y, x = (np.minimum((p[:, k] + 1) // 2, n) for k, n in ((1, 10), (2, 12)))
            inside = valid & (y < 10) & (x < 12)
            hit[inside] |= mask[p[inside, 0], y[inside], x[inside]]
        return everything[hit]

    np.testing.assert_array_equal(dock.filtered, expected())
    before = len(dock.filtered)
    result = dock.result
    layer.brush_size = 1
    added = np.zeros(painted.shape, dtype=bool)
    added[..., 6:9, 3:9] = True
    layer.data_setitem(np.nonzero(added), 1)
    qtbot.waitUntil(lambda: len(dock.filtered) > before)
    np.testing.assert_array_equal(dock.filtered, expected())
    layer.undo()
    qtbot.waitUntil(lambda: len(dock.filtered) == before)
    # The diagram of the image itself is unchanged.
    assert dock.result is result
    layer.data = np.ones_like(painted)
    qtbot.waitUntil(lambda: len(dock.filtered) > before)
    np.testing.assert_array_equal(dock.filtered, expected())
    layer.data = np.ones((2, 5, 10, 12), dtype=np.uint8)
    assert dock.region is None and dock.roi.count() == 1
    assert len(dock.filtered) == len(everything)
    # Suitable data brings the layer back, and only a listed layer is offered.
    layer.data = painted
    assert dock.roi.count() == 2 and dock.region is None
    layer.data = np.ones((2, 5, 10, 12), dtype=np.uint8)
    assert dock.roi.count() == 1
    dock.viewer.layers.remove(layer)
    layer.data = painted
    assert dock.roi.count() == 1 and len(dock.filtered) == len(everything)


def test_undo_a_different_edit_of_a_region(dock, qtbot):
    region = dock.viewer.add_labels(np.zeros((12, 12), dtype=np.uint8), name="Cell")
    dock.viewer.add_image(np.random.default_rng(6).random((12, 12)))
    _run(dock, qtbot)
    dock.roi.setCurrentIndex(1)
    assert dock.region is region and len(dock.filtered) == 0
    for rows in (range(6), range(4, 12)):
        # One stroke of the brush enters the history as a single edit.
        with region.block_history():
            for row in rows:
                region.data_setitem((np.full(12, row), np.arange(12)), 1)
        qtbot.waitUntil(lambda: len(dock.filtered) > 0)
        region.undo()
        qtbot.waitUntil(lambda: len(dock.filtered) == 0)


def test_lazy_labels_are_no_region(dock):
    da = pytest.importorskip("dask.array")
    dock.viewer.add_labels(da.zeros((9, 9), dtype=np.uint8))
    dock.viewer.add_image(np.zeros((9, 9)))
    assert dock.roi.count() == 1


def test_curve_of_living_intervals(dock, qtbot):
    values = np.random.default_rng(5).random((40, 40))
    dock.viewer.add_image(values)
    _run(dock, qtbot)
    curve, result = dock.curve, dock.result
    positions = [0, 137, 500, 999, 1000]
    assert len(curve.counts) == 1001
    for position in positions:
        dock.threshold.setValue(position)
        assert curve.counts[position] == result.betti(dock.level)[1]
        assert curve.frame == position
    assert dock.level == result.high
    assert dock.peak.text() == f"max {max(curve.counts):,}"
    dock.show()
    area = curve.contentsRect()
    qtbot.mouseClick(curve, Qt.LeftButton, pos=QPoint(area.left() + area.width() // 4, 10))
    assert abs(dock.threshold.value() - 250) < 10
    level = dock.level
    qtbot.mouseClick(curve, Qt.RightButton, pos=QPoint(area.left() + 5, 10))
    assert dock.level == level
    # An exact value between two positions is replaced by the clicked position.
    position = dock.threshold.value()
    exact = float(dock._level_at(position)) + 1e-6
    dock.level_edit.setText(repr(exact))
    dock.level_edit.editingFinished.emit()
    assert dock.level == exact and dock.threshold.value() == position
    curve.picked.emit(position)
    assert dock.level == dock._level_at(position)
    # The curve describes the intervals of the diagram.
    dock.minimum.setText("0.2")
    dock.minimum.editingFinished.emit()
    birth, death = result.pairs[dock.filtered, 1:3].T
    t = dock.level
    assert curve.counts[dock.threshold.value()] == np.sum((birth <= t) & (t < death))
    dock.viewer.add_image(np.ones((6, 6)))
    _run(dock, qtbot)
    dock.dimension.setCurrentIndex(0)
    assert set(curve.counts) == {1} and not dock.threshold.isEnabled()


def test_curve_of_a_reference(dock, qtbot):
    for seed in (1, 2):
        dock.viewer.add_image(np.random.default_rng(seed).random((20, 20)))
        _run(dock, qtbot)
    assert dock.curve.reference == []
    dock.compare.choices.setCurrentIndex(1)
    other = dock.compare.reference.results[0]
    dock.threshold.setValue(420)
    assert dock.curve.reference[420] == other.betti(dock.level)[1]
    dock.curve.grab()


def test_longest_pairs_and_statistics_file(dock, qtbot, tmp_path, monkeypatch):
    dock.viewer.add_image(np.random.default_rng(6).random((30, 30)))
    assert not dock.statistics_action.isEnabled()
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(3)
    birth, death = dock.result.pairs[dock.filtered, 1:3].T
    longest = dock.filtered[np.argsort(birth - death, kind="stable")[:10]]
    np.testing.assert_array_equal(dock.overlays.births.data, dock.result.creators[longest])
    dock.dimension.setCurrentIndex(0)
    assert len(dock.overlays.births.data) == 10 and len(dock.overlays.deaths.data) == 9
    path = tmp_path / "statistics.csv"
    monkeypatch.setattr(_widget.QFileDialog, "getSaveFileName", lambda *a: (str(path), "CSV"))
    dock.statistics_action.trigger()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["dimension"] for r in rows] == ["0", "1"] and "2 rows" in dock.info.text()
    dock.viewer.layers.clear()
    assert not dock.statistics_action.isEnabled()


def _blocks(dock):
    """Compare the map and its place in the world with the pixels of the image."""
    layer, image = dock.overlays.map, dock.image
    block = np.array(layer.metadata["block"])
    assert layer.data.shape == tuple(-(-np.array(image.data.shape) // block))
    for pixel in np.random.default_rng(0).integers(0, image.data.shape, (40, image.ndim)):
        inside = layer.world_to_data(image.data_to_world(pixel))
        np.testing.assert_array_equal(
            np.rint(inside + 1e-6 * (inside % 1 == 0.5)), pixel // block
        )
    for extent in ("extent", "_extent_augmented"):
        np.testing.assert_allclose(getattr(layer, extent).world, getattr(image, extent).world)


@pytest.mark.parametrize("block", [0, 2, 3, 7])
@pytest.mark.parametrize(
    "geometry",
    [
        {"scale": (2, 0.5), "translate": (-3, 8)},
        {"scale": (-1, 2), "rotate": 30, "shear": [0.4], "translate": (5, 6)},
        {"scale": (2, 3), "affine": [[0.8, -0.6, 4], [0.6, 0.8, -9], [0, 0, 1]]},
    ],
)
def test_map_covers_its_pixels(dock, qtbot, block, geometry):
    dock.viewer.add_image(np.random.default_rng(8).random((95, 71)), **geometry)
    dock.block.setValue(block)
    dock.marked.setCurrentIndex(4)
    _run(dock, qtbot)
    before = dock.viewer.layers.extent.world
    _blocks(dock)
    size = dock.overlays.map.metadata["block"][0]
    assert size == (block or 4) and dock.map_info.text().startswith(f"{size} pixels · largest ")
    dock.marked.setCurrentIndex(0)
    dock.viewer.layers.remove(dock.overlays.map)
    np.testing.assert_allclose(dock.viewer.layers.extent.world, before)


def test_map_follows_the_filters(dock, qtbot):
    volume = np.random.default_rng(9).random((9, 20, 31))
    dock.viewer.add_image(volume, scale=(4, 1, 1))
    _run(dock, qtbot)
    slider = dock.viewer.dims.range[0]
    assert dock.map_panel.isHidden() and dock.overlays.map is None
    dock.marked.setCurrentIndex(4)
    layer = dock.overlays.map
    names = [i.name for i in dock.viewer.layers]
    assert names[1:] == ["PH · Threshold", "PH · Lifetime map", "PH · Endpoints"]
    assert dock.viewer.layers.selection.active is dock.image and layer not in dock._images
    assert not dock.map_panel.isHidden()

    def check():
        block = layer.metadata["block"][0]
        expected = dock.result.lifetime_map(dock.dimension.currentIndex(), dock.filtered, block)
        np.testing.assert_array_equal(layer.data, expected)
        assert layer.visible and layer.contrast_limits == [0, expected.max()]
        assert layer.contrast_limits_range == [0, expected.max()]
        return len(dock.filtered)

    counts = [check()]
    dock.block.setValue(4)
    layer = dock.overlays.map
    _blocks(dock)
    assert dock.viewer.dims.range[0] == slider and check() == counts[0]
    dock.minimum.setText("0.3")
    dock.minimum.editingFinished.emit()
    counts.append(check())
    dock.on_plane.setChecked(True)
    counts.append(check())
    assert counts[0] > counts[1] > counts[2]
    before = layer.data.copy()
    dock.viewer.dims.set_point(0, 4 * 7)
    qtbot.waitUntil(lambda: dock.section == ((0, 7),))
    check()
    assert not np.array_equal(layer.data, before)
    dock.on_plane.setChecked(False)
    dock.draw_roi.click()
    dock.region.add_rectangles([[7, 2, 2], [7, 2, 18], [7, 12, 18], [7, 12, 2]])
    assert not len(dock.filtered) and not layer.visible
    qtbot.waitUntil(lambda: 0 < len(dock.filtered) < counts[1])
    check()
    dock.dimension.setCurrentIndex(0)
    check()
    # The threshold does not matter for the map.
    data = layer.data
    dock.threshold.setValue(300)
    assert layer.data is data
    dock.viewer.dims.ndisplay = 3
    qtbot.waitUntil(lambda: dock.section == ())
    check()
    dock.minimum.setText("5")
    dock.minimum.editingFinished.emit()
    assert not layer.visible and dock.map_info.text() == "No finite intervals"
    assert not layer.data.any()
    dock.minimum.setText("0")
    dock.minimum.editingFinished.emit()
    check()
    dock.marked.setCurrentIndex(1)
    assert not layer.visible and dock.map_panel.isHidden() and dock.overlays.births.visible
    dock.marked.setCurrentIndex(4)
    check()
    assert not dock.overlays.births.visible
    dock.close()
    assert all(not i.name.startswith("PH ·") for i in dock.viewer.layers)


@pytest.mark.parametrize("shape", [(5, 40, 30), (4, 9, 12, 10)])
def test_map_of_a_movie(dock, qtbot, monkeypatch, shape):
    movie = np.random.default_rng(3).random(shape).astype(np.float32)
    movie[1:] *= np.linspace(0.2, 1, shape[0] - 1).reshape(-1, *(1,) * (len(shape) - 1))
    dock.viewer.add_image(movie, rgb=False, scale=(3, *(2,) * (len(shape) - 1)))
    dock.scope.setCurrentIndex(1)
    dock.block.setValue(4)
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(4)
    calls = []
    compute = _analysis.Result.lifetime_map
    monkeypatch.setattr(
        _analysis.Result, "lifetime_map", lambda *a: calls.append(1) or compute(*a)
    )
    _blocks(dock)

    def check(section=()):
        dim, least = dock.dimension.currentIndex(), dock.min_life
        expected = [compute(r, dim, r.select(dim, least, section), 4) for r in dock.frames]
        layer = dock.overlays.map
        np.testing.assert_array_equal(layer.data, expected)
        # All frames have the same colors.
        assert layer.contrast_limits == [0, np.max(expected)] and layer.visible

    check()
    assert dock.result.frame != 0
    dock.frame.setValue(0)
    qtbot.waitUntil(lambda: dock.result.frame == 0)
    check()
    assert not calls
    dock.minimum.setText("0.2")
    dock.minimum.editingFinished.emit()
    check()
    assert len(calls) == shape[0]
    if len(shape) == 4:
        dock.on_plane.setChecked(True)
        plane = dict(dock.section)[1]
        check([(1, plane)])
        calls.clear()
        dock.frame.setValue(2)
        qtbot.waitUntil(lambda: dock.result.frame == 2)
        check([(1, plane)])
        assert not calls
        dock.on_plane.setChecked(False)
    # The map returns with the movie after a change of the hidden axis.
    order = dock.viewer.dims.order
    dock.viewer.dims.order = (1, 0, *order[2:])[::-1]
    qtbot.waitUntil(dock.movie.isHidden)
    assert dock.overlays.map is None
    dock.viewer.dims.order = order
    qtbot.waitUntil(lambda: not dock.movie.isHidden())
    check()


def test_map_follows_a_region_that_moves(dock, qtbot):
    movie = np.random.default_rng(4).random((3, 24, 24)).astype(np.float32)
    painted = np.zeros(movie.shape, dtype=np.uint8)
    painted[1, 4:12, 4:12] = painted[2, 12:20, 12:20] = 1
    region = dock.viewer.add_labels(painted)
    dock.viewer.add_image(movie, rgb=False)
    dock.scope.setCurrentIndex(1)
    dock.marked.setCurrentIndex(4)
    dock.block.setValue(1)
    dock.viewer.dims.set_point(0, 0)
    _run(dock, qtbot)
    dock.roi.setCurrentIndex(1)

    def check():
        for r, sums in zip(dock.frames, dock.overlays.map.data, strict=True):
            hit = [
                any(p[0] >= 0 and region.data[(r.frame, *p.astype(int))] for p in ends)
                for ends in zip(r.creators, r.destroyers, strict=True)
            ]
            rows = np.flatnonzero(np.array(hit) & (r.pairs[:, 0] == 1))
            np.testing.assert_array_equal(sums, r.lifetime_map(1, rows))

    # The region is empty in the current frame, but not in the others.
    assert dock.result.frame == 0 and not len(dock.filtered) and dock.overlays.map.visible
    check()
    region.data_setitem((np.array([0]), np.array([5]), np.array([5])), 1)
    region.paint((0, 10, 10), 1)
    # A change of the block does not wait for the region, which follows soon.
    dock.block.setValue(2)
    dock.block.setValue(1)
    qtbot.waitUntil(lambda: len(dock.filtered) > 0)
    check()
    # napari sends no event at all when an edit of a hidden layer is undone.
    region.visible = False
    region.undo()
    dock.frame.setValue(1)
    qtbot.waitUntil(lambda: dock.result.frame == 1)
    check()


def test_new_type_of_a_shape(dock, qtbot):
    dock.viewer.add_image(np.random.default_rng(2).random((24, 24)))
    _run(dock, qtbot)
    dock.marked.setCurrentIndex(4)
    dock.block.setValue(1)
    dock.draw_roi.click()
    dock.region.add_rectangles([[0, 0], [0, 23], [23, 23], [23, 0]])
    qtbot.waitUntil(lambda: len(dock.filtered) > 0)
    count = len(dock.filtered)
    dock.region.shape_type = ["ellipse"]
    qtbot.waitUntil(lambda: len(dock.filtered) < count)
    roi = Region.from_layer(dock.image, dock.region)
    np.testing.assert_array_equal(dock.filtered, dock.result.select(1, roi=roi))
    expected = dock.result.lifetime_map(1, dock.filtered)
    np.testing.assert_array_equal(dock.overlays.map.data, expected)


def test_input_with_new_axes_below_a_region(dock, qtbot):
    dock.viewer.add_labels(np.zeros((3, 9, 9), dtype=np.uint8))
    labels = np.random.default_rng(1).integers(0, 2, (3, 9, 9)).astype(np.uint8)
    layer = dock.viewer.add_labels(labels)
    dock.roi.setCurrentIndex(1)
    _run(dock, qtbot)
    assert not len(dock.filtered) and dock.overlays.markers is None
    # The region has too many axes now, and the old result is not filtered again.
    layer.data = labels[1]
    assert dock.region is None and dock.result is None and dock.roi.count() == 1
    _run(dock, qtbot)


def test_closed_dock_releases_the_region(dock, qtbot):
    painted = np.ones((9, 9), dtype=np.uint8)
    layer = dock.viewer.add_labels(painted)
    dock.viewer.add_image(np.random.default_rng(1).random((9, 9)))
    _run(dock, qtbot)
    dock.roi.setCurrentIndex(1)
    assert dock._filters[-1] is not None
    dock.viewer.layers.remove(layer)
    dock.close()
    assert dock._filters is None and dock._roi is None


def test_areas_lie_below_all_marks(dock, qtbot):
    image = dock.viewer.add_image(np.random.default_rng(3).random((8, 9)))
    _run(dock, qtbot)
    dock.overlays.clear()
    dock.overlays.mark_bar(image, [("start", (2, 3))])
    dock.marked.setCurrentIndex(4)
    dock._set_level(0.4)
    names = [layer.name for layer in dock.viewer.layers]
    assert names[1:] == ["PH · Threshold", "PH · Lifetime map", "PH · Time bar"]


def test_map_of_a_constant_image(dock, qtbot):
    dock.viewer.add_image(np.ones((6, 7)))
    dock.marked.setCurrentIndex(4)
    _run(dock, qtbot)
    for dim in (0, 1):
        dock.dimension.setCurrentIndex(dim)
        assert dock.overlays.map is None and dock.map_info.text() == "No finite intervals"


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

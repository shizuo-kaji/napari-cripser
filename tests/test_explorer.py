"""Exercise the real Qt dock, worker signals, layer transforms and sample data."""

from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from napari.components import ViewerModel
from napari.layers import Labels
from npe2 import PluginManifest

from napari_cripser import _widget
from napari_cripser._layers import current_plane
from napari_cripser._samples import same_dice, two_loops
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
        qtbot.waitUntil(lambda ep=endpoint: dock.plane == (0, int(ep[0])))
        assert dock.row == target
        assert dock.overlays.mask.data.shape == (1, 17, 19)
        assert dock.overlays.mask.translate[0] == 10 + 3 * endpoint[0]

    # Without the endpoint filter, moving a slice must preserve zoom.
    dock.diagram.ax.set_xlim(1.0, 8.0)
    before = dock.groups
    new_index = (dock.plane[1] + 1) % data.shape[0]
    v.dims.set_point(0, 10 + 3 * new_index)
    qtbot.waitUntil(lambda: dock.plane == (0, new_index))
    assert dock.groups is before
    np.testing.assert_allclose(dock.diagram.ax.get_xlim(), (1.0, 8.0))

    dock.on_plane.setChecked(True)
    v.dims.order = (2, 0, 1)
    v.dims.set_point(2, 5 + 4)
    qtbot.waitUntil(lambda: dock.plane == (2, 4))
    np.testing.assert_array_equal(dock.filtered, result.select(1, plane=(2, 4)))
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
    assert current_plane(v, image) == (0, 3)
    image.shear = [0.1, 0, 0]
    assert current_plane(v, image) is None


def test_input_selection_and_range_errors(dock, qtbot):
    v = dock.viewer
    v.add_layer(Labels(np.ones((10, 10), dtype=int)))
    assert not dock.compute.isEnabled()
    v.add_image(np.zeros((8, 8, 3)), rgb=True)
    assert not dock.compute.isEnabled()
    v.add_image([np.zeros((16, 16)), np.zeros((8, 8))], multiscale=True)
    assert not dock.compute.isEnabled()
    da = pytest.importorskip("dask.array")
    v.add_image(da.zeros((10, 10), chunks=(5, 5)))
    assert not dock.compute.isEnabled()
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

"""Zigzag operations in the actual Qt dock, including late results."""

import csv
from threading import Event

import numpy as np
import pytest
from napari.components import ViewerModel
from qtpy.QtCore import QPoint, Qt

from napari_cripser import _barcode
from napari_cripser._widget import Explorer
from napari_cripser._zigzag import same_counts


def _run(widget, qtbot):
    assert widget.compute.isEnabled(), widget.info.text()
    widget.compute.click()
    qtbot.waitUntil(lambda: widget.worker is None, timeout=10000)
    assert widget.frames is not None, widget.info.text()


def _zigzag(widget, qtbot):
    panel = widget.barcode
    assert panel.run.isEnabled()
    panel.run.click()
    qtbot.waitUntil(lambda: panel.worker is None, timeout=10000)
    assert panel.table is not None, panel.note.text()
    assert widget.compute.isEnabled()


def test_installed_same_counts(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    v = make_napari_viewer(show=False)
    container, widget = v.window.add_plugin_dock_widget("napari-cripser")
    v.open_sample("napari-cripser", "same-counts")
    assert widget.image.name == "Replaced hole"
    _run(widget, qtbot)
    assert widget.timeline.counts == [1] * 4
    panel = widget.barcode
    assert panel.connection == "union"
    _zigzag(widget, qtbot)
    np.testing.assert_array_equal(panel.bars.data, [[0, 1], [2, 3]])
    # Clicking the left-hand label jumps to the first observed frame in that row.
    panel.bars.resize(300, panel.bars.height())
    qtbot.mouseClick(
        panel.bars.viewport(), Qt.LeftButton, pos=QPoint(5, panel.bars.row_height + 3)
    )
    qtbot.waitUntil(lambda: widget.result.frame == 2)
    assert panel.bars.frame == 2
    table = panel.table
    widget.dimension.setCurrentIndex(0)
    assert panel.table is table
    np.testing.assert_array_equal(panel.bars.data, [[0, 3]])
    widget.dimension.setCurrentIndex(1)
    widget.minimum.setText("2")
    widget.minimum.editingFinished.emit()
    assert not len(widget.filtered) and len(panel.bars.data) == 2
    file = tmp_path / "bars.csv"
    monkeypatch.setattr(_barcode.QFileDialog, "getSaveFileName", lambda *args: (str(file), "CSV"))
    panel.save.click()
    with file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted((row["first_frame"], row["last_frame"]) for row in rows) == [
        ("0", "1"),
        ("2", "3"),
    ]
    panel.connect_mode.setCurrentIndex(1)
    assert panel.table is None and panel.bars.isHidden()
    _zigzag(widget, qtbot)
    np.testing.assert_array_equal(panel.bars.data, [[0, 1.5], [1.5, 3]])
    widget.threshold.setValue(1000)
    assert panel.table is None and not panel.save.isEnabled()
    widget.sources.setCurrentIndex(0)
    assert widget.image.name == "Persistent hole"
    assert [layer.visible for layer in v.layers] == [True, False]
    _run(widget, qtbot)
    assert widget.timeline.counts == [1] * 4
    _zigzag(widget, qtbot)
    np.testing.assert_array_equal(panel.bars.data, [[0, 3]])
    v.window.remove_dock_widget(container)
    assert panel.table is None and panel.data is None and panel.frames is None


def test_scrolled_bars_and_timeline_share_frame_positions(qtbot):
    v = ViewerModel()
    widget = Explorer(v)
    qtbot.addWidget(widget)
    data = np.zeros((7, 10, 32), dtype=np.uint8)
    data[:, 1:-1, 1:-1] = 1
    for frame in range(7):
        data[frame, 4, 3 + frame * 4] = 0
    v.add_labels(data)
    widget.scope.setCurrentIndex(1)
    widget.show()
    _run(widget, qtbot)
    _zigzag(widget, qtbot)
    bars = widget.barcode.bars
    timeline = widget.timeline
    qtbot.waitUntil(lambda: bars.verticalScrollBar().isVisible())
    assert len(bars.data) == 7
    bars.verticalScrollBar().setValue(2)
    qtbot.mouseClick(bars.viewport(), Qt.LeftButton, pos=QPoint(4, 4 * bars.row_height + 2))
    qtbot.waitUntil(lambda: widget.result.frame == 6)
    left, width = bars._span()
    assert timeline.contentsRect().left() == left + bars.viewport().x()
    assert timeline.contentsRect().width() == width
    qtbot.mouseClick(timeline, Qt.LeftButton, pos=QPoint(left, 10))
    qtbot.waitUntil(lambda: widget.result.frame == 0)
    widget.barcode.connect_mode.setCurrentIndex(1)
    assert timeline.contentsRect().left() == 6
    widget.close()


def test_connector_only_has_no_frame(qtbot):
    v = ViewerModel()
    widget = Explorer(v)
    qtbot.addWidget(widget)
    data = np.zeros((2, 7, 7), dtype=np.uint8)
    data[:, 1:6, 1:6] = 1
    data[:, 2:5, 2:5] = 0
    data[0, 1, 3] = data[1, 5, 3] = 0
    v.add_labels(data)
    widget.scope.setCurrentIndex(1)
    _run(widget, qtbot)
    _zigzag(widget, qtbot)
    panel = widget.barcode
    np.testing.assert_array_equal(panel.bars.data, [[0.5, 0.5]])
    assert widget.timeline.counts == [0, 0]
    frame = widget.result.frame
    qtbot.mouseClick(panel.bars.viewport(), Qt.LeftButton, pos=QPoint(3, 3))
    assert widget.result.frame == frame
    assert "only between" in panel.note.text()
    widget.close()


@pytest.mark.parametrize("change", ["threshold", "connection", "remove", "close"])
def test_discard_pending_barcode(qtbot, monkeypatch, change):
    v = ViewerModel()
    widget = Explorer(v)
    qtbot.addWidget(widget)
    data, kwargs, _ = same_counts()[1]
    layer = v.add_labels(data, **kwargs)
    _run(widget, qtbot)
    panel = widget.barcode
    started, finish = Event(), Event()
    compute = _barcode.compute_barcode

    def delayed(*args):
        started.set()
        assert finish.wait(10)
        return compute(*args)

    monkeypatch.setattr(_barcode, "compute_barcode", delayed)
    panel.run.click()
    try:
        qtbot.waitUntil(started.is_set)
        assert not widget.compute.isEnabled()
        if change == "threshold":
            widget._set_level(0.25)
        elif change == "connection":
            panel.connect_mode.setCurrentIndex(1)
        elif change == "remove":
            v.layers.remove(layer)
        else:
            widget.close()
    finally:
        finish.set()
    qtbot.waitUntil(lambda: panel.worker is None)
    assert panel.table is None and not panel.save.isEnabled()
    if change in ("threshold", "connection"):
        assert widget.compute.isEnabled() and panel.run.isEnabled()
        _zigzag(widget, qtbot)
    widget.close()

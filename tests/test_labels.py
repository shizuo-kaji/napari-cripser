"""Betti numbers of all labels, against a direct count and in the dock."""

import csv
from threading import Event

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_cripser import _labels, _panels
from napari_cripser._analysis import Options, analyze
from napari_cripser._labels import iter_labels, summarize_labels
from napari_cripser._samples import changing_labels
from napari_cripser._widget import Explorer


@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("shape", [(30, 34), (9, 11, 12)])
@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.uint64])
def test_table_matches_whole_image(construction, shape, dtype):
    labels = np.random.default_rng(11).integers(0, 4, shape).astype(dtype)
    table = summarize_labels(labels, construction)
    assert table.columns["label"].tolist() == [1, 2, 3]
    for i, label in enumerate((1, 2, 3)):
        whole = analyze(labels, "binary", construction, Options(label=label))
        counts = [table.columns[f"betti_{d}"][i] for d in range(len(shape))]
        np.testing.assert_array_equal(counts, whole.betti(0))
        assert table.columns["size"][i] == np.count_nonzero(labels == label)
        assert labels[tuple(table.points[i])] == label


def test_sparse_negative_and_missing_ids():
    labels = np.zeros((20, 20), dtype=np.uint64)
    labels[2:9, 2:9] = 2**63 + 5
    labels[5, 5] = 0
    labels[12:, 12:] = 3
    table = summarize_labels(labels)
    assert table.columns["label"].tolist() == [3, 2**63 + 5]
    assert table.columns["betti_1"].tolist() == [0, 1]
    negative = np.zeros((6, 6), dtype=np.int32)
    negative[1:4, 1:4] = -2
    assert summarize_labels(negative).columns["label"].tolist() == [-2]
    assert len(summarize_labels(np.zeros((6, 6), dtype=np.uint8))) == 0
    assert summarize_labels(np.ones((6, 6), dtype=bool)).columns["betti_0"].tolist() == [1]
    with pytest.raises(ValueError, match="integer"):
        summarize_labels(np.zeros((6, 6)))


@pytest.mark.parametrize("shape", [(24, 30), (8, 9, 10), (3, 6, 7, 5)])
def test_large_ids_give_the_same_table(shape, monkeypatch):
    # Above the limit, boxes come from the foreground pixels alone.
    labels = np.random.default_rng(3).integers(0, 9, shape)
    labels[labels > 5] = 0
    expected = summarize_labels(labels, "T")
    monkeypatch.setattr(_labels, "DIRECT_IDS", 3)
    for data in (labels, np.asfortranarray(labels), labels.astype(np.uint64)):
        table = summarize_labels(data, "T")
        for name, column in expected.columns.items():
            np.testing.assert_array_equal(table.columns[name], column)
        np.testing.assert_array_equal(table.points, expected.points)


def test_movie_without_labels_can_stop(monkeypatch):
    seconds = iter(range(100))
    monkeypatch.setattr(_labels, "perf_counter", lambda: next(seconds))
    steps = iter_labels(np.zeros((20, 5, 5), dtype=np.uint8), by_frame=True)
    assert [next(steps) for _ in range(3)] == [(0, 0), (1, 0), (2, 0)]


@pytest.fixture
def dock(qtbot):
    widget = Explorer(ViewerModel())
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def _count(dock, qtbot):
    dock.summary.run.click()
    qtbot.waitUntil(lambda: dock.summary.worker is None, timeout=10000)


def test_visit_labels_and_keep_the_table(dock, qtbot, tmp_path, monkeypatch):
    labels = np.zeros((6, 40, 50), dtype=np.uint16)
    labels[1:3, 2:9, 3:12] = 7
    labels[4, 20:31, 30:41] = 900
    labels[4, 25, 35] = 0
    layer = dock.viewer.add_labels(labels, scale=(3, 2, 2), translate=(1, 4, 6))
    panel = dock.summary
    assert not panel.isHidden() and panel.view.isHidden()
    _count(dock, qtbot)
    table = panel.table
    assert [panel.model.headerData(i, _panels.Qt.Horizontal) for i in range(5)] == [
        "Label",
        "Size",
        "β0",
        "β1",
        "β2",
    ]
    panel.view.sortByColumn(3, _panels.Qt.DescendingOrder)
    assert panel.model.index(0, 0).data() == "900"
    # A selected row stays on its label.
    panel.view.selectRow(0)
    for order in (_panels.Qt.AscendingOrder, _panels.Qt.DescendingOrder):
        panel.view.sortByColumn(3, order)
        (chosen,) = panel.view.selectionModel().selectedRows()
        assert chosen.data() == "900"
    panel.view.clicked.emit(panel.model.index(0, 0))
    assert layer.selected_label == 900 and dock.label_id.text() == "900"
    qtbot.waitUntil(lambda: dock.viewer.dims.point[0] == 1 + 3 * 4)
    # One of the nearest pixels to the removed center of this square.
    center = dock.viewer.scene.camera.center
    y, x = (center[-2] - 4) / 2, (center[-1] - 6) / 2
    assert labels[4, round(y), round(x)] == 900 and abs(y - 25) + abs(x - 35) == 1
    assert panel.table is table
    dock.compute.click()
    qtbot.waitUntil(lambda: dock.worker is None, timeout=10000)
    assert dock.result.betti(0).tolist() == [1, 1, 0] and panel.table is table

    file = tmp_path / "labels.csv"
    monkeypatch.setattr(_panels.QFileDialog, "getSaveFileName", lambda *a: (str(file), "CSV"))
    panel.save.click()
    with file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["label"], r["betti_1"], r["construction"]) for r in rows] == [
        ("7", "0", "T"),
        ("900", "1", "T"),
    ]
    dock.construction.setCurrentIndex(0)
    assert panel.table is None and panel.view.isHidden()
    _count(dock, qtbot)
    layer.brush_size = 1
    layer.paint((4, 25, 35), 900)
    assert panel.table is None
    _count(dock, qtbot)
    assert panel.table.columns["betti_1"].tolist() == [0, 0]
    layer.undo()
    qtbot.waitUntil(lambda: panel.table is None)
    dock.viewer.add_image(np.zeros((5, 5)))
    assert panel.isHidden()


def test_movie_table_lists_frames(dock, qtbot):
    data, properties, _ = changing_labels()[0]
    layer = dock.viewer.add_labels(data, **properties)
    _count(dock, qtbot)
    columns = dock.summary.table.columns
    main = columns["label"] == 1
    assert columns["frame"][main].tolist() == list(range(7))
    assert columns["betti_1"][main].tolist() == [0, 1, 2, 3, 2, 1, 0]
    dock.summary.picked.emit(int(np.flatnonzero(main)[5]))
    qtbot.waitUntil(lambda: dock.viewer.dims.current_step[0] == 5)
    assert layer.selected_label == 1
    dock.scope.setCurrentIndex(0)
    assert dock.summary.table is None


def test_large_lazy_labels_need_time_mode(dock):
    da = pytest.importorskip("dask.array")
    labels = da.zeros((1024, 1024, 1024), chunks=(1, 1024, 1024), dtype=np.uint8)
    dock.viewer.add_labels(labels)
    assert not dock.compute.isEnabled() and not dock.summary.run.isEnabled()
    dock.scope.setCurrentIndex(1)
    assert dock.compute.isEnabled() and dock.summary.run.isEnabled()


def test_memory_note_counts_the_frames_in_progress(dock, monkeypatch):
    da = pytest.importorskip("dask.array")
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "8")
    dock.viewer.add_image(da.zeros((1000, 100, 100), chunks=(1, 100, 100)))
    assert "MiB" in dock.info.text()
    dock.scope.setCurrentIndex(1)
    assert "MiB" not in dock.info.text() and "one frame at a time" in dock.info.text()
    dock.viewer.dims.set_point(0, 0)
    dock.viewer.add_image(da.zeros((9, 2048, 2048), chunks=(1, 2048, 2048)))
    dock.scope.setCurrentIndex(1)
    assert "128 MiB input copy" in dock.info.text()


def test_one_computation_at_a_time(dock, qtbot, monkeypatch):
    data, properties, _ = changing_labels()[0]
    dock.viewer.add_labels(data.copy(), **{**properties, "name": "Other labels"})
    dock.viewer.add_labels(data, **properties)
    dock.compute.click()
    assert not dock.summary.run.isEnabled()
    qtbot.waitUntil(lambda: dock.worker is None, timeout=10000)
    assert dock.summary.run.isEnabled() and dock.barcode.run.isEnabled()
    started, finish = Event(), Event()

    def blocked(*args):
        started.set()
        assert finish.wait(10)
        yield 0, 1

    monkeypatch.setattr(_panels, "iter_labels", blocked)
    panel = dock.summary
    panel.run.click()
    try:
        qtbot.waitUntil(started.is_set)
        assert not dock.compute.isEnabled() and not dock.barcode.run.isEnabled()
        assert "label count" in dock.info.text() and panel.run.text() == "Stop"
        # Another input cannot start before the previous count has ended.
        dock.sources.setCurrentIndex(0)
        assert panel.run.text() == "Stopping…" and not panel.run.isEnabled()
        assert not dock.compute.isEnabled()
    finally:
        finish.set()
    qtbot.waitUntil(lambda: panel.worker is None)
    assert panel.run.text() == "Count all labels" and panel.run.isEnabled()
    assert dock.compute.isEnabled() and panel.table is None


def test_new_dimensions_update_the_time_axis(dock):
    layer = dock.viewer.add_labels(np.ones((4, 10, 10), dtype=np.uint8))
    dock.scope.setCurrentIndex(1)
    region = dock.viewer.add_shapes(np.zeros((1, 4, 3)) + [[0], [1], [2], [3]], ndim=3)
    dock.roi.setCurrentIndex(1)
    assert dock.region is region
    layer.data = np.ones((10, 10), dtype=np.uint8)
    assert dock.scope.isHidden() and not dock._by_frame and dock.region is None
    assert dock.construction.itemText(0) == "V · 4 neighbors"
    assert dock.compute.isEnabled() and dock.summary.run.isEnabled()
    layer.data = np.ones((3, 4, 10, 10), dtype=np.uint8)
    assert not dock.scope.isHidden() and dock._by_frame
    assert dock.construction.itemText(1) == "T · 26 neighbors"


def test_stop_counting(dock, qtbot, monkeypatch):
    dock.viewer.add_labels(np.ones((8, 8), dtype=np.uint8))
    panel = dock.summary

    def endless(*args):
        while True:
            yield 0, 1

    monkeypatch.setattr(_panels, "iter_labels", endless)
    panel.run.click()
    qtbot.waitUntil(lambda: "counted" in panel.note.text())
    assert panel.run.text() == "Stop"
    panel.run.click()
    qtbot.waitUntil(lambda: panel.worker is None)
    assert panel.table is None and panel.note.isHidden()
    assert panel.run.text() == "Count all labels"

"""Betti numbers of all labels, against a direct count and in the dock."""

import csv
import gc
import time
import weakref
from threading import Event
from threading import enumerate as enumerate_threads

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


@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("shape", [(60, 70), (14, 15, 16), (5, 6, 7, 8)])
def test_stacked_labels_match_single_labels(construction, shape, monkeypatch):
    # Labels of very different sizes, some of them touching or inside others.
    rng = np.random.default_rng(29)
    labels = np.zeros(shape, dtype=np.int32)
    for i in range(1, 40):
        corner = [rng.integers(0, n) for n in shape]
        box = tuple(slice(c, c + rng.integers(1, n)) for c, n in zip(corner, shape, strict=True))
        labels[box][rng.random(labels[box].shape) < 0.8] = i
    monkeypatch.setattr(_labels, "BATCH_VOXELS", 4000)
    monkeypatch.setattr(_labels, "BATCH_LENGTH", 50)
    found = _labels._find_labels(labels)
    batches = list(_labels._batches(found))
    assert sorted(k for batch in batches for k in batch) == list(range(len(found)))
    assert 1 < len(batches) < len(found)
    table = summarize_labels(labels, construction)
    betti = np.stack([table.columns[f"betti_{d}"] for d in range(len(shape))], axis=1)
    for i, label in enumerate(table.columns["label"]):
        whole = analyze(labels, "binary", construction, Options(label=int(label)))
        np.testing.assert_array_equal(betti[i], whole.betti(0))
        assert labels[tuple(table.points[i])] == label


def test_large_labels_run_alone_on_all_threads(monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "4")
    monkeypatch.setattr(_labels, "BATCH_VOXELS", 60)
    monkeypatch.setattr(_labels, "LARGE_LABEL", 200)
    labels = np.zeros((60, 20), dtype=np.uint8)
    labels[:20], labels[20:40] = 1, 2
    labels[5, 5] = 0
    labels[42:45, 2:5], labels[50:55, 2:9] = 3, 4
    count, used, active = _labels._count_batch, [], []

    def counted(volume, found, construction, threads):
        used.append(([label for label, _ in found], threads))
        active.append(1)
        if threads != 1:
            assert len(active) == 1
        try:
            return count(volume, found, construction, threads)
        finally:
            active.pop()

    monkeypatch.setattr(_labels, "_count_batch", counted)
    table = summarize_labels(labels)
    assert table.columns["label"].tolist() == [1, 2, 3, 4]
    assert table.columns["betti_1"].tolist() == [1, 0, 0, 0]
    # With 0, CubicalRipser follows the variable set above.
    assert sorted(used) == [([1], 0), ([2], 0), ([3], 1), ([4], 1)]


def test_many_small_labels_respect_the_axis_limit():
    # A single stack of these labels would be longer than CubicalRipser allows.
    labels = np.arange(1, 40**3 + 1, dtype=np.int32).reshape(40, 40, 40)
    table = summarize_labels(labels)
    assert len(table) == 40**3 and np.all(table.columns["betti_0"] == 1)
    assert not table.columns["betti_1"].any() and not table.columns["betti_2"].any()


@pytest.mark.parametrize("construction", ["V", "T"])
@pytest.mark.parametrize("shape", [(32760, 2, 2), (32760, 1, 1, 1), (2, 32760)])
def test_label_as_long_as_the_axis_limit(shape, construction):
    table = summarize_labels(np.ones(shape, dtype=np.uint8), construction)
    betti = [table.columns[f"betti_{i}"].tolist() for i in range(len(shape))]
    assert betti == [[1], *([0] for _ in shape[1:])]


def test_stacks_stay_within_the_limits():
    # The size of the stack with the wide label exceeds the range of int32.
    labels = np.zeros((2, 140000), dtype=np.uint16)
    labels[0, :8000] = np.arange(1, 8001)
    labels[1] = 8001
    found = _labels._find_labels(labels)
    batches = list(_labels._batches(found))
    assert sorted(k for batch in batches for k in batch) == list(range(8001))
    for batch in batches:
        boxes = [[s.stop - s.start for s in found[k][1]] for k in batch]
        length = sum(rows + 1 for rows, _ in boxes)
        assert len(batch) == 1 or length <= _labels.BATCH_LENGTH
        assert len(batch) == 1 or length * max(w for _, w in boxes) <= _labels.BATCH_VOXELS


@pytest.mark.parametrize("shape, most", [((40, 40), 2), ((40, 40, 1), 4)])
def test_batches_share_the_threads(shape, most, monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "4")
    pools = []

    class Pool(_labels.ThreadPoolExecutor):
        def __init__(self, workers, **kwargs):
            pools.append(workers)
            super().__init__(workers, **kwargs)

    monkeypatch.setattr(_labels, "ThreadPoolExecutor", Pool)
    summarize_labels(np.ones(shape, dtype=np.uint8))
    # A 2D computation takes two threads in any case.
    assert pools == [most]


def test_stopped_count_starts_no_further_batch(monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "1")
    monkeypatch.setattr(_labels, "BATCH_VOXELS", 1)
    seconds = iter(range(1000))
    monkeypatch.setattr(_labels, "perf_counter", lambda: next(seconds))
    counted, first, resume = [], Event(), Event()
    count = _labels._count_batch

    def slow(volume, labels, *args):
        counted.append(labels)
        if len(counted) == 2:
            first.set()
            assert resume.wait(10)
        return count(volume, labels, *args)

    monkeypatch.setattr(_labels, "_count_batch", slow)
    steps = iter_labels(np.arange(1, 65, dtype=np.uint8).reshape(8, 8))
    assert next(steps)[1] == 0 and next(steps)[1] == 1
    assert first.wait(10)
    resume.set()
    steps.close()
    assert 2 <= len(counted) < 64


def test_stop_reaches_the_queue_of_the_other_threads(monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "4")
    monkeypatch.setattr(_labels, "BATCH_VOXELS", 1)
    stop, second = Event(), Event()
    late, count = [], _labels._count_batch

    def slow(volume, labels, *args):
        late.append(stop.is_set())
        if labels[0][0] == 1:
            # The other thread takes batches from the queue in the meantime.
            assert second.wait(10)
            stop.set()
            time.sleep(0.1)
        else:
            second.set()
        return count(volume, labels, *args)

    monkeypatch.setattr(_labels, "_count_batch", slow)
    steps = iter_labels(np.arange(1, 251, dtype=np.uint8).reshape(10, 25), stopped=stop.is_set)
    with pytest.raises(StopIteration) as ended:
        while True:
            next(steps)
    # One batch can pass the check just before the stop.
    assert ended.value.value is None and sum(late) <= 1


@pytest.mark.parametrize("setting, threads", [("0", 0), ("auto", 0), ("6", 0), ("", 12)])
def test_large_labels_keep_the_thread_setting(setting, threads, monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 13)
    monkeypatch.setenv("CRIPSER_NUM_THREADS", setting)
    monkeypatch.setattr(_labels, "LARGE_LABEL", 10)
    used, count = [], _labels._count_batch

    def counted(volume, labels, construction, threads):
        used.append(threads)
        return count(volume, labels, construction, 1)

    monkeypatch.setattr(_labels, "_count_batch", counted)
    summarize_labels(np.ones((9, 9), dtype=np.uint8))
    # CubicalRipser reads the variable itself when it receives 0.
    assert used == [threads]


@pytest.mark.parametrize("limit", [10, 2**20])
def test_movie_releases_the_previous_frame(limit, monkeypatch):
    class Movie:
        shape, dtype = (3, 9, 9), np.dtype(np.uint8)

        def __getitem__(self, i):
            frame = np.full((9, 9), i == 0, dtype=np.uint8)
            frames.append(weakref.ref(frame))
            return frame

    frames, alive, find = [], [], _labels._find_labels

    def seen(volume):
        gc.collect()
        alive.append(sum(frame() is not None for frame in frames))
        return find(volume)

    monkeypatch.setattr(_labels, "LARGE_LABEL", limit)
    monkeypatch.setattr(_labels, "_find_labels", seen)
    assert len(summarize_labels(Movie(), by_frame=True)) == 1
    assert alive == [1, 1, 1]


def test_stop_ends_the_batches_with_the_worker(dock, qtbot, monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "1")
    monkeypatch.setattr(_labels, "BATCH_VOXELS", 1)
    counted, started, resume = [], Event(), Event()
    count = _labels._count_batch

    def slow(volume, labels, *args):
        counted.append(labels)
        started.set()
        assert resume.wait(10)
        return count(volume, labels, *args)

    monkeypatch.setattr(_labels, "_count_batch", slow)
    dock.viewer.add_labels(np.arange(1, 65, dtype=np.uint8).reshape(8, 8))
    dock.summary.run.click()
    assert started.wait(10)
    dock.summary.run.click()
    assert dock.summary.run.text() == "Stopping…"
    resume.set()
    qtbot.waitUntil(lambda: dock.summary.worker is None, timeout=10000)
    finished = len(counted)
    assert finished < 64 and dock.summary.table is None
    names = [thread.name for thread in enumerate_threads()]
    assert not any(name.startswith("cripser-label") for name in names)
    qtbot.wait(50)
    assert len(counted) == finished
    # The next count is not affected.
    _count(dock, qtbot)
    assert len(dock.summary.table) == 64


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
    assert "about 384 MiB" in dock.info.text()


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

    def endless(data, construction, by_frame, stopped):
        while not stopped():
            yield 0, 1

    monkeypatch.setattr(_panels, "iter_labels", endless)
    panel.run.click()
    qtbot.waitUntil(lambda: "counted" in panel.note.text())
    assert panel.run.text() == "Stop"
    panel.run.click()
    qtbot.waitUntil(lambda: panel.worker is None)
    assert panel.table is None and panel.note.isHidden()
    assert panel.run.text() == "Count all labels"

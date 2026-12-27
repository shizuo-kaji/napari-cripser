"""Lazy movies, several frames at once and the functions for scripts."""

import re
import threading
from pathlib import Path

import cripser
import numpy as np
import pytest
from npe2 import PluginManifest

import napari_cripser
from napari_cripser import _analysis
from napari_cripser._analysis import Options, analyze, frame_plan, iter_frames
from napari_cripser._widget import _movie_worker
from napari_cripser._zigzag import compute_barcode


class LazyMovie:
    """The part of the array interface shared by Dask, Zarr and HDF5."""

    def __init__(self, data):
        self._data = data
        self.shape, self.dtype = data.shape, data.dtype
        self.reads = []

    def __getitem__(self, key):
        assert isinstance(key, int), "Read a movie one frame at a time"
        self.reads.append(key)
        return self._data[key]


@pytest.fixture
def movie():
    return np.random.default_rng(5).random((9, 20, 24)).astype(np.float32)


@pytest.mark.parametrize("mode", ["dark", "bright", "probability", "binary", "distance"])
def test_lazy_movie_matches_memory(movie, mode):
    label = None
    if mode in ("binary", "distance"):
        movie, label = (movie > 0.4).astype(np.uint8), 1
    options = Options(label=label, by_frame=True)
    lazy = LazyMovie(movie)
    frames = analyze(lazy, mode, "V", options)
    assert lazy.reads == list(range(9))
    for a, b in zip(frames, analyze(movie, mode, "V", options), strict=True):
        assert a.frame == b.frame
        np.testing.assert_array_equal(a.pairs, b.pairs)
    level = 0 if mode == "distance" else (frames[0].low + frames[0].high) / 2
    np.testing.assert_array_equal(
        compute_barcode(lazy, frames, level, "union"),
        compute_barcode(movie, frames, level, "union"),
    )


def test_frames_at_once_keep_order_and_bound_reads(movie, monkeypatch):
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "8")
    lazy = LazyMovie(movie)
    active, peak, used = 0, 0, set()
    lock = threading.Lock()
    one = _analysis._analyze_one

    def counted(data, mode, construction, options, frame):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            used.add(options.threads)
        try:
            return one(data, mode, construction, options, frame)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(_analysis, "_analyze_one", counted)
    steps = iter_frames(lazy, "dark", "V", Options(by_frame=True))
    for i, result in enumerate(steps):
        assert result.frame == i
        assert len(lazy.reads) <= i + _analysis.PARALLEL_FRAMES
        np.testing.assert_array_equal(
            result.pairs, cripser.compute_ph(movie[i].astype(float), maxdim=1)
        )
        if i == 3:
            steps.close()
    assert active == 0 and 3 in lazy.reads and 8 not in lazy.reads
    assert 1 <= peak <= 4 and used == {2}


@pytest.mark.parametrize("threads", [1, 8])
@pytest.mark.parametrize("last", [0, 1, 5])
def test_stop_starts_no_further_frame(movie, threads, last):
    stop = threading.Event()

    class Stopping(LazyMovie):
        def __getitem__(self, key):
            if key == last:
                stop.set()
            return super().__getitem__(key)

    lazy = Stopping(movie)
    steps = _movie_worker(lazy, "dark", "V", Options(by_frame=True, threads=threads), stop)
    with pytest.raises(StopIteration) as done:
        while True:
            next(steps)
    assert done.value.value is None and lazy.reads == list(range(last + 1))


@pytest.mark.parametrize("threads", [1, 8])
def test_stop_during_a_read_discards_the_frame(movie, threads, monkeypatch):
    stop = threading.Event()

    class Stopping(LazyMovie):
        def __getitem__(self, key):
            stop.set()
            return super().__getitem__(key)

    monkeypatch.setattr(_analysis, "_analyze_one", lambda *args: pytest.fail("Computed a frame"))
    options = Options(by_frame=True, threads=threads)
    assert not list(iter_frames(Stopping(movie), "dark", "V", options, stop.is_set))


def test_error_in_one_frame_stops_the_others(movie):
    movie[2, 0, 0] = np.nan
    lazy = LazyMovie(movie)
    with pytest.raises(ValueError, match="NaN"):
        analyze(lazy, "dark", "V", Options(by_frame=True, threads=8))
    assert 8 not in lazy.reads


def test_frame_plan_respects_threads_and_memory(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 13)
    monkeypatch.delenv("CRIPSER_NUM_THREADS", raising=False)
    options = Options(by_frame=True)
    plane = (20, 512, 512)
    assert frame_plan(plane, options) == (6, 2)
    assert frame_plan((2, 512, 512), options) == (2, 6)
    assert frame_plan((20, 256, 256, 256), options) == (2, 6)
    assert frame_plan((20, 512, 512, 512), options) == (1, 12)
    assert frame_plan((20, 64, 64, 64), options) == (8, 1)
    assert frame_plan((20, 96, 96, 96), options) == (4, 3)
    assert frame_plan(plane, Options(by_frame=True, representatives=True)) == (1, 12)
    # A 2D frame takes two threads in any case.
    assert frame_plan(plane, Options(by_frame=True, threads=4)) == (2, 2)
    assert frame_plan(plane, Options(by_frame=True, threads=3)) == (1, 3)
    assert frame_plan((20, 64, 64, 64), Options(by_frame=True, threads=4)) == (4, 1)
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "8")
    assert frame_plan(plane, options) == (4, 2)
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "1")
    assert frame_plan(plane, options) == (1, 0)
    monkeypatch.setenv("CRIPSER_NUM_THREADS", "auto")
    assert frame_plan(plane, options) == (1, 0)


def test_public_functions(tmp_path):
    maps = napari_cripser.load_sample("same-dice")
    result = napari_cripser.analyze(maps["Long-lived hole"], "probability", "T")
    assert isinstance(result, napari_cripser.Result)
    assert result.betti(0.5).tolist() == [1, 1] and result.betti(-1).tolist() == [0, 0]
    path = tmp_path / "all.csv"
    napari_cripser.export_csv(path, result)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1 + len(result.pairs)
    volumes = napari_cripser.load_sample("cavities")["Changing cavities"]
    frames = napari_cripser.analyze(volumes, by_frame=True, threads=2)
    assert [int(r.betti(2)[2]) for r in frames] == [0, 1, 2, 1, 0]
    napari_cripser.export_csv(path, frames)
    count = sum(len(r.pairs) for r in frames)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1 + count
    # Every frame has a list of cycles, also without the label.
    movie = np.zeros((2, 5, 5), dtype=np.uint8)
    movie[1, 1:4, 1:4] = 1
    frames = napari_cripser.analyze(movie, "binary", label=1, cycles=True, by_frame=True)
    assert [len(r.cycles) for r in frames] == [len(r.pairs) for r in frames] == [0, 1]
    label = np.zeros((3, 3), dtype=np.uint8)
    label[1, ::2] = 1
    assert napari_cripser.analyze(label, "distance", label=1, spacing=(1, 2)).betti(0)[0] == 2
    for spacing in ((1, 0), (1, -1), (1,), (1, 1, 1), (1, np.nan)):
        with pytest.raises(ValueError, match="spacing"):
            napari_cripser.analyze(label, "distance", label=1, spacing=spacing)
    with pytest.raises(ValueError, match="Unknown sample"):
        napari_cripser.load_sample("brain")
    manifest = PluginManifest.from_distribution("napari-cripser")
    for sample in manifest.contributions.sample_data:
        assert all(
            isinstance(a, np.ndarray) for a in napari_cripser.load_sample(sample.key).values()
        )


@pytest.mark.parametrize("page", ["README.md", "docs/real-image.md"])
def test_documented_scripts_run(page, tmp_path, monkeypatch, capsys):
    text = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
    scripts = re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)
    assert scripts
    monkeypatch.chdir(tmp_path)
    for script in scripts:
        exec(compile(script, page, "exec"), {})
    if page == "docs/real-image.md":
        assert "(81, 30)" in capsys.readouterr().out

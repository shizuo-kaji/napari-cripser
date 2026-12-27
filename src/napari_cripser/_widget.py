"""Interactive CubicalRipser Explorer dock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from math import prod
from threading import Event
from weakref import WeakKeyDictionary

import numpy as np
from napari.layers import Image, Labels, Shapes
from napari.qt.threading import create_worker
from qtpy.QtCore import QEvent, QSignalBlocker, QTimer
from qtpy.QtWidgets import QFileDialog

from ._analysis import (
    PARALLEL_FRAMES,
    PH_BYTES,
    Groups,
    Options,
    analyze,
    block_size,
    combine_frames,
    export_statistics,
    export_tables,
    frame_plan,
    is_lazy,
    iter_frames,
    original_level,
    shared_threads,
    validate_spacing,
)
from ._compare import finite_points
from ._controls import LEVEL_STEPS, LONGEST_PAIRS, ExplorerUI, _number, _position
from ._geometry import Region
from ._layers import (
    Overlays,
    _geometry,
    center_on,
    check_source,
    current_section,
    move_to,
    set_visible,
)


def _movie_worker(data, mode, construction, options, stop):
    """Return None after a stop, once the frames in progress have finished.

    Quitting the napari worker instead would leave these frames running.
    """
    frames = []
    with closing(iter_frames(data, mode, construction, options, stop.is_set)) as results:
        for frame in results:
            frames.append(frame)
            yield len(frames)
    return None if stop.is_set() else combine_frames(frames)


@dataclass(frozen=True)
class View:
    """Display settings to restore when the same input is computed again."""

    dimension: int
    minimum: float
    level: float
    on_plane: bool


class Explorer(ExplorerUI):
    """Link full-array or frame-wise persistence to the viewer and diagram."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.overlays = Overlays(self.viewer)
        self.image = self.result = self.worker = None
        self.groups = self.group = self.row = None
        self._accept_result = False
        self._movie_length = 0
        self._stop = Event()
        # Settings by layer, then by filtration mode and time axis.
        self._views = WeakKeyDictionary()
        self._view_key = None
        self._marked_rows = self._map_key = None
        self._closed = False
        self._images = []
        self.frames = None
        self.region = self._roi = None
        self._regions = []
        self.section = ()
        self._cycle_key = None
        self._region_timer = QTimer(self, singleShot=True, interval=40)
        self._region_timer.timeout.connect(self._filter)
        self._timer = QTimer(self, singleShot=True, interval=25)
        self._timer.timeout.connect(self._refresh_plane)
        self._build()
        self.summary.run.clicked.connect(self._note_history)
        self._listen(True)
        self._update_images()
        self._update_regions()

    def _listen(self, enabled):
        layers = self.viewer.layers.events
        dims = self.viewer.dims.events
        for emitter in (layers.inserted, layers.removed, layers.renamed):
            if enabled:
                emitter.connect(self._update_images)
            else:
                emitter.disconnect(self._update_images)
        for emitter in (dims.point, dims.order, dims.ndisplay):
            if enabled:
                emitter.connect(self._plane_changed)
            else:
                emitter.disconnect(self._plane_changed)

    def _watch_image(self, enabled):
        if self.image is None:
            return
        events = self.image.events
        for event in (
            events.scale,
            events.translate,
            events.rotate,
            events.shear,
            events.affine,
            events.units,
        ):
            if enabled:
                event.connect(self._invalidate)
            else:
                event.disconnect(self._invalidate)
        callbacks = [(events.data, self._data_changed)]
        if isinstance(self.image, Labels):
            callbacks += [
                (events.selected_label, self._label_changed),
                (events.paint, self._data_changed),
                (events.labels_update, self._data_changed),
                (events.set_data, self._check_label_history),
            ]
        for event, callback in callbacks:
            if enabled:
                event.connect(callback)
            else:
                event.disconnect(callback)

    def _data_changed(self, event=None):
        self.summary.reset()
        resized = self.image.ndim != self._rank
        if resized:
            self._update_scope()
        self._invalidate()
        if resized:
            self._update_regions()

    @staticmethod
    def _history_position(layer):
        # napari 0.10.1 refreshes a Labels layer on undo/redo without emitting
        # a paint event. Only compare history lengths, never copy layer data.
        return tuple(len(getattr(layer, key, ())) for key in ("_undo_history", "_redo_history"))

    def _note_history(self):
        # A finished brush stroke enters the history without another event.
        self._history = self._history_position(self.image)

    def _check_label_history(self, event=None):
        # A normal change of slice also emits set_data and preserves the history.
        if self._history_position(self.image) != self._history:
            self._note_history()
            self._data_changed()

    def _label_changed(self, event=None):
        self.label_id.setText(str(self.image.selected_label))

    def _update_regions(self, event=None):
        if event is not None and event.source is self.image:
            # The input can have new axes, for which _data_changed discards the result.
            return
        self._regions = [
            s
            for s in self.viewer.layers
            if self.image is not None
            and s is not self.image
            and s.ndim <= self.image.ndim
            and (isinstance(s, Shapes) or (isinstance(s, Labels) and self._is_mask(s)))
        ]
        self._watch_masks(True)
        with QSignalBlocker(self.roi):
            self.roi.clear()
            self.roi.addItems(["All locations", *(f"ROI · {s.name}" for s in self._regions)])
            if self.region in self._regions:
                self.roi.setCurrentIndex(1 + self._regions.index(self.region))
        if self.region is not None and self.region not in self._regions:
            self._choose_region()

    @staticmethod
    def _is_mask(layer):
        """A region is read at single pixels, which a lazy array may not support."""
        return not layer.multiscale and not is_lazy(layer.data)

    def _watch_masks(self, enabled):
        """New data can make any Labels layer suitable or unsuitable as a region."""
        for layer in self.viewer.layers:
            if isinstance(layer, Labels):
                # A repeated connection has no effect.
                if enabled:
                    layer.events.data.connect(self._update_regions)
                else:
                    layer.events.data.disconnect(self._update_regions)

    def _watch_region(self, enabled):
        if self.region is None:
            return
        e = self.region.events
        self._region_state = self._state_of(self.region)
        callbacks = [
            (event, self._region_changed)
            for event in (e.data, e.scale, e.translate, e.rotate, e.shear, e.affine)
        ]
        callbacks.append((e.set_data, self._check_region))
        if isinstance(self.region, Labels):
            callbacks += [
                (e.paint, self._region_changed),
                (e.labels_update, self._region_changed),
            ]
        for event, callback in callbacks:
            if enabled:
                event.connect(callback)
            else:
                event.disconnect(callback)

    @classmethod
    def _state_of(cls, region):
        """An undone edit and a new type of a shape have no event of their own."""
        return cls._history_position(region), tuple(getattr(region, "shape_type", ()))

    def _check_region(self, event=None):
        if self._state_of(self.region) != self._region_state:
            self._region_changed()

    def _region_changed(self, event=None):
        if self.region is not None:
            self._region_state = self._state_of(self.region)
            self._roi = None
            self._region_timer.start()

    def _choose_region(self):
        self._watch_region(False)
        self._region_timer.stop()
        index = self.roi.currentIndex()
        self.region = self._regions[index - 1] if index > 0 else None
        self._roi = None
        self._watch_region(True)
        self._filter()

    def _draw_roi(self):
        # Keep user drawings even after the dock is closed.
        layer = self.viewer.add_shapes(
            ndim=self.image.ndim,
            name="PH regions",
            edge_color="#ec7bcb",
            face_color="transparent",
            edge_width=1,
            **_geometry(self.image),
        )
        self.roi.setCurrentIndex(1 + self._regions.index(layer))
        self.viewer.layers.selection.active = layer
        layer.mode = "add_rectangle"

    def _update_images(self, event=None):
        if event is not None:
            if event.type == "removed" and isinstance(event.value, Labels):
                event.value.events.data.disconnect(self._update_regions)
            if event.type == "renamed" or isinstance(
                getattr(event, "value", None), (Shapes, Labels)
            ):
                self._update_regions()
            if event.type in ("inserted", "removed") and (
                not isinstance(event.value, (Image, Labels))
                or event.value.metadata.get("cripser_mask")
            ):
                return
        images = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, (Image, Labels)) and not layer.metadata.get("cripser_mask")
        ]
        preferred = self.image
        if event is not None and event.type == "inserted" and event.value in images:
            preferred = event.value
        if preferred not in images:
            active = self.viewer.layers.selection.active
            preferred = (
                active
                if active in images
                else next(
                    (i for i in reversed(images) if i.visible),
                    images[-1] if images else None,
                )
            )
        self._images = images
        # Only offer the example prominently before another image is opened.
        self._show_actions()
        with QSignalBlocker(self.sources):
            self.sources.clear()
            self.sources.addItems([layer.name for layer in images] or ["Open an image"])
            self.sources.setCurrentIndex(images.index(preferred) if images else 0)
        if preferred != self.image or not images:
            self._choose_source()

    def _show_actions(self):
        others = any(self._sample_score(i) is None for i in self._images)
        self.demo.setVisible(not others)
        self.more.setVisible(others or self.result is not None)
        self.statistics_action.setEnabled(self.result is not None)

    def _choose_source(self):
        self._watch_image(False)
        self._watch_region(False)
        # Opt in separately for each input. The next volume may be much larger.
        with QSignalBlocker(self.representatives), QSignalBlocker(self.scaled):
            self.representatives.setChecked(False)
            self.scaled.setChecked(False)
        self.region = None
        self.image = self._images[self.sources.currentIndex()] if self._images else None
        self._update_regions()
        self._note_history()
        self._watch_image(True)
        sample = self._sample_score(self.image)
        if sample is not None:
            for layer in self._images:
                if self._sample_score(layer) is not None:
                    layer.visible = layer == self.image
        if self.image is not None and self.image.metadata.get("cripser_same_counts"):
            for layer in self._images:
                if layer.metadata.get("cripser_same_counts"):
                    set_visible(layer, layer == self.image)
        labels = isinstance(self.image, Labels)
        self.label_panel.setVisible(labels)
        self._update_scope()
        with QSignalBlocker(self.mode), QSignalBlocker(self.construction):
            self.mode.clear()
            if labels:
                self.mode.addItem("Binary label", "binary")
                self.mode.addItem("Signed distance", "distance")
                self.mode.setToolTip(
                    "Binary uses 0 inside the label. Signed distance is negative inside."
                )
                with QSignalBlocker(self.label_id):
                    self._label_changed()
            else:
                for title, mode in (
                    ("Dark first", "dark"),
                    ("Bright first", "bright"),
                    ("Probability", "probability"),
                ):
                    self.mode.addItem(title, mode)
                self.mode.setCurrentIndex(2 if sample is not None else 0)
                self.mode.setToolTip(
                    "Dark first uses f = I. Bright first uses f = −I. Probability uses f = 1 − p."
                )
            self.construction.setCurrentIndex(int(sample is not None or labels))
        self.scaled.setVisible(False)
        self._invalidate()

    def _update_scope(self):
        """Offer the time axis that fits the number of dimensions."""
        self._rank = rank = self.image.ndim if self.image is not None else 2
        with QSignalBlocker(self.scope):
            self.scope.clear()
            self.scope.setVisible(rank in (3, 4))
            self.scope.addItem("Full 4D" if rank == 4 else "Full volume", False)
            if rank in (3, 4):
                self.scope.addItem("Time · axis 0", True)
                if rank == 4 or self.image.metadata.get("cripser_time"):
                    self.scope.setCurrentIndex(1)

    @staticmethod
    def _sample_score(layer):
        return layer.metadata.get("napari_cripser", {}).get("dice") if layer is not None else None

    def _demo(self):
        example = next(
            (layer for layer in reversed(self._images) if self._sample_score(layer) is not None),
            None,
        )
        if example is None:
            self.viewer.open_sample("napari-cripser", "same-dice")
        else:
            self.sources.setCurrentIndex(self._images.index(example))
        self._run()

    def _mode_changed(self):
        self.scaled.setVisible(self.mode.currentData() == "distance")
        if self.mode.currentData() == "probability":
            with QSignalBlocker(self.construction):
                self.construction.setCurrentIndex(1)
        self._invalidate()

    def _options(self):
        label = None
        spacing = None
        by_frame = bool(self.scope.currentData())
        if isinstance(self.image, Labels):
            try:
                label = int(self.label_id.text())
            except ValueError as exc:
                raise ValueError("Enter a label ID.") from exc
            if self.mode.currentData() == "distance" and self.scaled.isChecked():
                spacing = tuple(abs(float(v)) for v in self.image.scale[int(by_frame) :])
                validate_spacing(spacing, len(spacing))
        if by_frame:
            frame = dict(current_section(self.viewer, self.image) or ()).get(0, -1)
            if not 0 <= frame < self.image.data.shape[0]:
                raise ValueError("Move to a frame on the axis 0 slider in an axis-aligned view.")
        return Options(label, spacing, self.representatives.isChecked(), by_frame)

    def _invalidate(self, event=None):
        self._accept_result = False
        self._stop.set()
        self._remember_view()
        self._timer.stop()
        self._region_timer.stop()
        self.result = self.groups = self.group = self.row = self.frames = None
        self.diagram.groups = None
        self.filtered = self._cycle_key = None
        self.timeline.set_dimension((), 0)
        self.timeline.set_reference((), 0)
        self.barcode.reset()
        self.betti.clear()
        self.interval.clear()
        with QSignalBlocker(self.candidates), QSignalBlocker(self.cycle_choices):
            self.model.reset(None, ())
            self.cycle_model.reset(None, ())
        self.results.hide()
        self.movie.hide()
        self._marked_rows = self._map_key = self._roi = self._filters = None
        self.marked_info.hide()
        self.map_panel.hide()
        self.overlays.clear()
        self.compare.release()
        self.summary.setVisible(isinstance(self.image, Labels))
        self.summary.configure(self._label_source())
        if self.image is not None:
            rank = self.image.ndim - int(self._by_frame)
            self.construction.setItemText(0, f"V · {2 * rank} neighbors")
            self.construction.setItemText(1, f"T · {3**rank - 1} neighbors")
        self._show_actions()
        self._ready()

    @property
    def _by_frame(self):
        return bool(self.scope.currentData())

    def _label_source(self):
        """The input of the table of all labels, or None for an unsupported layer."""
        if not isinstance(self.image, Labels):
            return None
        try:
            check_source(self.image, self._by_frame)
        except (TypeError, ValueError):
            return None
        return self.image.data, "VT"[self.construction.currentIndex()], self._by_frame

    def _remember_view(self):
        if self.result is not None and self._view_key is not None:
            layer, key = self._view_key
            self._views.setdefault(layer, {})[key] = View(
                self.dimension.currentIndex(),
                self.min_life,
                self.level,
                self.on_plane.isChecked(),
            )
        self._view_key = None

    def _ready(self):
        self.compute.setEnabled(False)
        # One computation at a time bounds the memory and the reads of a lazy source.
        running, bars, labels = (
            owner.worker is not None for owner in (self, self.barcode, self.summary)
        )
        self.demo.setEnabled(not (running or bars or labels))
        self.demo_action.setEnabled(self.demo.isEnabled())
        self.barcode.block(running or labels)
        self.summary.block(running or bars)
        if bars or labels:
            task = "zigzag computation" if bars else "label count"
            self.info.setText(f"Waiting for the {task} to finish.")
            return
        self.stop_movie.setVisible(bool(self._movie_length and self._accept_result))
        self.compute.setText("Computing…" if self.worker is not None else "Compute PH")
        if self.worker is not None:
            if self._movie_length:
                self.info.setText(
                    "Computing independent frames…"
                    if self._accept_result
                    else "Stopping after the frames in progress…"
                )
            else:
                self.info.setText(
                    "Computing the full image…"
                    if self._accept_result
                    else "Input changed. Waiting for the previous run to finish."
                )
        elif self.image is None:
            self.info.setText("Open an image, choose Labels, or try the sample.")
        else:
            try:
                check_source(self.image, self._by_frame)
                opts = self._options()
            except (TypeError, ValueError) as exc:
                self.info.setText(str(exc))
                return
            data = self.image.data
            size = " × ".join(map(str, data.shape))
            voxels = prod(data.shape)
            if opts.by_frame:
                size += f" · {data.shape[0]} frames"
            elif len(data.shape) >= 3:
                size += f" · full {len(data.shape)}D"
            if is_lazy(data):
                size += " · read one frame at a time" if opts.by_frame else " · read on Compute"
            score = self._sample_score(self.image)
            if score is not None:
                size += f" · Dice {score:.4f} at p ≥ 0.5"
            # The distance fields of all frames are kept as float64.
            need = 8 * voxels if self.mode.currentData() == "distance" else 0
            if opts.by_frame:
                voxels = voxels // data.shape[0] * frame_plan(data.shape, opts)[0]
            need += PH_BYTES * voxels
            if need >= 192 * 2**20:
                size += f" · needs about {need / 2**20:,.0f} MiB"
            if opts.representatives:
                size += " · Cycles need extra memory. Start small."
            self.info.setText(size)
            self.compute.setEnabled(True)

    def _run(self):
        # The viewer can change between a slider event and its deferred refresh.
        self._ready()
        if not self.compute.isEnabled():
            return
        options = self._options()
        self._invalidate()
        self._note_history()
        self._accept_result = True
        self._movie_length = self.image.data.shape[0] if options.by_frame else 0
        arguments = (
            self.image.data,
            self.mode.currentData(),
            "VT"[self.construction.currentIndex()],
            options,
        )
        if options.by_frame:
            self._stop = Event()
            self.worker = create_worker(
                _movie_worker, *arguments, self._stop, _ignore_errors=True
            )
        else:
            self.worker = create_worker(analyze, *arguments, _ignore_errors=True)
        if options.by_frame:
            self.worker.yielded.connect(self._progress)
        self.worker.returned.connect(self._receive)
        self.worker.errored.connect(self._error)
        self.worker.finished.connect(self._finished)
        self._ready()
        self.worker.start()

    def _progress(self, completed):
        if self._accept_result and self._movie_length:
            self.info.setText(f"Computed {completed:,} of {self._movie_length:,} frames…")

    def _error(self, error):
        if self._accept_result:
            self.info.setText(str(error))

    def _finished(self):
        self.worker = None
        self._movie_length = 0
        if self._closed:
            return
        error = self.info.text() if self._accept_result and self.result is None else None
        self._ready()
        if error:
            self.info.setText(error)

    def _receive(self, output):
        if not self._accept_result or self._closed or output is None:
            return
        if isinstance(output, tuple):
            self.frames = output
            self.result = output[0]
            with QSignalBlocker(self.frame):
                self.frame.setRange(0, len(output) - 1)
        else:
            self.result = output
        result = self.result
        with QSignalBlocker(self.dimension):
            self.dimension.clear()
            self.dimension.addItems(
                ["H₀ · Components", "H₁ · Loops", "H₂ · Voids", "H₃ · 3-cycles"][
                    : len(result.shape)
                ]
            )
        key = (result.mode, self.frames is not None)
        self._view_key = (self.image, key)
        level = 0.0 if result.mode == "distance" else (result.low + result.high) / 2
        view = self._views.get(self.image, {}).get(key) or View(1, 0.0, level, False)
        # After a change of the values the old threshold can be out of range.
        self.level = view.level if result.low <= view.level <= result.high else level
        with QSignalBlocker(self.dimension), QSignalBlocker(self.on_plane):
            self.dimension.setCurrentIndex(min(view.dimension, len(result.shape) - 1))
            self.on_plane.setChecked(view.on_plane)
        self.compare.add(self._run_name(), self.frames or (result,))
        self._show_actions()
        self._show_dimension(view.minimum)

    def _run_name(self):
        parts = [self.image.name, self.mode.currentText(), self.result.construction]
        if self.result.options.label is not None:
            parts.insert(1, f"ID {self.result.options.label}")
        if self.frames is not None:
            parts.append(f"{len(self.frames)} frames")
        return " · ".join(parts)

    def _dimension_changed(self):
        if self.result is not None:
            self._show_dimension()

    def _set_reference_counts(self):
        reference = self.compare.reference
        self.timeline.set_reference(
            reference.results if reference is not None and self.frames is not None else (),
            self.dimension.currentIndex(),
        )

    def _reference_changed(self):
        if self.result is not None:
            self._set_reference_counts()
            self._filter()

    def _show_dimension(self, minimum=0.0):
        frames = self.frames or (self.result,)
        dim = self.dimension.currentIndex()
        self.timeline.set_dimension(self.frames or (), dim)
        self._set_reference_counts()
        self._max_life = 0.0
        for result in frames:
            dims, b, d = result.pairs[:, :3].T
            self._max_life = max(
                self._max_life, np.max(d - b, where=(dims == dim) & np.isfinite(d), initial=0.0)
            )
        self.lifetime.setEnabled(bool(self._max_life > 0))
        self._show_minimum(minimum)
        self._refresh_plane(force=True)

    def _show_minimum(self, value):
        self.min_life = value
        self.minimum.setText(_number(value))
        with QSignalBlocker(self.lifetime):
            fraction = min(1, value / self._max_life) if self._max_life else 0
            self.lifetime.setValue(round(1000 * fraction))

    def _minimum_moved(self, value):
        self.min_life = self._max_life * (value / 1000)
        self.minimum.setText(_number(self.min_life))
        self._filter()

    def _minimum_edited(self):
        try:
            value = float(self.minimum.text())
            if not np.isfinite(value) or value < 0:
                raise ValueError
        except ValueError:
            self.minimum.setText(_number(self.min_life))
            return
        self._show_minimum(value)
        self._filter()

    def _plane_changed(self, event=None):
        if self.result is not None:
            self._timer.start()
        elif self.image is not None and self.scope.currentData() and self.worker is None:
            self._ready()

    def _jump_frame(self, frame):
        if self.frames is not None:
            coord = np.zeros(self.image.ndim)
            coord[0] = frame
            axis = self.viewer.dims.ndim - self.image.ndim
            self.viewer.dims.set_point(axis, float(self.image.data_to_world(coord)[0]))

    def _refresh_plane(self, force=False):
        if self.result is None:
            return
        section = current_section(self.viewer, self.image)
        self.section = section or ()
        if self.frames is not None:
            t = dict(self.section).get(0, -1)
            if not 0 <= t < len(self.frames):
                self.results.hide()
                self.movie.hide()
                self.overlays.clear()
                self._marked_rows = self._map_key = None
                self._ready()
                return
            if t != self.result.frame or self.movie.isHidden():
                if self.movie.isHidden():
                    self.barcode.locate_selected()
                self.result = self.frames[t]
                self.row = self._cycle_key = None
                force = True
            # A click can disable Compute before a transient axis change has
            # hidden the panel. Returning to the same frame must restore it.
            if self.worker is None and not self.compute.isEnabled():
                self._ready()
            with QSignalBlocker(self.frame):
                self.frame.setValue(t)
            self.movie.show()
        self.results.show()
        self.on_plane.setVisible(len(self.result.shape) >= 3)
        self.on_plane.setEnabled(len(self.section) > int(self.frames is not None))
        self.show_threshold.setEnabled(
            self.viewer.dims.ndisplay == 2
            and section is not None
            and len(section) == self.image.ndim - 2
        )
        self.draw_roi.setEnabled(self.show_threshold.isEnabled())
        if force or self.on_plane.isChecked():
            self._filter()
        else:
            if self.group is not None:
                self._pick(self.group, preserve=True)
            self._update_mask()

    def _filter(self):
        if self.result is None or self.results.isHidden():
            return
        self.roi_info.setVisible(self.region is not None)
        if self.region is not None:
            # A hidden layer does not even announce that its data was set.
            self._check_region()
            if self._roi is None:
                self._roi = Region.from_layer(self.image, self.region)
            n = len(self._roi.areas)
            text = f"{n} shape{'s' if n != 1 else ''} · projected through slices"
            if isinstance(self.region, Labels):
                text = "Nonzero pixels of this Labels layer"
                if self.region.ndim < self.image.ndim:
                    text += " · projected through slices"
            elif not n:
                text = "Draw a rectangle, an ellipse or a polygon in this Shapes layer."
            self.roi_info.setText(text)
        filters = (
            self.dimension.currentIndex(),
            self.min_life,
            self.section if self.on_plane.isChecked() else (),
            self._roi,
        )
        rows = self.result.select(*filters)
        self._filters = filters
        self.filtered = rows
        self.groups = Groups.collect(self.result, rows)
        reference = self.compare.at(self.result.frame)
        others = None
        if reference is None:
            self.diagram.plot_groups(self.groups, self.result.low, self.result.high)
            self.compare.set_points(None, None)
        else:
            if reference.shape == self.result.shape:
                # An image used for all frames has no time coordinate of its own.
                placed = replace(reference, frame=self.result.frame)
                reference_rows = placed.select(*filters)
            else:
                reference_rows = reference.select(*filters[:2])
            others = Groups.collect(reference, reference_rows)
            self.diagram.plot_groups(
                self.groups,
                self.result.low,
                self.result.high,
                others.points,
                (reference.low, reference.high),
            )
            self.compare.set_points(
                finite_points(self.result, rows), finite_points(reference, reference_rows)
            )
        self.curve.set_groups(self._level_at(np.arange(LEVEL_STEPS + 1)), self.groups, others)
        self.peak.setText(f"max {max(self.curve.counts):,}")
        self.save.setEnabled(bool(len(rows)))
        if len(rows):
            match = np.flatnonzero(self.groups.rows == self.row) if self.row is not None else []
            if len(match):
                group = np.searchsorted(self.groups.starts, match[0], side="right") - 1
            else:
                b, d = self.groups.points.T
                group = np.argmax(np.where(np.isfinite(d), d - b, -1))
            self._pick(int(group), preserve=True)
        else:
            self.row = self.group = None
            self.interval.clear()
            with QSignalBlocker(self.candidates):
                self.model.reset(None, ())
            self.details.hide()
            self.overlays.mark(self.image, self.result, None)
            self.overlays.hide_cycle()
        self._set_level(self.level)
        self._mark_all()

    def _pick(self, group, preserve=False):
        self.group = group
        members = self.result.nearest_first(self.groups.members(group), self.section)
        with QSignalBlocker(self.candidates):
            self.model.reset(self.result, members)
            index = 0
            if preserve and self.row is not None:
                match = np.flatnonzero(members == self.row)
                if len(match):
                    index = int(match[0])
            self.candidates.setCurrentIndex(index)
        self.details.show()
        self._choose_row()
        if not preserve:
            self._highlight()

    def _step(self, step):
        index = (self.candidates.currentIndex() + step) % len(self.model.rows)
        self.candidates.setCurrentIndex(index)

    @property
    def _pair(self):
        return self.result.pairs[self.row]

    def _choose_row(self):
        index = self.candidates.currentIndex()
        if self.result is None or index < 0:
            return
        selected = int(self.model.rows[index])
        if selected != self.row or self.overlays.markers not in self.viewer.layers:
            self.overlays.mark(self.image, self.result, selected)
        self.row = selected
        self.cycle_panel.setVisible(self.result.cycles is not None)
        if self.result.cycles is not None:
            key = (self.result.frame, *self._pair[:3])
            if key != self._cycle_key:
                self._cycle_key = key
                # Tied cycles belong to the whole interval, even under an ROI.
                rows = self.result.cycle_rows(self.row)
                with QSignalBlocker(self.cycle_choices), QSignalBlocker(self.show_cycle):
                    self.cycle_model.reset(self.result, rows)
                    self.cycle_choices.setCurrentIndex(0)
                    self.show_cycle.setChecked(len(rows) == 1)
        self._display_cycle()

    @property
    def _endpoints(self):
        return (
            self.result.in_layer(self.result.creators[self.row]),
            self.result.in_layer(self.result.destroyers[self.row]),
        )

    def _spatial(self, section):
        return tuple((i, j) for i, j in section if self.frames is None or i != 0)

    def _jump(self, which):
        move_to(self.viewer, self.image, self._endpoints[which])

    def _cycle_row(self):
        return self.cycle_model.rows[self.cycle_choices.currentIndex()]

    def _locate_cycle(self):
        first = self.result.cycles[self._cycle_row()][0]
        # A T vertex can be at the high edge of the last pixel.
        anchor = np.minimum(first[: len(self.result.shape)], np.asarray(self.result.shape) - 1)
        move_to(self.viewer, self.image, self.result.in_layer(anchor))

    def _display_cycle(self):
        if self.result is None or self.row is None:
            return
        has_cycles = self.result.cycles is not None
        tied = has_cycles and len(self.cycle_model.rows) > 1
        show = has_cycles and self.show_cycle.isChecked()
        independent = show and tied
        spatial = self._spatial(self.section)
        if has_cycles:
            set_visible(self.overlays.markers, not independent)
        for widget in (self.candidates, self.previous, self.next):
            widget.setVisible(not independent and len(self.model.rows) > 1)
        for i, coords in enumerate(self._endpoints):
            valid = np.all(coords >= 0)
            label = _position(coords[int(self.frames is not None) :]) if valid else "No death"
            if spatial and valid:
                offsets = [int(coords[axis]) - pos for axis, pos in spatial]
                if any(offsets):
                    label += " (" + ", ".join(f"{d:+d}" for d in offsets) + ")"
            self.locations[i].setText("—" if independent else label)
            self.jump[i].setVisible(bool(spatial and not independent))
            self.jump[i].setEnabled(bool(valid))
            self.at_value[i].setEnabled(bool(np.isfinite(self._pair[i + 1])))
        if not has_cycles:
            return
        self.cycle_choices.setEnabled(show)
        self.cycle_go.setVisible(bool(spatial))
        self.cycle_go.setEnabled(show)
        notes = []
        if tied:
            notes.append(
                "Tied interval. Cycles can belong to different endpoints, even outside the ROI."
            )
        if show and current_section(self.viewer, self.image) is None:
            self.overlays.hide_cycle()
            notes.append("Use an axis-aligned view to see the cycle.")
        elif show:
            drawn = self.overlays.draw_cycle(
                self.image, self.result, self._cycle_row(), self.section
            )
            if not drawn:
                notes.append("No cycle cells on this slice. Use Go.")
        else:
            self.overlays.hide_cycle()
        self.cycle_info.setText(" ".join(notes))
        self.cycle_info.setVisible(bool(notes))

    def _level_at(self, position):
        """The threshold at one or many positions of the slider."""
        lo, hi = self.result.low, self.result.high
        t = lo + (hi - lo) * (position / LEVEL_STEPS)
        return np.where(position < LEVEL_STEPS, t, hi)

    def _level_moved(self, value):
        if self.result is not None:
            self._set_level(float(self._level_at(value)))

    def _level_edited(self):
        if self.result is None:
            return
        try:
            t = float(self.level_edit.text())
        except ValueError:
            t = self.level
        self._set_level(t if np.isfinite(t) else self.level)

    def _set_level(self, t):
        lo, hi = self.result.low, self.result.high
        self.level = float(np.clip(t, lo, hi))
        with QSignalBlocker(self.threshold):
            self.threshold.setEnabled(hi != lo)
            self.threshold.setValue(
                round(LEVEL_STEPS * (self.level - lo) / (hi - lo)) if hi != lo else 0
            )
        self.curve.at(self.threshold.value())
        self.level_edit.setText(_number(self.level))
        self.level_edit.setToolTip(repr(self.level))
        self._update_level()

    def _update_level(self):
        if self.result is None:
            return
        mode = self.result.mode
        level = original_level(self.level, mode)
        name = {
            "probability": "p ≥",
            "dark": "I ≤",
            "bright": "I ≥",
            "binary": "Binary ≤",
            "distance": "Distance ≤",
        }[mode]
        self.scale_text.setText(f"{name} {_number(level)}")
        self.scale_text.setToolTip(f"Input threshold {level!r} · Filtration t = {self.level!r}")
        self._update_mask()
        self._highlight()
        if self.marked.currentIndex() == 2:
            self._mark_all()

    def _mark_all(self, choice=None):
        """Mark many endpoints at once, only when the set of pairs has changed."""
        if self.result is None or self.filtered is None:
            return
        self._show_map(self.marked.currentIndex() == 4)
        rows = self.filtered[:0]
        if self.marked.currentIndex() == 1:
            rows = self.filtered
        elif self.marked.currentIndex() == 2:
            birth, death = self.result.pairs[self.filtered, 1:3].T
            rows = self.filtered[(birth <= self.level) & (self.level < death)]
        elif self.marked.currentIndex() == 3:
            birth, death = self.result.pairs[self.filtered, 1:3].T
            rows = self.filtered[np.argsort(birth - death, kind="stable")[:LONGEST_PAIRS]]
        frame = self.result.frame
        if (
            self._marked_rows is not None
            and self._marked_rows[0] == frame
            and np.array_equal(self._marked_rows[1], rows)
        ):
            return
        self._marked_rows = (frame, rows)
        shown = self.overlays.mark_all(self.image, self.result, rows)
        self.marked_info.setText(f"Marking the {shown:,} longest of {len(rows):,} pairs.")
        self.marked_info.setVisible(shown < len(rows))

    def _show_map(self, enabled):
        """Map all frames of a movie together, which gives them one color scale."""
        self.map_panel.setVisible(enabled)
        if not enabled:
            set_visible(self.overlays.map, False)
            self._map_key = None
            return
        frames = self.frames or (self.result,)
        dim, minimum, section, roi = self._filters
        filters = dim, minimum, self._spatial(section), roi
        key = (*filters, self.block.value())
        if key == self._map_key:
            return
        self._map_key = key
        # The size does not depend on the filters, so that it stays the same with them.
        total = sum(np.count_nonzero(r.pairs[:, 0] == dim) for r in frames)
        block = block_size(self.result.shape, total // len(frames), len(frames), key[-1])

        def add(result):
            rows = self.filtered if result is self.result else result.select(*filters)
            return result.lifetime_map(dim, rows, block)

        with ThreadPoolExecutor(min(PARALLEL_FRAMES, shared_threads())) as pool:
            maps = list(pool.map(add, frames))
        blocks = (block,) * len(self.result.shape)
        sums = maps[0] if self.frames is None else np.stack(maps)
        self.overlays.show_map(self.image, sums, blocks if self.frames is None else (1, *blocks))
        size = f"{block} pixel{'s' if block != 1 else ''}"
        peak = sums.max()
        self.map_info.setText(
            f"{size} · largest sum {_number(peak)}" if peak > 0 else "No finite intervals"
        )

    def _mark_bar(self, endpoints):
        self.overlays.mark_bar(self.image, endpoints)

    def _show_label(self, row):
        """Select a label from the table and move the view to one of its pixels."""
        table = self.summary.table
        if table is None or self.image is None:
            return
        label = int(table.columns["label"][row])
        coords = table.points[row]
        self.image.selected_label = label
        self.label_id.setText(str(label))
        move_to(self.viewer, self.image, coords)
        center_on(self.viewer, self.image, coords)

    def _update_mask(self):
        try:
            self.overlays.show_mask(
                self.image,
                self.result,
                self.level,
                self.show_threshold.isChecked(),
            )
        except Exception as exc:
            # The plane of a lazy source is read again and can fail in any way.
            if not is_lazy(self.image.data):
                raise
            self.info.setText(f"The mask is hidden, since this plane cannot be read. {exc}")

    def _highlight(self):
        self.compare.show_counts(self.result, self.level)
        if self.frames is not None:
            count = self.timeline.at(self.level, self.result.frame)
            self.barcode.sync(
                self.image.data,
                self.frames,
                self.level,
                self.dimension.currentIndex(),
                self.result.frame,
            )
            label = f"β{self.dimension.currentIndex()} = {count:,}"
            if not len(self.result.pairs) and self.result.options.label is not None:
                label = "Label absent"
            self.betti.setText(label)
        alive = self.diagram.highlight(self.level, self.group)
        n, k = len(self.filtered), len(self.groups.points)
        self.stats.setText(
            f"{n:,} interval{'s' if n != 1 else ''} · "
            f"{k:,} point{'s' if k != 1 else ''} · {alive:,} alive"
        )
        if self.row is not None:
            b, d = self._pair[1:3]
            state = (
                "alive" if b <= self.level < d else "before birth" if self.level < b else "ended"
            )
            self.interval.setText(
                f"[{_number(b)}, {_number(d)})  ·  lifetime {_number(d - b)}  ·  {state}"
            )
            self.interval.setToolTip(f"Row {self.row} in the full persistence table")

    def _save_statistics(self):
        results = self.frames or (self.result,)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export statistics", "statistics.csv", "CSV files (*.csv)"
        )
        if path and self.result is not None:
            try:
                export_statistics(path, results)
                n = len(results) * len(self.result.shape)
                self.info.setText(f"Saved {n:,} rows of statistics.")
            except OSError as exc:
                self.info.setText(str(exc))

    def _save(self, all_frames=False):
        title = "Export all frames" if all_frames else "Export filtered intervals"
        path, _ = QFileDialog.getSaveFileName(self, title, "intervals.csv", "CSV files (*.csv)")
        if path and self.result is not None:
            try:
                if all_frames:
                    tables = [(r, range(len(r.pairs))) for r in self.frames]
                    export_tables(path, tables)
                    count = sum(len(rows) for _, rows in tables)
                else:
                    self.result.export(path, self.filtered)
                    count = len(self.filtered)
                self.info.setText(f"Saved {count:,} intervals.")
            except OSError as exc:
                self.info.setText(str(exc))

    def event(self, event):
        # napari removes a dock by detaching its child, without closing it.
        if event.type() == QEvent.ParentChange and self.parentWidget() is None:
            self._detach()
        return super().event(event)

    def _detach(self):
        if self._closed:
            return
        self._closed = True
        self._listen(False)
        self._watch_image(False)
        self._watch_region(False)
        self._watch_masks(False)
        self.region = None
        self._regions.clear()
        self._invalidate()
        self.image = None
        self._images.clear()
        self.summary.configure(None)
        self.compare.reset()

    def closeEvent(self, event):
        self._detach()
        super().closeEvent(event)

    def showEvent(self, event):
        if self._closed:
            self._closed = False
            self._listen(True)
            self._update_images()
        super().showEvent(event)

"""Interactive CubicalRipser Explorer dock."""

import numpy as np
from napari.layers import Image, Labels, Shapes
from napari.qt.threading import create_worker
from qtpy.QtCore import QEvent, QSignalBlocker, QTimer
from qtpy.QtWidgets import QFileDialog

from ._analysis import (
    Groups,
    Options,
    analyze,
    combine_frames,
    export_tables,
    iter_frames,
    original_level,
)
from ._controls import ExplorerUI, _number, _position
from ._geometry import Rectangles
from ._layers import (
    Overlays,
    _geometry,
    check_source,
    current_section,
    move_to,
    set_visible,
)


def _movie_worker(data, mode, construction, options):
    """napari checks for cancellation after each yield."""
    frames = []
    for frame in iter_frames(data, mode, construction, options):
        frames.append(frame)
        yield len(frames)
    return combine_frames(frames)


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
        self._closed = False
        self._images = []
        self.frames = None
        self.region = None
        self._regions = []
        self.section = ()
        self._cycle_key = None
        self._region_timer = QTimer(self, singleShot=True, interval=40)
        self._region_timer.timeout.connect(self._filter)
        self._timer = QTimer(self, singleShot=True, interval=25)
        self._timer.timeout.connect(self._refresh_plane)
        self._build()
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
            events.data,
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
        if isinstance(self.image, Labels):
            for event, callback in (
                (events.selected_label, self._label_changed),
                (events.paint, self._invalidate),
                (events.labels_update, self._invalidate),
                (events.set_data, self._check_label_history),
            ):
                if enabled:
                    event.connect(callback)
                else:
                    event.disconnect(callback)

    def _history_position(self):
        # napari 0.10.1 refreshes a Labels layer on undo/redo without emitting
        # a paint event. Only compare history lengths, never copy layer data.
        return tuple(
            len(getattr(self.image, key, ())) for key in ("_undo_history", "_redo_history")
        )

    def _check_label_history(self, event=None):
        # A normal change of slice also emits set_data and preserves the history.
        if self._accept_result and self._history_position() != self._history_at_run:
            self._invalidate()

    def _label_changed(self, event=None):
        self.label_id.setText(str(self.image.selected_label))

    def _update_regions(self):
        self._regions = [
            s
            for s in self.viewer.layers
            if isinstance(s, Shapes) and self.image is not None and s.ndim <= self.image.ndim
        ]
        with QSignalBlocker(self.roi):
            self.roi.clear()
            self.roi.addItems(["All locations", *(f"ROI · {s.name}" for s in self._regions)])
            if self.region in self._regions:
                self.roi.setCurrentIndex(1 + self._regions.index(self.region))
        if self.region is not None and self.region not in self._regions:
            self._choose_region()

    def _watch_region(self, enabled):
        if self.region is None:
            return
        e = self.region.events
        for event in (e.data, e.scale, e.translate, e.rotate, e.shear, e.affine):
            if enabled:
                event.connect(self._region_changed)
            else:
                event.disconnect(self._region_changed)

    def _region_changed(self, event=None):
        self._region_timer.start()

    def _choose_region(self):
        self._watch_region(False)
        self._region_timer.stop()
        index = self.roi.currentIndex()
        self.region = self._regions[index - 1] if index > 0 else None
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
            if event.type == "renamed" or isinstance(getattr(event, "value", None), Shapes):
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
        with QSignalBlocker(self.sources):
            self.sources.clear()
            self.sources.addItems([layer.name for layer in images] or ["Open an image"])
            self.sources.setCurrentIndex(images.index(preferred) if images else 0)
        if preferred != self.image or not images:
            self._choose_source()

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
        rank = self.image.ndim if self.image is not None else 2
        with QSignalBlocker(self.scope):
            self.scope.clear()
            self.scope.setVisible(rank in (3, 4))
            self.scope.addItem("Full 4D" if rank == 4 else "Full volume", False)
            if rank in (3, 4):
                self.scope.addItem("Time · axis 0", True)
                if rank == 4 or self.image.metadata.get("cripser_time"):
                    self.scope.setCurrentIndex(1)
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
                if not all(np.isfinite(s) and s > 0 for s in spacing):
                    raise ValueError("Choose positive, finite spacing.")
        if by_frame:
            frame = dict(current_section(self.viewer, self.image) or ()).get(0, -1)
            if not 0 <= frame < len(self.image.data):
                raise ValueError("Move to a frame on the axis 0 slider in an axis-aligned view.")
        return Options(label, spacing, self.representatives.isChecked(), by_frame)

    def _invalidate(self, event=None):
        self._accept_result = False
        if self.worker is not None and self._movie_length:
            self.worker.quit()
        self._timer.stop()
        self._region_timer.stop()
        self.result = self.groups = self.group = self.row = self.frames = None
        self.diagram.groups = None
        self.filtered = self._cycle_key = None
        self.timeline.set_dimension((), 0)
        self.barcode.reset()
        self.betti.clear()
        self.interval.clear()
        with QSignalBlocker(self.candidates), QSignalBlocker(self.cycle_choices):
            self.model.reset(None, ())
            self.cycle_model.reset(None, ())
        self.results.hide()
        self.movie.hide()
        self.overlays.clear()
        if self.image is not None:
            rank = self.image.ndim - int(bool(self.scope.currentData()))
            self.construction.setItemText(0, f"V · {2 * rank} neighbors")
            self.construction.setItemText(1, f"T · {3**rank - 1} neighbors")
        self._ready()

    def _ready(self):
        self.compute.setEnabled(False)
        self.demo.setEnabled(self.worker is None)
        if self.barcode.worker is not None:
            self.demo.setEnabled(False)
            self.info.setText("Waiting for the zigzag computation to finish.")
            return
        self.stop_movie.setVisible(bool(self._movie_length and self._accept_result))
        self.compute.setText("Computing…" if self.worker is not None else "Compute PH")
        if self.worker is not None:
            if self._movie_length:
                self.info.setText(
                    "Computing independent frames…"
                    if self._accept_result
                    else "Stopping after the current frame…"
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
                check_source(self.image)
                opts = self._options()
            except (TypeError, ValueError) as exc:
                self.info.setText(str(exc))
                return
            data = self.image.data
            size = " × ".join(map(str, data.shape))
            if opts.by_frame:
                size += f" · {len(data)} frames"
            elif data.ndim >= 3:
                size += f" · full {data.ndim}D"
            score = self._sample_score(self.image)
            if score is not None:
                size += f" · Dice {score:.4f} at p ≥ 0.5"
            if data.size * 8 >= 64 * 2**20:
                if self.mode.currentData() == "distance":
                    size += f" · {data.size * 8 / 2**20:.0f} MiB distance field + working memory"
                else:
                    count = data.size // len(data) if opts.by_frame else data.size
                    size += f" · {count * 8 / 2**20:.0f} MiB input copy + PH memory"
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
        self._history_at_run = self._history_position()
        self._accept_result = True
        self._movie_length = len(self.image.data) if options.by_frame else 0
        self.worker = create_worker(
            _movie_worker if options.by_frame else analyze,
            self.image.data,
            self.mode.currentData(),
            "VT"[self.construction.currentIndex()],
            options,
            _ignore_errors=True,
        )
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
            self.dimension.setCurrentIndex(1)
        with QSignalBlocker(self.on_plane):
            self.on_plane.setChecked(False)
        self.level = 0.0 if result.mode == "distance" else (result.low + result.high) / 2
        self._dimension_changed()

    def _dimension_changed(self):
        if self.result is None:
            return
        frames = self.frames or (self.result,)
        dim = self.dimension.currentIndex()
        self.timeline.set_dimension(self.frames or (), dim)
        self._max_life = 0.0
        for result in frames:
            dims, b, d = result.pairs[:, :3].T
            self._max_life = max(
                self._max_life, np.max(d - b, where=(dims == dim) & np.isfinite(d), initial=0.0)
            )
        self.min_life = 0.0
        self.minimum.setText("0")
        with QSignalBlocker(self.lifetime):
            self.lifetime.setValue(0)
        self.lifetime.setEnabled(bool(self._max_life > 0))
        self._refresh_plane(force=True)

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
        self.min_life = value
        with QSignalBlocker(self.lifetime):
            fraction = min(1, value / self._max_life) if self._max_life else 0
            self.lifetime.setValue(round(1000 * fraction))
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
                self._ready()
                return
            if t != self.result.frame or self.movie.isHidden():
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
        roi = None
        self.roi_info.setVisible(self.region is not None)
        if self.region is not None:
            roi = Rectangles.from_layer(self.image, self.region)
            n = len(roi.maps)
            self.roi_info.setText(
                f"{n} rectangle{'s' if n != 1 else ''} · projected through slices"
                if roi.maps
                else "Draw a rectangle in the selected Shapes layer."
            )
        rows = self.result.select(
            self.dimension.currentIndex(),
            self.min_life,
            self.section if self.on_plane.isChecked() else (),
            roi,
        )
        self.filtered = rows
        self.groups = Groups.collect(self.result, rows)
        self.diagram.plot_groups(self.groups, self.result.low, self.result.high)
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
        spatial = tuple((i, j) for i, j in self.section if self.frames is None or i != 0)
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

    def _level_moved(self, value):
        if self.result is not None:
            lo, hi = self.result.low, self.result.high
            t = lo + (hi - lo) * (value / 1000) if value < 1000 else hi
            self._set_level(t)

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
                round(1000 * (self.level - lo) / (hi - lo)) if hi != lo else 0
            )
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

    def _update_mask(self):
        self.overlays.show_mask(
            self.image,
            self.result,
            self.level,
            self.show_threshold.isChecked(),
        )

    def _highlight(self):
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
        self.region = None
        self._regions.clear()
        self._invalidate()
        self.image = None
        self._images.clear()

    def closeEvent(self, event):
        self._detach()
        super().closeEvent(event)

    def showEvent(self, event):
        if self._closed:
            self._closed = False
            self._listen(True)
            self._update_images()
        super().showEvent(event)

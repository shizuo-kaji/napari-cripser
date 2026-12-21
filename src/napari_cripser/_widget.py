"""Interactive CubicalRipser Explorer dock."""

import numpy as np
from napari.layers import Image
from napari.qt.threading import create_worker
from qtpy.QtCore import QAbstractListModel, QEvent, QSignalBlocker, QSize, Qt, QTimer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ._analysis import Groups, analyze, original_level
from ._diagram import Diagram
from ._layers import (
    BIRTH_COLOR,
    DEATH_COLOR,
    Overlays,
    check_source,
    current_plane,
    move_to,
)


def _number(x):
    return f"{x:.6g}" if np.isfinite(x) else "∞"


def _position(coords):
    return ", ".join(str(int(x)) for x in coords) if np.all(coords >= 0) else "—"


def _row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(6)
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def _selector():
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return combo


def _slider():
    slider = QSlider(Qt.Horizontal)
    slider.setRange(0, 1000)
    return slider


class _Candidates(QAbstractListModel):
    """Only format visible rows, even for a highly quantized image."""

    result = None
    rows = ()

    def reset(self, result, rows):
        self.beginResetModel()
        self.result = result
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and index.isValid():
            row = self.rows[index.row()]
            a = _position(self.result.creators[row])
            b = _position(self.result.destroyers[row])
            return f"{index.row() + 1}/{len(self.rows)}   ({a}) → ({b})"
        return None


class Explorer(QScrollArea):
    """Link one image and one full computation to a diagram and two overlays."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.overlays = Overlays(self.viewer)
        self.image = self.result = self.worker = None
        self.groups = self.group = self.row = None
        self._accept_result = False
        self._closed = False
        self._images = []
        self._timer = QTimer(self, singleShot=True, interval=25)
        self._timer.timeout.connect(self._refresh_plane)
        self._build()
        self._listen(True)
        self._update_images()

    def sizeHint(self):
        return QSize(350, 740)

    def _build(self):
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setMinimumWidth(302)
        content = QWidget()
        self.setWidget(content)
        panel = QVBoxLayout(content)
        panel.setContentsMargins(8, 8, 8, 8)
        panel.setSpacing(7)

        self.sources = _selector()
        self.sources.setAccessibleName("Input image")
        self.sources.currentIndexChanged.connect(self._choose_source)
        self.demo = QPushButton("Try Same Dice")
        self.demo.clicked.connect(self._demo)
        panel.addLayout(_row(self.sources, self.demo))
        self.mode = _selector()
        for name, key in (
            ("Dark first", "dark"),
            ("Bright first", "bright"),
            ("Probability", "probability"),
        ):
            self.mode.addItem(name, key)
        self.mode.setAccessibleName("Order of pixel values")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.construction = _selector()
        self.construction.addItems(["V · 4 / 6 neighbors", "T · 8 / 26 neighbors"])
        self.construction.setAccessibleName("Cubical construction")
        self.construction.currentIndexChanged.connect(self._invalidate)
        panel.addLayout(_row(self.mode, self.construction))
        self.mode.setToolTip(
            "Dark first uses f = I. Bright first uses f = −I. Probability uses f = 1 − p."
        )
        self.construction.setToolTip("V joins face neighbors. T also joins diagonal neighbors.")
        self.compute = QPushButton("Compute PH")
        self.compute.setStyleSheet(
            "QPushButton {background:#166d92; color:white; padding:6px; font-weight:bold;}"
            "QPushButton:hover {background:#2085ac;}"
            "QPushButton:disabled {background:#4d5c6e; color:#c0cad9;}"
        )
        self.compute.clicked.connect(self._run)
        panel.addWidget(self.compute)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.PlainText)
        panel.addWidget(self.info)

        self.results = QWidget()
        panel.addWidget(self.results)
        body = QVBoxLayout(self.results)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        self.dimension = _selector()
        self.dimension.setAccessibleName("Homology dimension")
        self.dimension.currentIndexChanged.connect(self._dimension_changed)
        self.on_plane = QCheckBox("Endpoint on slice")
        self.on_plane.setToolTip(
            "Keep pairs with either endpoint on this slice of the full volume."
        )
        self.on_plane.toggled.connect(self._filter)
        self.save = QPushButton("CSV")
        self.save.setToolTip("Export all filtered rows, including intervals not alive at t")
        self.save.clicked.connect(self._save)
        body.addLayout(_row(self.dimension, self.on_plane, self.save))

        self.lifetime = _slider()
        self.lifetime.setTracking(False)
        self.lifetime.setAccessibleName("Minimum lifetime")
        self.lifetime.valueChanged.connect(self._minimum_moved)
        self.minimum = QLineEdit("0")
        self.minimum.setFixedWidth(72)
        self.minimum.setAccessibleName("Exact minimum lifetime")
        self.minimum.editingFinished.connect(self._minimum_edited)
        body.addLayout(_row(QLabel("Min lifetime"), self.lifetime, self.minimum))

        self.diagram = Diagram()
        self.diagram.picked.connect(self._pick)
        body.addWidget(self.diagram, 1)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        body.addWidget(self.stats)

        self.threshold = _slider()
        self.threshold.setAccessibleName("Filtration threshold")
        self.threshold.valueChanged.connect(self._level_moved)
        self.level_edit = QLineEdit()
        self.level_edit.setFixedWidth(82)
        self.level_edit.setAccessibleName("Exact filtration threshold")
        self.level_edit.editingFinished.connect(self._level_edited)
        body.addLayout(_row(QLabel("f ≤ t"), self.threshold, self.level_edit))
        self.show_threshold = QCheckBox("Mask")
        self.show_threshold.setChecked(True)
        self.show_threshold.toggled.connect(self._update_level)
        self.scale_text = QLabel()
        body.addLayout(_row(self.show_threshold, self.scale_text))

        self.details = QWidget()
        body.addWidget(self.details)
        detail = QVBoxLayout(self.details)
        detail.setContentsMargins(0, 3, 0, 0)
        self.interval = QLabel()
        self.interval.setWordWrap(True)
        detail.addWidget(self.interval)
        self.candidates = _selector()
        self.candidates.setAccessibleName("Intervals at this point")
        self.candidates.setToolTip("Choose a pair of endpoints at the selected diagram point")
        self.model = _Candidates(self)
        self.candidates.setModel(self.model)
        self.candidates.currentIndexChanged.connect(self._choose_row)
        self.previous = QPushButton("‹")
        self.next = QPushButton("›")
        for button, step in ((self.previous, -1), (self.next, 1)):
            button.setFixedWidth(30)
            button.setAccessibleName("Previous pair" if step < 0 else "Next pair")
            button.clicked.connect(lambda checked, s=step: self._step(s))
        detail.addLayout(_row(self.previous, self.candidates, self.next))

        endpoints = QGridLayout()
        self.locations, self.jump, self.at_value = [], [], []
        for i, (name, symbol, color) in enumerate(
            (("Birth", "●", BIRTH_COLOR), ("Death", "■", DEATH_COLOR))
        ):
            endpoints.addWidget(QLabel(f'<font color="{color}">{symbol}</font> {name}'), i, 0)
            label = QLabel()
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.locations.append(label)
            endpoints.addWidget(label, i, 1)
            jump = QPushButton("Go")
            jump.setToolTip(f"Go to the {name.lower()} slice")
            jump.clicked.connect(lambda checked, j=i: self._jump(j))
            self.jump.append(jump)
            endpoints.addWidget(jump, i, 2)
            button = QPushButton("Set t")
            button.setToolTip(f"Set t to the exact {name.lower()} value")
            button.clicked.connect(lambda checked, j=i: self._set_level(self._pair[j + 1]))
            self.at_value.append(button)
            endpoints.addWidget(button, i, 3)
        endpoints.setColumnStretch(1, 1)
        detail.addLayout(endpoints)
        note = QLabel("Endpoints can depend on ties. They do not trace the whole cycle.")
        note.setWordWrap(True)
        detail.addWidget(note)
        self.results.hide()
        panel.addStretch()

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

    def _update_images(self, event=None):
        if (
            event is not None
            and event.type in ("inserted", "removed")
            and (not isinstance(event.value, Image) or event.value.metadata.get("cripser_mask"))
        ):
            return
        images = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Image) and not layer.metadata.get("cripser_mask")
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
        self.image = self._images[self.sources.currentIndex()] if self._images else None
        self._watch_image(True)
        sample = self._sample_score(self.image)
        if sample is not None:
            for layer in self._images:
                if self._sample_score(layer) is not None:
                    layer.visible = layer == self.image
        with QSignalBlocker(self.mode), QSignalBlocker(self.construction):
            self.mode.setCurrentIndex(2 if sample is not None else 0)
            self.construction.setCurrentIndex(1 if sample is not None else 0)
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
        if self.mode.currentData() == "probability":
            with QSignalBlocker(self.construction):
                self.construction.setCurrentIndex(1)
        self._invalidate()

    def _invalidate(self, event=None):
        self._accept_result = False
        self._timer.stop()
        self.result = self.groups = self.group = self.row = None
        self.diagram.groups = None
        self.filtered = None
        with QSignalBlocker(self.candidates):
            self.model.reset(None, ())
        self.results.hide()
        self.overlays.clear()
        self._ready()

    def _ready(self):
        self.compute.setEnabled(False)
        self.demo.setEnabled(self.worker is None)
        self.compute.setText("Computing…" if self.worker is not None else "Compute PH")
        if self.worker is not None:
            self.info.setText(
                "Computing the full image…"
                if self._accept_result
                else "Input changed. Waiting for the previous run to finish."
            )
        elif self.image is None:
            self.info.setText("Open a grayscale image or try the three probability maps.")
        else:
            try:
                check_source(self.image)
            except (TypeError, ValueError) as exc:
                self.info.setText(str(exc))
                return
            data = self.image.data
            size = " × ".join(map(str, data.shape))
            if data.ndim == 3:
                size += " · full volume"
            score = self._sample_score(self.image)
            if score is not None:
                size += f" · Dice {score:.4f} at p ≥ 0.5"
            if data.size * 8 >= 64 * 2**20:
                size += f" · {data.size * 8 / 2**20:.0f} MiB input copy + PH memory"
            self.info.setText(size)
            self.compute.setEnabled(True)

    def _run(self):
        if self.worker is not None or not self.compute.isEnabled():
            return
        self._invalidate()
        self._accept_result = True
        self.worker = create_worker(
            analyze,
            self.image.data,
            self.mode.currentData(),
            "VT"[self.construction.currentIndex()],
            _ignore_errors=True,
        )
        self.worker.returned.connect(self._receive)
        self.worker.errored.connect(self._error)
        self.worker.finished.connect(self._finished)
        self._ready()
        self.worker.start()

    def _error(self, error):
        if self._accept_result:
            self.info.setText(str(error))

    def _finished(self):
        self.worker = None
        if self._closed:
            return
        error = self.info.text() if self._accept_result and self.result is None else None
        self._ready()
        if error:
            self.info.setText(error)

    def _receive(self, result):
        if not self._accept_result or self._closed:
            return
        self.result = result
        with QSignalBlocker(self.dimension):
            self.dimension.clear()
            self.dimension.addItems(
                ["H₀ · Components", "H₁ · Loops", "H₂ · Voids"][: len(result.shape)]
            )
            self.dimension.setCurrentIndex(1)
        with QSignalBlocker(self.on_plane):
            self.on_plane.setChecked(False)
        self.level = (result.low + result.high) / 2
        if result.mode == "probability":
            self.level = np.clip(0.5, result.low, result.high)
        self.results.show()
        self._dimension_changed()

    def _dimension_changed(self):
        if self.result is None:
            return
        dim, b, d = self.result.pairs[:, :3].T
        self._max_life = np.max(
            d - b, where=(dim == self.dimension.currentIndex()) & np.isfinite(d), initial=0.0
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

    def _refresh_plane(self, force=False):
        if self.result is None:
            return
        self.plane = current_plane(self.viewer, self.image)
        self.on_plane.setVisible(self.image.ndim == 3)
        self.on_plane.setEnabled(self.plane is not None)
        self.show_threshold.setEnabled(
            self.viewer.dims.ndisplay == 2 and (self.image.ndim == 2 or self.plane is not None)
        )
        if force or self.on_plane.isChecked():
            self._filter()
        else:
            # Scrolling the image must preserve the diagram zoom and selection.
            if self.group is not None:
                self._pick(self.group, preserve=True)
            self._update_mask()

    def _filter(self):
        if self.result is None:
            return
        rows = self.result.select(
            self.dimension.currentIndex(),
            self.min_life,
            self.plane if self.on_plane.isChecked() else None,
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
            with QSignalBlocker(self.candidates):
                self.model.reset(None, ())
            self.details.hide()
            self.overlays.mark(self.image, self.result, None)
        self._set_level(self.level)

    def _pick(self, group, preserve=False):
        self.group = group
        members = self.result.nearest_first(self.groups.members(group), self.plane)
        with QSignalBlocker(self.candidates):
            self.model.reset(self.result, members)
            index = 0
            if preserve and self.row is not None:
                match = np.flatnonzero(members == self.row)
                if len(match):
                    index = int(match[0])
            self.candidates.setCurrentIndex(index)
        self.details.show()
        for control in (self.candidates, self.previous, self.next):
            control.setVisible(len(members) > 1)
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
        for i, coords in enumerate(self._endpoints):
            valid = np.all(coords >= 0)
            label = _position(coords) if valid else "No death"
            if self.plane is not None and valid:
                axis, pos = self.plane
                delta = int(coords[axis]) - pos
                if delta:
                    label += f" ({delta:+d})"
            self.locations[i].setText(label)
            self.jump[i].setVisible(self.plane is not None)
            self.jump[i].setEnabled(bool(valid))
            self.at_value[i].setEnabled(bool(np.isfinite(self._pair[i + 1])))

    @property
    def _endpoints(self):
        return self.result.creators[self.row], self.result.destroyers[self.row]

    def _jump(self, which):
        move_to(self.viewer, self.image, self._endpoints[which])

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
        name = {"probability": "p ≥", "dark": "I ≤", "bright": "I ≥"}[mode]
        self.scale_text.setText(f"{name} {_number(level)}")
        self.scale_text.setToolTip(f"Input threshold {level!r} · Filtration t = {self.level!r}")
        self._update_mask()
        self._highlight()

    def _update_mask(self):
        self.overlays.show_mask(
            self.image,
            self.result.mode,
            self.level,
            self.show_threshold.isChecked(),
        )

    def _highlight(self):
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

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export filtered intervals", "intervals.csv", "CSV files (*.csv)"
        )
        if path and self.result is not None:
            try:
                self.result.export(path, self.filtered)
                self.info.setText(f"Saved {len(self.filtered):,} intervals.")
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

"""A time barcode for a single, explicitly requested movie threshold."""

from math import ceil, floor

import numpy as np
from napari.qt.threading import create_worker
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import (
    QAbstractScrollArea,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ._zigzag import bar_endpoints, export_barcode, locate_barcode


class _Bars(QAbstractScrollArea):
    """Paint only the visible rows. A half-step belongs to a connecting complex."""

    picked = Signal(int)
    selected = Signal(int)
    plot_margins = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Zigzag intervals in frame units")
        self.setToolTip(
            "Click a bar to visit its nearest frame and mark the pixels that start and end it. "
            "Half steps are connecting complexes."
        )
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.clear()
        self.frame = 0
        self.nframes = 0

    def clear(self):
        self.data = np.empty((0, 2))
        self.rows = np.empty(0, dtype=np.intp)
        self.row = None

    @property
    def row_height(self):
        return self.fontMetrics().height() + 6

    def set_intervals(self, table, dim, nframes):
        rows = np.flatnonzero(table[:, 0] == dim)
        first, last = table[rows, 1:3].T
        self.rows = rows[np.lexsort((first, first - last))]
        self.data = table[self.rows, 1:3]
        self.row = None
        self.nframes = nframes
        count = len(self.data)
        page = min(5, count)
        self.setFixedHeight(page * self.row_height + 2 * self.frameWidth())
        scroll = self.verticalScrollBar()
        scroll.setPageStep(page)
        scroll.setRange(0, count - page)
        scroll.setValue(0)
        self.setVisible(bool(count))
        self.viewport().update()

    def _span(self):
        digits = len(str(self.nframes))
        left = self.fontMetrics().horizontalAdvance(("8" * digits + ".5") * 2 + " – ") + 12
        return left, max(1, self.viewport().width() - left - 10)

    def _align_timeline(self):
        if self.isHidden():
            return
        left, width = self._span()
        left += self.viewport().x()
        self.plot_margins.emit(left, self.width() - left - width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._align_timeline()

    def showEvent(self, event):
        super().showEvent(event)
        self._align_timeline()

    def hideEvent(self, event):
        self.plot_margins.emit(6, 6)
        super().hideEvent(event)

    def scrollContentsBy(self, dx, dy):
        # Scrollbar units count rows, while Qt's default scrolls by pixels.
        self.viewport().update()

    def paintEvent(self, event):
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.viewport().rect(), QColor("#19232e"))
        left, width = self._span()
        step = width / max(1, self.nframes - 1)
        top = self.verticalScrollBar().value()
        for i, (start, end) in enumerate(self.data[top : top + 5]):
            y = self.row_height * (i + 0.5)
            if self.rows[top + i] == self.row:
                box = QRectF(0, i * self.row_height, self.viewport().width(), self.row_height)
                painter.fillRect(box, QColor("#2b3b4b"))
            painter.setPen(QColor("#d5e3ec"))
            painter.drawText(
                QRectF(5, i * self.row_height, left - 7, self.row_height),
                Qt.AlignVCenter | Qt.AlignLeft,
                f"{start:g} – {end:g}",
            )
            painter.setPen(QPen(QColor("#405064"), 1))
            painter.drawLine(QPointF(left, y), QPointF(left + width, y))
            a, b = left + start * step, left + end * step
            color = "#49d9c4" if start <= self.frame <= end else "#8b9eb7"
            painter.setPen(QPen(QColor(color), 4))
            if a != b:
                painter.drawLine(QPointF(a, y), QPointF(b, y))
            for x, pos in ((a, start), (b, end)):
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#e6a2ff" if pos % 1 else color))
                painter.drawEllipse(QPointF(x, y), 3.5, 3.5)
        x = left + self.frame * step
        painter.setPen(QPen(QColor("#ffbb71"), 1))
        painter.drawLine(QPointF(x, 0), QPointF(x, self.viewport().height()))
        painter.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        point = event.position() if hasattr(event, "position") else event.pos()
        row = int(point.y() // self.row_height) + self.verticalScrollBar().value()
        if not 0 <= row < len(self.data):
            return
        start, end = self.data[row]
        self.row = int(self.rows[row])
        self.viewport().update()
        self.selected.emit(self.row)
        if ceil(start) > floor(end):
            # The bar has no frame of its own. Show one of its two neighbors.
            if self.frame not in (floor(start), ceil(end)):
                self.picked.emit(floor(start))
            return
        left, width = self._span()
        frame = round((point.x() - left) * (self.nframes - 1) / width)
        self.picked.emit(max(ceil(start), min(floor(end), frame)))


class BarcodePanel(QWidget):
    """Compute on demand and discard results after a change of input or threshold."""

    busy_changed = Signal()
    # A list of (role, coordinates with time), or None without a selected bar.
    located = Signal(object)

    def __init__(self):
        super().__init__()
        self.worker = self.table = self.pixels = None
        self.frames = self.data = self.level = None
        self.dimension = 0
        self._accept = self._blocked = False
        panel = QVBoxLayout(self)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(3)
        actions = QHBoxLayout()
        self.connect_mode = QComboBox()
        self.connect_mode.addItems(["Union", "Intersection"])
        self.connect_mode.setAccessibleName("Connect successive masks")
        self.connect_mode.setToolTip(
            "Join consecutive complexes through their union or intersection."
        )
        self.run = QPushButton("Compute zigzag")
        self.run.setToolTip(
            "Use all frames at the current threshold, before location or lifetime filters. "
            "Noisy movies may need substantial extra memory."
        )
        self.save = QPushButton("Bars CSV")
        self.save.setToolTip("Save temporal bars for the selected dimension.")
        for control in (self.connect_mode, self.run, self.save):
            actions.addWidget(control)
        panel.addLayout(actions)
        self.note = QLabel()
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        self.bars = _Bars()
        panel.addWidget(self.note)
        panel.addWidget(self.bars)
        self.connect_mode.currentIndexChanged.connect(self._clear)
        self.run.clicked.connect(self._start)
        self.save.clicked.connect(self._save)
        self.bars.selected.connect(self._select)
        self.reset()

    @property
    def connection(self):
        return self.connect_mode.currentText().lower()

    def reset(self):
        self.frames = self.data = self.level = None
        self._clear()

    def _clear(self):
        self._accept = False
        self.table = self.pixels = None
        self.bars.clear()
        self.bars.hide()
        self.located.emit(None)
        self.save.setEnabled(False)
        self.note.setVisible(self.worker is not None)
        if self.worker is not None:
            self.note.setText("Settings changed. Discarding the pending barcode.")

    def block(self, blocked):
        """Wait for another computation of the dock."""
        self._blocked = blocked
        self.run.setEnabled(self.worker is None and not blocked)

    def sync(self, data, frames, level, dim, frame):
        if frames is not self.frames or level != self.level:
            self._clear()
            self.data, self.frames, self.level = data, frames, level
        if self.dimension != dim:
            self.dimension = dim
            if self.table is not None:
                self._display()
        if self.bars.frame != frame:
            self.bars.frame = frame
            self.bars.viewport().update()

    def _start(self):
        if self.worker is not None or self.frames is None or self._blocked:
            return
        self._clear()
        self._accept = True
        self.worker = create_worker(
            locate_barcode,
            self.data,
            self.frames,
            self.level,
            self.connection,
            _ignore_errors=True,
        )
        self.worker.returned.connect(self._receive)
        self.worker.errored.connect(self._error)
        self.worker.finished.connect(self._finished)
        self.run.setEnabled(False)
        self.note.setText("Computing a time barcode across all frames…")
        self.note.show()
        self.busy_changed.emit()
        self.worker.start()

    def _receive(self, output):
        if self._accept:
            self.table, self.pixels = output
            self._display()

    def _display(self):
        self.bars.set_intervals(self.table, self.dimension, len(self.frames))
        size = len(self.bars.data)
        self.save.setEnabled(bool(size))
        suffix = " · purple ends are half steps" if np.any(self.bars.data % 1) else ""
        self._summary = f"H{self.dimension} · {size:,} time bar{'s' if size != 1 else ''} at t = {self.level:.5g}{suffix}"
        self.note.setText(self._summary)
        self.note.show()
        self.located.emit(None)

    def _select(self, row):
        """Describe a bar and pass on the pixels that start and end it."""
        start, end = self.table[row, 1:3]
        first, last = (f"({', '.join(map(str, pixel))})" for pixel in self.pixels[row].tolist())
        text = f"Bar {start:g} – {end:g} · starts at {first}"
        lasting = end == len(self.frames) - 1
        text += " · lasts to the end" if lasting else f" · ends at {last}"
        if ceil(start) > floor(end):
            text += ". This class exists only between frames."
        self.note.setText(f"{self._summary}\n{text}")
        self.locate_selected()

    def locate_selected(self):
        """Pass on the pixels of the selected bar, also after its marks were removed."""
        row = self.bars.row
        if row is not None:
            self.located.emit(bar_endpoints(self.table[row], self.pixels[row]))

    def _error(self, exc):
        if self._accept:
            self.note.setText(str(exc))

    def _finished(self):
        self.worker = None
        if not self._accept:
            self.note.hide()
        self.block(self._blocked)
        self.busy_changed.emit()

    def _save(self):
        table, frames, level = self.table, self.frames, self.level
        connect, dimension = self.connection, self.dimension
        path, _ = QFileDialog.getSaveFileName(
            self, "Export time barcode", "zigzag.csv", "CSV files (*.csv)"
        )
        if path and table is not None:
            try:
                export_barcode(path, table, frames, level, connect, dimension)
            except OSError as exc:
                self.note.setText(str(exc))

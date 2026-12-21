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

from ._zigzag import compute_barcode, export_barcode


class _Bars(QAbstractScrollArea):
    """Paint only the visible rows. A half-step belongs to a connecting complex."""

    picked = Signal(int)
    connector = Signal()
    plot_margins = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Zigzag intervals in frame units")
        self.setToolTip(
            "Click a bar to visit its nearest frame. Half steps are connecting complexes."
        )
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.data = np.empty((0, 2))
        self.frame = 0
        self.nframes = 0

    @property
    def row_height(self):
        return self.fontMetrics().height() + 6

    def set_intervals(self, table, dim, nframes):
        positions = table[table[:, 0] == dim, 1:3]
        first, last = positions.T
        self.data = positions[np.lexsort((first, first - last))]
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
        if ceil(start) > floor(end):
            self.connector.emit()
            return
        left, width = self._span()
        frame = round((point.x() - left) * (self.nframes - 1) / width)
        self.picked.emit(max(ceil(start), min(floor(end), frame)))


class BarcodePanel(QWidget):
    """Compute on demand and discard results after a change of input or threshold."""

    busy_changed = Signal()

    def __init__(self):
        super().__init__()
        self.worker = self.table = None
        self.frames = self.data = self.level = None
        self.dimension = 0
        self._accept = False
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
        self.save = QPushButton("CSV")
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
        self.bars.connector.connect(self._connector)
        self.bars.picked.connect(self._restore_note)
        self.reset()

    @property
    def connection(self):
        return self.connect_mode.currentText().lower()

    def reset(self):
        self.frames = self.data = self.level = None
        self._clear()

    def _clear(self):
        self._accept = False
        self.table = None
        self.bars.data = np.empty((0, 2))
        self.bars.hide()
        self.save.setEnabled(False)
        self.note.setVisible(self.worker is not None)
        if self.worker is not None:
            self.note.setText("Settings changed. Discarding the pending barcode.")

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
        if self.worker is not None or self.frames is None:
            return
        self._clear()
        self._accept = True
        self.worker = create_worker(
            compute_barcode,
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

    def _receive(self, table):
        if self._accept:
            self.table = table
            self._display()

    def _display(self):
        self.bars.set_intervals(self.table, self.dimension, len(self.frames))
        size = len(self.bars.data)
        self.save.setEnabled(bool(size))
        suffix = " · purple ends are half steps" if np.any(self.bars.data % 1) else ""
        self._summary = f"H{self.dimension} · {size:,} time bar{'s' if size != 1 else ''} at t = {self.level:.5g}{suffix}"
        self._restore_note()
        self.note.show()

    def _connector(self):
        self.note.setText("This class exists only between frames.")

    def _restore_note(self):
        self.note.setText(self._summary)

    def _error(self, exc):
        if self._accept:
            self.note.setText(str(exc))

    def _finished(self):
        self.worker = None
        if not self._accept:
            self.note.hide()
        self.run.setEnabled(True)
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

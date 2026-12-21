"""Frame-wise Betti counts at the displayed filtration threshold."""

from itertools import pairwise

import numpy as np
from qtpy.QtCore import QPointF, Signal
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import QWidget


class Timeline(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(51)
        self.setContentsMargins(6, 0, 6, 0)
        self.setToolTip(
            "Click to jump to a frame. Counts use all intervals before spatial or lifetime filters."
        )
        self.counts = []
        self.frame = 0
        self._ends = []

    def set_dimension(self, frames, dimension):
        self.counts = []
        self._ends = []
        for frame in frames:
            rows = frame.pairs[:, 0] == dimension
            self._ends.append(np.sort(frame.pairs[rows, 1:3], axis=0))

    def at(self, level, frame):
        self.frame = frame
        self.counts = [
            int(np.searchsorted(b, level, side="right") - np.searchsorted(d, level, side="right"))
            for b, d in (ends.T for ends in self._ends)
        ]
        self.update()
        return self.counts[frame]

    def set_plot_margins(self, left, right):
        self.setContentsMargins(left, 0, right, 0)

    def mousePressEvent(self, event):
        area = self.contentsRect()
        fraction = (event.pos().x() - area.left()) / max(1, area.width())
        if self.counts:
            self.picked.emit(round(float(np.clip(fraction, 0, 1)) * (len(self.counts) - 1)))

    def paintEvent(self, event):
        if not self.counts:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#19232e"))
        peak = max(1, max(self.counts))
        area = self.contentsRect()
        step = area.width() / max(1, len(self.counts) - 1)
        points = [
            QPointF(
                area.left() + i * step, self.height() - 7 - value / peak * (self.height() - 14)
            )
            for i, value in enumerate(self.counts)
        ]
        painter.setPen(QPen(QColor("#49d9c4"), 2))
        for a, b in pairwise(points):
            painter.drawLine(a, b)
        current = points[self.frame]
        painter.setPen(QPen(QColor("#ffbb71"), 1))
        painter.drawLine(int(current.x()), 0, int(current.x()), self.height())
        painter.setBrush(QColor("#ffbb71"))
        painter.drawEllipse(current, 4, 4)
        painter.end()

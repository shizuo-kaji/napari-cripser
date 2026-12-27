"""Interval counts over the frames of a movie and over the filtration."""

import numpy as np
from qtpy.QtCore import QPointF, Qt, Signal
from qtpy.QtGui import QColor, QPainter, QPen, QPolygonF
from qtpy.QtWidgets import QWidget


class _Counts(QWidget):
    """A graph of counts at equal steps. A click emits the index of a step."""

    picked = Signal(int)

    def __init__(self, height):
        super().__init__()
        self.setFixedHeight(height)
        self.setContentsMargins(6, 0, 6, 0)
        self.counts = []
        self.reference = []
        self.frame = 0
        # One reference value for all steps.
        self._static = False

    def set_plot_margins(self, left, right):
        self.setContentsMargins(left, 0, right, 0)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        point = event.position() if hasattr(event, "position") else event.pos()
        area = self.contentsRect()
        fraction = (point.x() - area.left()) / max(1, area.width())
        if self.counts:
            self.picked.emit(round(float(np.clip(fraction, 0, 1)) * (len(self.counts) - 1)))

    def paintEvent(self, event):
        if not self.counts:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#19232e"))
        n = len(self.counts)
        reference = self.reference * n if self._static else self.reference[:n]
        peak = max(1, *self.counts, *reference)
        area = self.contentsRect()
        left, step = area.left(), area.width() / max(1, len(self.counts) - 1)
        bottom, unit = self.height() - 7, (self.height() - 14) / peak

        def place(counts):
            return [QPointF(left + i * step, bottom - v * unit) for i, v in enumerate(counts)]

        painter.setPen(QPen(QColor("#f2f5f8"), 1, Qt.DashLine))
        painter.drawPolyline(QPolygonF(place(reference)))
        points = place(self.counts)
        painter.setPen(QPen(QColor("#49d9c4"), 2))
        painter.drawPolyline(QPolygonF(points))
        current = points[self.frame]
        painter.setPen(QPen(QColor("#ffbb71"), 1))
        painter.drawLine(int(current.x()), 0, int(current.x()), self.height())
        painter.setBrush(QColor("#ffbb71"))
        painter.drawEllipse(current, 4, 4)
        painter.end()


class Timeline(_Counts):
    """Betti numbers of all frames at the displayed threshold."""

    def __init__(self):
        super().__init__(51)
        self.setToolTip(
            "Click to jump to a frame. Counts use all intervals before spatial or lifetime filters."
        )
        self._ends = []
        self._reference_ends = []

    @staticmethod
    def _sorted_ends(results, dimension):
        return [np.sort(r.pairs[r.pairs[:, 0] == dimension, 1:3], axis=0) for r in results]

    @staticmethod
    def _count(ends, level):
        return [
            int(np.searchsorted(b, level, side="right") - np.searchsorted(d, level, side="right"))
            for b, d in (pair.T for pair in ends)
        ]

    def set_dimension(self, frames, dimension):
        self.counts = []
        self._ends = self._sorted_ends(frames, dimension)

    def set_reference(self, results, dimension):
        """Draw the counts of an earlier run. A single image applies to all frames."""
        self.reference = []
        self._static = len(results) > 0 and results[0].frame is None
        self._reference_ends = self._sorted_ends(results, dimension)

    def at(self, level, frame):
        self.frame = frame
        self.counts = self._count(self._ends, level)
        self.reference = self._count(self._reference_ends, level)
        self.update()
        return self.counts[frame]


class LevelCurve(_Counts):
    """The number of displayed intervals alive at each position of the slider."""

    def __init__(self):
        super().__init__(36)
        self.setAccessibleName("Displayed intervals alive at each position of the slider")
        self.setToolTip(
            "Displayed intervals alive at each position of the slider, and those of the reference "
            "as a dashed line. Click to set t. Without filters, this is the Betti number."
        )

    def set_groups(self, levels, groups, reference=None):
        self.counts = groups.count_alive(levels).tolist()
        self.reference = [] if reference is None else reference.count_alive(levels).tolist()
        self.update()

    def at(self, position):
        self.frame = position
        self.update()

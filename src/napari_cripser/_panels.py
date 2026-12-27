"""Panels for a comparison with an earlier run and for a table of all labels."""

from threading import Event

import numpy as np
from napari.qt.threading import create_worker
from qtpy.QtCore import QAbstractTableModel, QSignalBlocker, Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ._compare import History, diagram_distance
from ._labels import iter_labels


class ComparePanel(QWidget):
    """Choose an earlier run as the reference for the current diagram."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.history = History()
        self.current = self.reference = self.worker = None
        self._references = []
        self._points = None
        self._counts = self._distance = ""
        self._accept = False
        panel = QVBoxLayout(self)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(3)
        line = QHBoxLayout()
        line.setSpacing(6)
        line.addWidget(QLabel("Compare"))
        self.choices = QComboBox()
        self.choices.setAccessibleName("Reference result for a comparison")
        self.choices.setToolTip(
            "Overlay the diagram of an earlier run as white diamonds and compare Betti numbers."
        )
        self.choices.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choices.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.choices.currentIndexChanged.connect(self._choose)
        line.addWidget(self.choices)
        self.measure = QPushButton("Distance")
        self.measure.setToolTip(
            "2-Wasserstein distance between the finite intervals shown in the diagram."
        )
        self.measure.clicked.connect(self._start)
        line.addWidget(self.measure)
        panel.addLayout(line)
        self.note = QLabel()
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        panel.addWidget(self.note)
        self.hide()

    def add(self, name, results):
        """Record the current run and keep the chosen reference if it still applies."""
        self.current = self.history.add(name, results, keep=self.reference)
        self._references = self.history.references(self.current)
        if self.reference not in self._references:
            self.reference = None
        with QSignalBlocker(self.choices):
            self.choices.clear()
            self.choices.addItems(["No reference", *(s.title for s in self._references)])
            if self.reference is not None:
                self.choices.setCurrentIndex(1 + self._references.index(self.reference))
        self.setVisible(bool(self._references))

    def release(self):
        """Drop what only the displayed run needs, and apply the limits to its tables."""
        self.set_points(None, None)
        self.current = None
        self.history.trim(keep=self.reference)

    def reset(self):
        """Forget every run when the dock closes."""
        self.history.clear()
        self.current = self.reference = None
        self._references = []
        with QSignalBlocker(self.choices):
            self.choices.clear()
        self.set_points(None, None)
        self.note.clear()
        self.hide()

    def _choose(self, index):
        self.reference = self._references[index - 1] if index > 0 else None
        self.changed.emit()

    def at(self, frame):
        return None if self.reference is None else self.reference.at(frame)

    def show_counts(self, result, level):
        reference = self.at(result.frame)
        if reference is None:
            self._counts = "" if self.reference is None else "The reference has no such frame."
        else:
            now, before = result.betti(level), reference.betti(level)
            pairs = " · ".join(
                f"β{i} {a:,} vs {b:,}" for i, (a, b) in enumerate(zip(now, before, strict=True))
            )
            total = int(np.abs(now - before).sum())
            self._counts = f"At t, #{self.current.number} vs #{self.reference.number}: {pairs}"
            self._counts += f" · total difference {total:,}"
            if {result.mode, reference.mode} not in ({"probability", "binary"}, {result.mode}):
                self._counts += ". The filtrations differ, so t has another meaning in each."
        self._show_note()

    def _show_note(self):
        self.note.setText("\n".join(filter(None, (self._counts, self._distance))))
        self.note.setVisible(bool(self.note.text()))

    def set_points(self, points, reference):
        """Set the finite displayed intervals and discard an outdated distance."""
        self._points = None if reference is None else (points, reference)
        self._accept = False
        self._distance = ""
        self._counts = ""
        self.measure.setEnabled(self._points is not None and self.worker is None)

    def _start(self):
        self._accept = True
        self._distance = "Computing the distance…"
        self._show_note()
        self.measure.setEnabled(False)
        self.worker = create_worker(diagram_distance, *self._points, _ignore_errors=True)
        self.worker.returned.connect(self._receive)
        self.worker.errored.connect(self._error)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _receive(self, value):
        if self._accept:
            n, m = map(len, self._points)
            self._distance = f"2-Wasserstein distance {value:.6g} ({n:,} and {m:,} intervals)"
            self._show_note()

    def _error(self, exc):
        if self._accept:
            self._distance = str(exc)
            self._show_note()

    def _finished(self):
        self.worker = None
        self.measure.setEnabled(self._points is not None)


class _LabelModel(QAbstractTableModel):
    """Format visible cells only, for segmentations with many labels."""

    titles = {"frame": "Frame", "label": "Label", "size": "Size"}
    table = None
    order = np.empty(0, dtype=np.intp)

    def reset(self, table):
        self.beginResetModel()
        self.table = table
        self.order = np.arange(len(table) if table is not None else 0)
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.order)

    def columnCount(self, parent=None):
        return 0 if self.table is None else len(self.table.columns)

    def _name(self, column):
        return list(self.table.columns)[column]

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role == Qt.DisplayRole:
            return str(self.table.columns[self._name(index.column())][self.order[index.row()]])
        if index.isValid() and role == Qt.TextAlignmentRole:
            return Qt.AlignRight | Qt.AlignVCenter
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and self.table is not None:
            name = self._name(section)
            return self.titles.get(name, name.replace("betti_", "β"))
        return None

    def sort(self, column, order=Qt.AscendingOrder):
        if self.table is None or column < 0:
            return
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        rows = [self.order[index.row()] for index in old]
        # Ties keep the original order of frames and labels in both directions.
        _, rank = np.unique(self.table.columns[self._name(column)], return_inverse=True)
        self.order = np.argsort(-rank if order == Qt.DescendingOrder else rank, kind="stable")
        # The selection stays on its label.
        places = np.argsort(self.order)
        new = [self.index(int(places[r]), i.column()) for r, i in zip(rows, old, strict=True)]
        self.changePersistentIndexList(old, new)
        self.layoutChanged.emit()


class LabelPanel(QWidget):
    """Count the Betti numbers of all labels on demand."""

    picked = Signal(int)
    busy_changed = Signal()

    def __init__(self):
        super().__init__()
        self.table = self.worker = None
        self._source = None
        self._accept = self._blocked = False
        self._stop = Event()
        panel = QVBoxLayout(self)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(3)
        line = QHBoxLayout()
        line.setSpacing(6)
        self.run = QPushButton("Count all labels")
        self.run.setToolTip(
            "List β for every label with the chosen construction. Click a row to visit a label."
        )
        self.run.clicked.connect(self._start)
        self.save = QPushButton("Labels CSV")
        self.save.setToolTip("Save the table of all labels.")
        self.save.clicked.connect(self._save)
        line.addWidget(self.run, 1)
        line.addWidget(self.save)
        panel.addLayout(line)
        self.note = QLabel()
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        panel.addWidget(self.note)
        self.model = _LabelModel(self)
        self.view = QTableView()
        self.view.setAccessibleName("Betti numbers of all labels")
        self.view.setModel(self.model)
        self.view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SingleSelection)
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 7)
        self.view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.view.setFixedHeight(6 * (self.fontMetrics().height() + 8) + 8)
        self.view.clicked.connect(
            lambda index: self.picked.emit(int(self.model.order[index.row()]))
        )
        panel.addWidget(self.view)
        self._show_table(None)

    def configure(self, source):
        """Set (data, construction, by_frame). Keep the table if these are unchanged."""
        same = (
            source is not None
            and self._source is not None
            and source[0] is self._source[0]
            and source[1:] == self._source[1:]
        )
        if not same:
            self._source = source
            self.reset()
        self._update_run()

    def block(self, blocked):
        """Wait for another computation of the dock."""
        self._blocked = blocked
        self._update_run()

    def _update_run(self):
        if self.worker is None:
            self.run.setText("Count all labels")
            self.run.setEnabled(self._source is not None and not self._blocked)
        else:
            self.run.setText("Stop" if self._accept else "Stopping…")
            self.run.setEnabled(self._accept)

    def reset(self):
        """Discard the table after an edit of the labels."""
        self._accept = False
        # Quitting the napari worker instead would leave the batches running.
        self._stop.set()
        self._show_table(None)
        self._update_run()

    def _show_table(self, table):
        self.table = table
        self.model.reset(table)
        # Follow the order of the array until a header is clicked.
        self.view.setSortingEnabled(False)
        self.view.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        self.view.setSortingEnabled(True)
        filled = table is not None and len(table) > 0
        self.view.setVisible(filled)
        self.save.setVisible(filled)
        self.note.setVisible(table is not None)
        if table is not None:
            n = len(table)
            place = "row" if "frame" in table.columns else "label"
            self.note.setText(
                f"{n:,} {place}{'s' if n != 1 else ''} with construction {table.construction}"
                if n
                else "This layer has no labels."
            )

    def _start(self):
        if self.worker is not None:
            self.reset()
            return
        if self._source is None or self._blocked:
            return
        self._show_table(None)
        self._accept = True
        self._stop = Event()
        self.worker = create_worker(
            iter_labels, *self._source, self._stop.is_set, _ignore_errors=True
        )
        self.worker.yielded.connect(self._progress)
        self.worker.returned.connect(self._receive)
        self.worker.errored.connect(self._error)
        self.worker.finished.connect(self._finished)
        self._update_run()
        self.note.setText("Counting…")
        self.note.show()
        self.busy_changed.emit()
        self.worker.start()

    def _progress(self, step):
        if self._accept:
            frame, rows = step
            where = f"Frame {frame:,} · " if self._source[2] else ""
            self.note.setText(f"{where}{rows:,} labels counted…")

    def _receive(self, table):
        if self._accept and table is not None:
            self._show_table(table)

    def _error(self, exc):
        if self._accept:
            self.note.setText(str(exc))

    def _finished(self):
        self.worker = None
        self._update_run()
        if not self._accept:
            self.note.hide()
        self.busy_changed.emit()

    def _save(self):
        table = self.table
        path, _ = QFileDialog.getSaveFileName(
            self, "Export all labels", "labels.csv", "CSV files (*.csv)"
        )
        if path and table is not None:
            try:
                table.export(path)
                self.note.setText(f"Saved {len(table):,} rows.")
            except OSError as exc:
                self.note.setText(str(exc))

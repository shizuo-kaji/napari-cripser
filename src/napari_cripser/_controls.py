"""Interactive CubicalRipser Explorer dock."""

import numpy as np
from qtpy.QtCore import QAbstractListModel, QSize, Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ._barcode import BarcodePanel
from ._diagram import Diagram
from ._layers import (
    BIRTH_COLOR,
    DEATH_COLOR,
)
from ._panels import ComparePanel, LabelPanel
from ._timeline import LevelCurve, Timeline

# The number of slider steps between the lowest and the highest threshold.
LEVEL_STEPS = 1000
# Enough to see the main features of a noisy image at once.
LONGEST_PAIRS = 10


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

    cycle_list = False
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
            if self.cycle_list:
                return f"Cycle {index.row() + 1}/{len(self.rows)} · {len(self.result.cycles[row]):,} cells"
            a = _position(self.result.creators[row])
            b = _position(self.result.destroyers[row])
            return f"{index.row() + 1}/{len(self.rows)}   ({a}) → ({b})"
        return None


class ExplorerUI(QScrollArea):
    """Construct the controls shared by the dock's analysis and selection views."""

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
        # The same action stays within reach after another image is opened.
        self.more = QToolButton()
        self.more.setText("More")
        self.more.setToolTip("More actions")
        # The theme draws its menu arrow over the text.
        self.more.setStyleSheet(
            "QToolButton {background:#414851; padding:3px 8px; border-radius:2px;}"
            "QToolButton::menu-indicator {image:none; width:0px;}"
        )
        self.more.setAccessibleName("More actions")
        self.more.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.more)
        self.demo_action = menu.addAction("Try Same Dice")
        self.demo_action.triggered.connect(self._demo)
        self.statistics_action = menu.addAction("Statistics CSV")
        self.statistics_action.setToolTip(
            "Save 40 statistics of the finite intervals for every frame and dimension."
        )
        self.statistics_action.triggered.connect(self._save_statistics)
        menu.setToolTipsVisible(True)
        self.more.setMenu(menu)
        self.more.hide()
        panel.addLayout(_row(self.sources, self.demo, self.more))
        self.mode = _selector()
        self.mode.setAccessibleName("Order of pixel values")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.construction = _selector()
        self.construction.addItems(["V · 4 neighbors", "T · 8 neighbors"])
        self.construction.setAccessibleName("Cubical construction")
        self.construction.currentIndexChanged.connect(self._invalidate)
        panel.addLayout(_row(self.mode, self.construction))
        self.construction.setToolTip("V joins face neighbors. T also joins diagonal neighbors.")
        self.label_panel = QWidget()
        label_line = QHBoxLayout(self.label_panel)
        label_line.setContentsMargins(0, 0, 0, 0)
        label_line.addWidget(QLabel("Label ID"))
        self.label_id = QLineEdit()
        self.label_id.setAccessibleName("Selected label number")
        self.label_id.setToolTip("Enter one label ID or select it in the napari Labels controls.")
        self.label_id.textChanged.connect(self._invalidate)
        label_line.addWidget(self.label_id)
        self.scaled = QCheckBox("Use scale")
        self.scaled.setToolTip("Use the layer scale as the spacing on each spatial axis.")
        self.scaled.toggled.connect(self._invalidate)
        label_line.addWidget(self.scaled)
        panel.addWidget(self.label_panel)
        self.label_panel.hide()
        self.scope = _selector()
        self.scope.setAccessibleName("Analyze the full array or an axis 0 time series")
        self.scope.currentIndexChanged.connect(self._invalidate)
        self.representatives = QCheckBox("Compute cycles")
        self.representatives.setToolTip(
            "Opt in to the extra boundary reduction. Start with a small input."
        )
        self.representatives.toggled.connect(self._invalidate)
        panel.addLayout(_row(self.scope, self.representatives))
        self.scope.hide()
        self.compute = QPushButton("Compute PH")
        self.compute.setStyleSheet(
            "QPushButton {background:#166d92; color:white; padding:6px; font-weight:bold;}"
            "QPushButton:hover {background:#2085ac;}"
            "QPushButton:disabled {background:#4d5c6e; color:#c0cad9;}"
        )
        self.compute.clicked.connect(self._run)
        self.stop_movie = QPushButton("Stop")
        self.stop_movie.setToolTip(
            "Finish the frames in progress and discard the incomplete series."
        )
        self.stop_movie.clicked.connect(self._invalidate)
        self.stop_movie.hide()
        panel.addLayout(_row(self.compute, self.stop_movie))
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.PlainText)
        panel.addWidget(self.info)
        self.summary = LabelPanel()
        self.summary.picked.connect(self._show_label)
        self.summary.busy_changed.connect(self._ready)
        self.summary.hide()
        panel.addWidget(self.summary)

        self.movie = QWidget()
        movie_panel = QVBoxLayout(self.movie)
        movie_panel.setContentsMargins(0, 0, 0, 0)
        self.frame = QSpinBox()
        self.frame.setAccessibleName("Time index on array axis 0")
        self.frame.valueChanged.connect(self._jump_frame)
        self.betti = QLabel()
        self.all_csv = QPushButton("All frames CSV")
        self.all_csv.setToolTip("Save every interval in every frame, before filtering.")
        self.all_csv.clicked.connect(lambda: self._save(all_frames=True))
        movie_panel.addLayout(_row(QLabel("Frame"), self.frame, self.betti, self.all_csv))
        self.timeline = Timeline()
        self.timeline.picked.connect(self._jump_frame)
        movie_panel.addWidget(self.timeline)
        self.barcode = BarcodePanel()
        self.barcode.bars.plot_margins.connect(self.timeline.set_plot_margins)
        self.barcode.bars.picked.connect(self._jump_frame)
        self.barcode.busy_changed.connect(self._ready)
        self.barcode.located.connect(self._mark_bar)
        movie_panel.addWidget(self.barcode)
        self.movie.hide()
        panel.addWidget(self.movie)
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
        body.addLayout(_row(self.dimension, self.on_plane))

        self.roi = _selector()
        self.roi.setAccessibleName("Region filter from a Shapes or Labels layer")
        self.roi.setToolTip(
            "Keep endpoints inside rectangles, ellipses and polygons of a Shapes layer, or on "
            "nonzero pixels of a Labels layer. Shapes extend across all slices."
        )
        self.roi.currentIndexChanged.connect(self._choose_region)
        self.draw_roi = QPushButton("Draw ROI")
        self.draw_roi.setToolTip(
            "Create an editable Shapes layer and draw rectangles, ellipses or polygons."
        )
        self.draw_roi.clicked.connect(self._draw_roi)
        body.addLayout(_row(self.roi, self.draw_roi))
        self.roi_info = QLabel()
        self.roi_info.setWordWrap(True)
        self.roi_info.hide()
        body.addWidget(self.roi_info)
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
        self.save = QPushButton("Filtered CSV")
        self.save.setToolTip("Export all filtered rows, including intervals not alive at t")
        self.save.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.save.clicked.connect(lambda: self._save())
        body.addLayout(_row(self.stats, self.save))
        self.compare = ComparePanel()
        self.compare.changed.connect(self._reference_changed)
        body.addWidget(self.compare)

        self.threshold = _slider()
        self.threshold.setAccessibleName("Filtration threshold")
        self.threshold.valueChanged.connect(self._level_moved)
        self.level_edit = QLineEdit()
        self.level_edit.setFixedWidth(82)
        self.level_edit.setAccessibleName("Exact filtration threshold")
        self.level_edit.editingFinished.connect(self._level_edited)
        self.curve = LevelCurve()
        self.curve.picked.connect(self._level_moved)
        self.peak = QLabel()
        self.peak.setToolTip(
            "Largest number of displayed intervals alive at one position of the slider"
        )
        levels = QGridLayout()
        levels.setHorizontalSpacing(6)
        levels.setVerticalSpacing(3)
        rows = (
            (QLabel("Alive"), self.curve, self.peak),
            (QLabel("f ≤ t"), self.threshold, self.level_edit),
        )
        for i, widgets in enumerate(rows):
            for j, widget in enumerate(widgets):
                levels.addWidget(widget, i, j)
        levels.setColumnStretch(1, 1)
        body.addLayout(levels)
        self.show_threshold = QCheckBox("Mask")
        self.show_threshold.setChecked(True)
        self.show_threshold.toggled.connect(self._update_level)
        self.scale_text = QLabel()
        body.addLayout(_row(self.show_threshold, self.scale_text))
        self.marked = _selector()
        self.marked.setAccessibleName("Endpoints shown on the image")
        self.marked.addItems(
            [
                "Selected pair",
                "All filtered pairs",
                "Filtered pairs alive at t",
                f"{LONGEST_PAIRS} longest filtered pairs",
                "Lifetime map",
            ]
        )
        self.marked.setToolTip(
            "Mark the selected pair alone or together with many smaller endpoints, or map "
            "where the lifetimes of the filtered pairs add up."
        )
        self.marked.currentIndexChanged.connect(self._mark_all)
        body.addLayout(_row(QLabel("Endpoints"), self.marked))
        self.marked_info = QLabel()
        self.marked_info.setWordWrap(True)
        self.marked_info.hide()
        body.addWidget(self.marked_info)
        self.map_panel = QWidget()
        map_line = QHBoxLayout(self.map_panel)
        map_line.setContentsMargins(0, 0, 0, 0)
        map_line.addWidget(QLabel("Block"))
        self.block = QSpinBox()
        self.block.setRange(0, 9999)
        self.block.setSpecialValueText("Auto")
        self.block.setKeyboardTracking(False)
        self.block.setAccessibleName("Edge length of the blocks of the lifetime map")
        self.block.setToolTip(
            "Edge length of the blocks in pixels. Auto depends on the number of intervals."
        )
        self.block.valueChanged.connect(self._mark_all)
        map_line.addWidget(self.block)
        self.map_info = QLabel()
        self.map_info.setToolTip(
            "Components count at their birth pixel, loops and cavities at their death pixel. "
            "Intervals without a death are left out."
        )
        map_line.addWidget(self.map_info, 1)
        self.map_panel.hide()
        body.addWidget(self.map_panel)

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
            label.setWordWrap(True)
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
        self.cycle_panel = QWidget()
        cycle_layout = QVBoxLayout(self.cycle_panel)
        cycle_layout.setContentsMargins(0, 0, 0, 0)
        self.show_cycle = QCheckBox("Birth cycle")
        self.show_cycle.toggled.connect(self._display_cycle)
        self.cycle_choices = _selector()
        self.cycle_choices.setAccessibleName("Generators for this interval")
        self.cycle_model = _Candidates(self)
        self.cycle_model.cycle_list = True
        self.cycle_choices.setModel(self.cycle_model)
        self.cycle_choices.currentIndexChanged.connect(self._display_cycle)
        self.cycle_go = QPushButton("Go")
        self.cycle_go.setToolTip("Go to a cell of this generator.")
        self.cycle_go.clicked.connect(self._locate_cycle)
        cycle_layout.addLayout(_row(self.show_cycle, self.cycle_choices, self.cycle_go))
        self.cycle_info = QLabel()
        self.cycle_info.setWordWrap(True)
        cycle_layout.addWidget(self.cycle_info)
        detail.addWidget(self.cycle_panel)
        note = QLabel("Endpoint locations can depend on ties.")
        note.setWordWrap(True)
        detail.addWidget(note)
        self.results.hide()
        panel.addStretch()

"""Persistence diagram with a pickable upper band for essential intervals."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from qtpy.QtCore import Signal
from qtpy.QtWidgets import QSizePolicy

_COLORS = np.array([to_rgba("#8b9eb7"), to_rgba("#49d9c4")])


class Diagram(FigureCanvasQTAgg):
    picked = Signal(int)

    def __init__(self):
        figure = Figure(figsize=(3.3, 2.55), dpi=100, facecolor="#19232e")
        super().__init__(figure)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(240, 188)
        self.setMaximumHeight(330)
        self.setToolTip("Click a point to locate it. Scroll to zoom. Double-click to reset.")
        self.ax = figure.add_axes((0.18, 0.21, 0.76, 0.70), facecolor="#19232e")
        self.groups = None
        self.mpl_connect("button_press_event", self._click)
        self.mpl_connect("scroll_event", self._zoom)

    def plot_groups(self, groups, low, high):
        self.groups = groups
        ax = self.ax
        ax.clear()
        span = high - low
        if span == 0:
            span = max(abs(low) * 0.1, 1)
        lower, upper = low - 0.075 * span, high + 0.075 * span
        self.xy = groups.points.copy()
        infinite = np.isinf(self.xy[:, 1])
        ink, grid = "#d5e3ec", "#405064"
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="both", labelsize=8, length=0, colors=ink, pad=4)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            axis.get_offset_text().set_color(ink)
            axis.get_offset_text().set_fontsize(7)
        ax.set_xlabel("Birth", color=ink, fontsize=9, labelpad=2)
        ax.set_ylabel("Death", color=ink, fontsize=9, labelpad=2)
        ax.grid(color=grid, linewidth=0.6, alpha=0.55)
        ax.plot([low, high], [low, high], "--", color="#849bb0", linewidth=0.9)
        if infinite.any():
            # A separate labeled band cannot be confused with a finite death.
            band = high + 0.18 * span
            self.xy[infinite, 1] = band
            ax.axhline(upper, color="#7c8da5", linewidth=0.8)
            ticks = MaxNLocator(nbins=4).tick_values(lower, upper)
            ticks = ticks[(ticks > lower) & (ticks < upper)]
            ax.set_yticks([*ticks, band], [*(f"{v:.3g}" for v in ticks), "∞"])
        self.full_x = (lower, upper)
        self.full_y = (lower, upper + 0.19 * span if infinite.any() else upper)
        ax.set_xlim(self.full_x)
        ax.set_ylim(self.full_y)
        if not len(self.xy):
            ax.text(
                0.5,
                0.58,
                "No intervals in this view",
                transform=ax.transAxes,
                ha="center",
                color=ink,
                fontsize=9,
                backgroundcolor="#19232e",
            )
        (self.edge,) = ax.plot([], [], color="#4fafd3", linewidth=1.2, alpha=0.72)
        self.sizes = (40 if len(self.xy) < 80 else 13) + 15 * np.log2(groups.counts)
        self.dots = ax.scatter(*self.xy.T, s=self.sizes, linewidths=0, zorder=3)
        self.ring = ax.scatter(
            [], [], facecolor="none", edgecolors="#ffbb71", linewidth=1.6, zorder=4
        )

    def highlight(self, t, selected):
        birth, death = self.groups.points.T
        alive = (birth <= t) & (t < death)
        self.dots.set_facecolor(_COLORS[alive.astype(np.int8)])
        self.edge.set_data([self.full_x[0], t, t], [t, t, self.full_y[1]])
        if selected is None:
            self.ring.set_offsets(np.empty((0, 2)))
        else:
            self.ring.set_offsets(self.xy[[selected]])
            self.ring.set_sizes([(np.sqrt(self.sizes[selected]) + 7) ** 2])
        self.draw_idle()
        return int(self.groups.counts[alive].sum())

    def _click(self, event):
        if event.inaxes is not self.ax or self.groups is None:
            return
        if event.dblclick:
            self.ax.set_xlim(self.full_x)
            self.ax.set_ylim(self.full_y)
            self.draw_idle()
        elif event.button == 1 and len(self.xy):
            dx, dy = self.ax.transData.transform(self.xy).T
            distance = np.hypot(dx - event.x, dy - event.y)
            group = int(distance.argmin())
            if distance[group] <= 10 * self.device_pixel_ratio:
                self.picked.emit(group)

    def _zoom(self, event):
        if event.inaxes is not self.ax or self.groups is None:
            return
        for center, get, set_limits, full in (
            (event.xdata, self.ax.get_xlim, self.ax.set_xlim, self.full_x),
            (event.ydata, self.ax.get_ylim, self.ax.set_ylim, self.full_y),
        ):
            width = full[1] - full[0]
            lo, hi = get()
            target = np.clip(
                (hi - lo) * (0.7 if event.step > 0 else 1 / 0.7), width / 10000, width
            )
            left = center - target * (center - lo) / (hi - lo)
            left = np.clip(left, full[0], full[1] - target)
            set_limits(left, left + target)
        self.draw_idle()

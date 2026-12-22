"""Persistence diagram with a pickable upper band for essential intervals."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from qtpy.QtCore import Signal
from qtpy.QtWidgets import QSizePolicy

_COLORS = np.array([to_rgba("#8b9eb7"), to_rgba("#49d9c4")])
# Larger diagrams show this many points individually and the rest as a density.
DRAWN_POINTS = 3000
DENSITY_BINS = 160
_DENSITY = LinearSegmentedColormap.from_list(
    "cripser_density", [to_rgba("#33465a"), to_rgba("#a9bbd0")]
).with_extremes(bad=(0, 0, 0, 0))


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

    def plot_groups(self, groups, low, high, reference=None, limits=None):
        """Draw a diagram. The reference points of another run are not pickable."""
        self.groups = groups
        ax = self.ax
        ax.clear()
        if limits is not None:
            low, high = min(low, limits[0]), max(high, limits[1])
        span = high - low
        if span == 0:
            span = max(abs(low) * 0.1, 1)
        lower, upper = low - 0.075 * span, high + 0.075 * span
        self.xy = groups.points.copy()
        self.other = other = np.empty((0, 2)) if reference is None else reference.copy()
        essential = np.concatenate((self.xy, other))
        infinite = np.isinf(essential[:, 1])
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
            for points in (self.xy, other):
                points[np.isinf(points[:, 1]), 1] = band
            ax.axhline(upper, color="#7c8da5", linewidth=0.8)
            ticks = MaxNLocator(nbins=4).tick_values(lower, upper)
            ticks = ticks[(ticks > lower) & (ticks < upper)]
            ax.set_yticks([*ticks, band], [*(f"{v:.3g}" for v in ticks), "∞"])
        self.full_x = (lower, upper)
        self.full_y = (lower, upper + 0.19 * span if infinite.any() else upper)
        ax.set_xlim(self.full_x)
        ax.set_ylim(self.full_y)
        if not len(essential):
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
        self.dots = ax.scatter([], [], linewidths=0, zorder=3)
        self.density = None
        self.reference = ax.scatter(
            [],
            [],
            s=62 if len(other) < 80 else 26,
            marker="D",
            facecolor="none",
            edgecolors="#f2f5f8",
            linewidth=1,
            zorder=3.5,
        )
        self._choose_points()
        self.ring = ax.scatter(
            [], [], facecolor="none", edgecolors="#ffbb71", linewidth=1.6, zorder=4
        )

    def _longest_in_view(self, points):
        """Split the points in view into the ones to draw and the remaining ones."""
        if len(points) <= DRAWN_POINTS:
            return np.arange(len(points)), np.empty(0, dtype=np.intp)
        x, y = points.T
        (left, right), (bottom, top) = self.ax.get_xlim(), self.ax.get_ylim()
        inside = np.flatnonzero((left <= x) & (x <= right) & (bottom <= y) & (y <= top))
        if len(inside) <= DRAWN_POINTS:
            return inside, inside[:0]
        order = np.argpartition(x[inside] - y[inside], DRAWN_POINTS)
        return np.sort(inside[order[:DRAWN_POINTS]]), inside[order[DRAWN_POINTS:]]

    def _choose_points(self):
        """Draw every point in view, or the longest intervals above a density image."""
        if self.density is not None:
            self.density.remove()
            self.density = None
        self.drawn, rest = self._longest_in_view(self.xy)
        if len(rest):
            x, y = self.xy[rest].T
            (left, right), (bottom, top) = self.ax.get_xlim(), self.ax.get_ylim()
            columns = (x - left) * (DENSITY_BINS / (right - left))
            lines = (y - bottom) * (DENSITY_BINS / (top - bottom))
            cells = np.minimum(lines.astype(np.intp), DENSITY_BINS - 1) * DENSITY_BINS
            cells += np.minimum(columns.astype(np.intp), DENSITY_BINS - 1)
            counts = np.bincount(
                cells, weights=self.groups.counts[rest], minlength=DENSITY_BINS**2
            ).reshape(DENSITY_BINS, DENSITY_BINS)
            self.density = self.ax.imshow(
                np.log1p(np.ma.masked_equal(counts, 0)),
                origin="lower",
                extent=(left, right, bottom, top),
                aspect="auto",
                interpolation="nearest",
                cmap=_DENSITY,
                zorder=2,
            )
            # imshow resets the limits to its own extent.
            self.ax.set_xlim(left, right)
            self.ax.set_ylim(bottom, top)
        self.dots.set_offsets(self.xy[self.drawn])
        self.dots.set_sizes(self.sizes[self.drawn])
        self.reference.set_offsets(self.other[self._longest_in_view(self.other)[0]])

    def highlight(self, t, selected):
        birth, death = self.groups.points.T
        self.alive = alive = (birth <= t) & (t < death)
        self.dots.set_facecolor(_COLORS[alive[self.drawn].astype(np.int8)])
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
            self._view_changed()
        elif event.button == 1 and len(self.xy):
            dx, dy = self.ax.transData.transform(self.xy).T
            distance = np.hypot(dx - event.x, dy - event.y)
            # A point outside a zoomed view cannot be seen.
            (left, right), (bottom, top) = self.ax.get_xlim(), self.ax.get_ylim()
            x, y = self.xy.T
            distance[(x < left) | (x > right) | (y < bottom) | (y > top)] = np.inf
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
        self._view_changed()

    def _view_changed(self):
        if max(len(self.xy), len(self.other)) > DRAWN_POINTS:
            self._choose_points()
            self.dots.set_facecolor(_COLORS[self.alive[self.drawn].astype(np.int8)])
        self.draw_idle()

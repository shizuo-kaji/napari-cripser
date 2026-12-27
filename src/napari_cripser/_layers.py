"""Map NumPy endpoints to napari layers without changing the input image."""

from math import prod

import numpy as np
from napari.layers import Image, Points, Vectors
from napari.utils.colormaps import Colormap
from napari.utils.transforms import Affine

from ._analysis import is_lazy, sublevel, to_filtration, validate_image
from ._geometry import cycle_geometry

BIRTH_COLOR = "#31d9c4"
DEATH_COLOR = "#ffac58"
BAR_COLOR = "#e6a2ff"
# Marking more pairs hides the image and slows down the viewer.
MARKED_PAIRS = 10_000
# Reading a whole lazy volume needs an explicit decision above 4 GiB of float64.
LAZY_VOXELS = 2**29
MASK_COLORS = Colormap(
    colors=[[0, 0, 0, 0], [0.13, 0.54, 0.99, 1]],
    name="cripser_foreground",
)
MAP_COLORS = Colormap(
    colors=[[1, 0.2, 0.3, 0], [1, 0.2, 0.3, 0.75], [1, 0.85, 0.8, 1]],
    name="cripser_lifetimes",
)


def check_source(image, by_frame=False):
    if getattr(image, "rgb", False) or image.multiscale:
        raise ValueError("Choose a single-scale grayscale image or Labels layer.")
    validate_image(image.data)
    if is_lazy(image.data) and not by_frame and prod(image.data.shape) > LAZY_VOXELS:
        size = prod(image.data.shape) / 2**27
        raise ValueError(
            f"This lazy volume needs {size:,.0f} GiB. Crop it or load it into memory first."
        )


def current_section(viewer, image):
    """Hidden (array axis, index) pairs, or None for an unsupported view."""
    dims = viewer.dims
    offset = dims.ndim - image.ndim
    hidden = [i - offset for i in dims.not_displayed if i >= offset]
    if not hidden:
        return ()
    # A rotated or sheared volume may not have a well-defined data slice.
    linear = np.asarray(image.affine.linear_matrix)
    if (
        not np.allclose(image.rotate, np.eye(image.ndim))
        or not np.allclose(image.shear, 0)
        or not np.allclose(linear, np.diag(np.diag(linear)))
    ):
        return None
    position = image.world_to_data(dims.point)
    return tuple((axis, int(np.rint(position[axis]))) for axis in hidden)


def move_to(viewer, image, coords):
    section = current_section(viewer, image)
    if section and np.all(coords >= 0):
        offset = viewer.dims.ndim - image.ndim
        world = image.data_to_world(coords)
        viewer.dims.set_point(
            [axis + offset for axis, _ in section], [float(world[axis]) for axis, _ in section]
        )


def center_on(viewer, image, coords):
    """Move the camera to a pixel without changing the zoom."""
    offset = viewer.dims.ndim - image.ndim
    world = image.data_to_world(coords)
    camera = viewer.scene.camera
    center = list(camera.center)
    for i, axis in enumerate(reversed(viewer.dims.displayed), 1):
        if axis >= offset:
            center[-i] = float(world[axis - offset])
    camera.center = center


def _geometry(image):
    return {
        "scale": image.scale,
        "translate": image.translate,
        "rotate": image.rotate,
        "shear": image.shear,
        "affine": image.affine.affine_matrix,
        "units": image.units,
    }


def set_visible(layer, visible):
    # napari refreshes even when True is assigned to an already visible layer.
    if layer is not None and layer.visible != visible:
        layer.visible = visible


class _CycleGrid:
    """Use the image's sample bounds for napari sliders, even at T corners."""

    @property
    def _extent_data(self):
        # A point at -0.5 otherwise shifts the viewer's entire grid by half
        # a step. Keep the actual geometry intact, including outside corners.
        shape = np.asarray(self.metadata["grid_shape"])
        return np.stack((np.zeros(len(shape)), shape - 1))


class _CyclePoints(_CycleGrid, Points):
    _type_string = "points"


class _CycleVectors(_CycleGrid, Vectors):
    _type_string = "vectors"


class _Blocks(Image):
    """Sums over blocks of pixels, which can reach beyond the end of the image.

    The sliders and the initial zoom of the viewer still follow the image.
    """

    _type_string = "image"

    def _edges(self, margin):
        shape, block = (np.asarray(self.metadata[key]) for key in ("grid_shape", "block"))
        pixels = np.stack((np.zeros(len(shape)) - margin, shape - 1 + margin))
        return (pixels - (block - 1) / 2) / block

    @property
    def _extent_data(self):
        return self._edges(0)

    @property
    def _extent_data_augmented(self):
        return self._edges(0.5)


class Overlays:
    """Manage generated layers separately from user images and rectangles."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.markers = None
        self.mask = self.map = None
        self.wire = self.vertices = None
        self.births = self.deaths = self.bar = None
        self._plane = (None, None, None)

    def clear(self):
        for layer in (
            self.markers,
            self.mask,
            self.map,
            self.wire,
            self.vertices,
            self.births,
            self.deaths,
            self.bar,
        ):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.markers = self.mask = self.map = self.wire = self.vertices = None
        self.births = self.deaths = self.bar = None
        self._plane = (None, None, None)

    def _add(self, layer):
        active = self.viewer.layers.selection.active
        self.viewer.add_layer(layer)
        if active is not None and active in self.viewer.layers:
            self.viewer.layers.selection.active = active

    def _add_below(self, layer, *others):
        """Add an area below the given layers and all endpoints and cycles."""
        self._add(layer)
        layers = self.viewer.layers
        lines = self.markers, self.wire, self.vertices, self.births, self.deaths, self.bar
        places = [layers.index(other) for other in (*others, *lines) if other in layers]
        if places:
            layers.move(layers.index(layer), min(places))

    def mark(self, image, result, row):
        if row is None:
            set_visible(self.markers, False)
            return
        endpoints = result.in_layer(np.array([result.creators[row], result.destroyers[row]]))
        valid = np.all(endpoints >= 0, axis=1)
        data = endpoints[valid]
        colors = np.array([BIRTH_COLOR, DEATH_COLOR])[valid].tolist()
        symbols = np.array(["disc", "square"])[valid].tolist()
        roles = np.array(["creator", "destroyer"])[valid]
        if self.markers is None or self.markers not in self.viewer.layers:
            self.markers = Points(
                data,
                name="PH · Endpoints",
                size=1.2,
                canvas_size_limits=(16, 25),
                border_color="#10202c",
                border_width=0.075,
                face_color=colors,
                symbol=symbols,
                features={"role": roles},
                **_geometry(image),
            )
            self.markers.editable = False
            self._add(self.markers)
        else:
            self.markers.data = data
            self.markers.symbol = symbols
            self.markers.face_color = colors
            self.markers.features = {"role": roles}
            set_visible(self.markers, True)

    def _show_points(self, layer, image, data, **style):
        """Reuse one uniform layer, which stays fast with thousands of points."""
        if not len(data):
            set_visible(layer, False)
            return layer
        if layer is None or layer not in self.viewer.layers:
            layer = Points(data, border_color="#10202c", **style, **_geometry(image))
            layer.editable = False
            self._add(layer)
        else:
            layer.data = data
            layer.selected_data = set()
            set_visible(layer, True)
        return layer

    def mark_all(self, image, result, rows):
        """Mark the endpoints of the longest intervals among the given rows."""
        if len(rows) > MARKED_PAIRS:
            _, birth, death = result.pairs[rows, :3].T
            rows = rows[np.argpartition(birth - death, MARKED_PAIRS)[:MARKED_PAIRS]]
        creators = result.in_layer(result.creators[rows])
        destroyers = result.in_layer(result.destroyers[rows])
        style = {"size": 0.8, "canvas_size_limits": (5, 14), "border_width": 0.1, "opacity": 0.85}
        self.births = self._show_points(
            self.births,
            image,
            creators[np.all(creators >= 0, axis=1)],
            name="PH · All births",
            face_color=BIRTH_COLOR,
            symbol="disc",
            **style,
        )
        self.deaths = self._show_points(
            self.deaths,
            image,
            destroyers[np.all(destroyers >= 0, axis=1)],
            name="PH · All deaths",
            face_color=DEATH_COLOR,
            symbol="square",
            **style,
        )
        return len(rows)

    def mark_bar(self, image, endpoints):
        """Mark the pixels that start and end a time bar on their own frames."""
        if not endpoints:
            set_visible(self.bar, False)
            return
        roles, points = zip(*endpoints, strict=True)
        symbols = ["disc" if role == "start" else "square" for role in roles]
        data = np.array(points, dtype=float)
        if self.bar is None or self.bar not in self.viewer.layers:
            self.bar = Points(
                data,
                name="PH · Time bar",
                size=1.6,
                canvas_size_limits=(20, 32),
                face_color="transparent",
                border_color=BAR_COLOR,
                border_width=0.1,
                symbol=symbols,
                features={"role": roles},
                **_geometry(image),
            )
            self.bar.editable = False
            self._add(self.bar)
        else:
            self.bar.data = data
            self.bar.symbol = symbols
            self.bar.features = {"role": roles}
            set_visible(self.bar, True)

    def _read_plane(self, image, result, slices):
        """Keep the filtration of one plane while only the threshold moves."""
        owner, index, f = self._plane
        if owner is result and index == slices:
            return f
        if result.field is not None:
            # EDT is computed on the whole spatial array, never on a 2D crop.
            field = result.field if result.frame is None else result.field[np.newaxis]
            inner = slices if result.frame is None else (slice(None), *slices[1:])
            f = field[inner]
        elif result.mode == "binary":
            f = np.asarray(image.data[slices]) != result.options.label
        else:
            f = to_filtration(image.data[slices], result.mode)
        self._plane = (result, slices, f)
        return f

    def show_mask(self, image, result, level, enabled):
        """Compute at most one plane. Singleton axes keep it in world space."""
        dims = self.viewer.dims
        section = current_section(self.viewer, image)
        if (
            not enabled
            or dims.ndisplay != 2
            or section is None
            or len(section) != image.ndim - 2
            or (result.frame is not None and dict(section).get(0) != result.frame)
            or any(not 0 <= index < image.data.shape[axis] for axis, index in section)
            or not len(result.pairs)
        ):
            set_visible(self.mask, False)
            return
        slices = [slice(None)] * image.ndim
        translate = np.array(image.translate, dtype=float)
        for axis, index in section:
            slices[axis] = slice(index, index + 1)
            translate[axis] += index * image.scale[axis]

        try:
            f = self._read_plane(image, result, tuple(slices))
        except Exception:
            # Do not repeat a failed read of a lazy source for every threshold.
            self._plane = (result, tuple(slices), None)
            set_visible(self.mask, False)
            raise
        if f is None:
            set_visible(self.mask, False)
            return
        mask = sublevel(f, level).astype(np.uint8)

        if self.mask is None or self.mask not in self.viewer.layers:
            geometry = _geometry(image)
            geometry["translate"] = translate
            self.mask = Image(
                mask,
                name="PH · Threshold",
                colormap=MASK_COLORS,
                opacity=0.42,
                contrast_limits=(0, 1),
                rgb=False,
                metadata={"cripser_mask": True},
                **geometry,
            )
            self._add_below(self.mask, self.map)
        else:
            if not np.array_equal(self.mask.translate, translate):
                self.mask.translate = translate
            self.mask.data = mask
            set_visible(self.mask, True)

    def show_map(self, image, sums, block):
        """Place each block on the center of its pixels, ``block`` along each axis."""
        peak = float(sums.max())
        if self.map in self.viewer.layers:
            if np.array_equal(self.map.metadata["block"], block):
                self.map.data = sums
                if peak > 0:
                    # Smaller limits alone would keep the wide range of their slider.
                    self.map.contrast_limits_range = self.map.contrast_limits = (0, peak)
                set_visible(self.map, peak > 0)
                return
            self.viewer.layers.remove(self.map)
        if not peak > 0:
            return
        geometry = _geometry(image)
        to_parent = Affine(**{k: geometry[k] for k in ("scale", "translate", "rotate", "shear")})
        geometry["scale"] = np.multiply(image.scale, block)
        geometry["translate"] = to_parent((np.asarray(block) - 1) / 2)
        self.map = _Blocks(
            sums,
            name="PH · Lifetime map",
            colormap=MAP_COLORS,
            contrast_limits=(0, peak),
            rgb=False,
            metadata={"cripser_mask": True, "grid_shape": image.data.shape, "block": block},
            **geometry,
        )
        self._add_below(self.map)

    def hide_cycle(self):
        for layer in (self.wire, self.vertices):
            set_visible(layer, False)

    def draw_cycle(self, image, result, row, section):
        lines, points = cycle_geometry(result, row, section)
        if len(lines):
            if self.wire is None or self.wire not in self.viewer.layers:
                self.wire = _CycleVectors(
                    lines,
                    metadata={"grid_shape": image.data.shape},
                    name="PH · Cycle edges",
                    vector_style="line",
                    edge_color="#fdda4b",
                    opacity=1,
                    edge_width=min(1.5, max(0.06, max(result.shape) / 220)),
                    **_geometry(image),
                )
                self._add(self.wire)
            else:
                self.wire.data = lines
                set_visible(self.wire, True)
        else:
            set_visible(self.wire, False)
        if len(points):
            if self.vertices is None or self.vertices not in self.viewer.layers:
                self.vertices = _CyclePoints(
                    points,
                    metadata={"grid_shape": image.data.shape},
                    name="PH · Cycle intersections",
                    size=0.7,
                    canvas_size_limits=(7, 15),
                    face_color="#fdda4b",
                    border_width=0,
                    **_geometry(image),
                )
                self.vertices.editable = False
                self._add(self.vertices)
            else:
                self.vertices.data = points
                set_visible(self.vertices, True)
        else:
            set_visible(self.vertices, False)
        return bool(len(lines) or len(points))

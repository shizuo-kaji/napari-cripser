"""Map NumPy endpoints to napari layers without changing the input image."""

import numpy as np
from napari.layers import Image, Points, Vectors
from napari.utils.colormaps import Colormap

from ._analysis import to_filtration, validate_image
from ._geometry import cycle_geometry

BIRTH_COLOR = "#31d9c4"
DEATH_COLOR = "#ffac58"
MASK_COLORS = Colormap(
    colors=[[0, 0, 0, 0], [0.13, 0.54, 0.99, 1]],
    name="cripser_foreground",
)


def check_source(image):
    if getattr(image, "rgb", False) or image.multiscale:
        raise ValueError("Choose a single-scale grayscale image or Labels layer.")
    validate_image(image.data)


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


class Overlays:
    """Manage generated layers separately from user images and rectangles."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.markers = None
        self.mask = None
        self.wire = self.vertices = None

    def clear(self):
        for layer in (self.markers, self.mask, self.wire, self.vertices):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.markers = self.mask = self.wire = self.vertices = None

    def _add(self, layer):
        active = self.viewer.layers.selection.active
        self.viewer.add_layer(layer)
        if active is not None and active in self.viewer.layers:
            self.viewer.layers.selection.active = active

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

        if result.field is not None:
            # EDT is computed on the whole spatial array, never on a 2D crop.
            field = result.field if result.frame is None else result.field[np.newaxis]
            if result.frame is not None:
                slices[0] = slice(None)
            f = field[tuple(slices)]
        elif result.mode == "binary":
            f = image.data[tuple(slices)] != result.options.label
        else:
            f = to_filtration(image.data[tuple(slices)], result.mode)
        mask = (f <= level).astype(np.uint8)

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
            self._add(self.mask)
            if self.markers is not None and self.markers in self.viewer.layers:
                layers = self.viewer.layers
                layers.move(layers.index(self.mask), layers.index(self.markers))
        else:
            if not np.array_equal(self.mask.translate, translate):
                self.mask.translate = translate
            self.mask.data = mask
            set_visible(self.mask, True)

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

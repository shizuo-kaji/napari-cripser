"""Map NumPy endpoints to napari layers without changing the input image."""

import numpy as np
from napari.layers import Image, Points
from napari.utils.colormaps import Colormap

from ._analysis import to_filtration, validate_image

BIRTH_COLOR = "#31d9c4"
DEATH_COLOR = "#ffac58"
MASK_COLORS = Colormap(
    colors=[[0, 0, 0, 0], [0.13, 0.54, 0.99, 1]],
    name="cripser_foreground",
)


def check_source(image):
    if image.rgb or image.multiscale:
        raise ValueError("Choose a single-scale grayscale image or probability map.")
    validate_image(image.data)


def current_plane(viewer, image):
    """Return (local array axis, index) for an axis-aligned 3D slice."""
    dims = viewer.dims
    if image.ndim != 3 or dims.ndisplay != 2:
        return None
    offset = dims.ndim - image.ndim
    hidden = [i - offset for i in dims.not_displayed if i >= offset]
    if len(hidden) != 1:
        return None

    # For oblique planes a fixed world coordinate does not select one array plane.
    linear = np.asarray(image.affine.linear_matrix)
    if (
        not np.allclose(image.rotate, np.eye(3))
        or not np.allclose(image.shear, 0)
        or not np.allclose(linear, np.diag(np.diag(linear)))
    ):
        return None
    axis = hidden[0]
    position = image.world_to_data(dims.point)
    return axis, int(np.rint(position[axis]))


def move_to(viewer, image, coords):
    plane = current_plane(viewer, image)
    if plane is not None and np.all(coords >= 0):
        axis = plane[0]
        viewer_axis = axis + viewer.dims.ndim - image.ndim
        viewer.dims.set_point(viewer_axis, float(image.data_to_world(coords)[axis]))


def _geometry(image):
    return {
        "scale": image.scale,
        "translate": image.translate,
        "rotate": image.rotate,
        "shear": image.shear,
        "affine": image.affine.affine_matrix,
        "units": image.units,
    }


class Overlays:
    """Own only the two layers created by this dock."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.markers = None
        self.mask = None

    def clear(self):
        for layer in (self.markers, self.mask):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.markers = self.mask = None

    def _add(self, layer):
        active = self.viewer.layers.selection.active
        self.viewer.add_layer(layer)
        if active is not None and active in self.viewer.layers:
            self.viewer.layers.selection.active = active

    def mark(self, image, result, row):
        if row is None:
            if self.markers is not None:
                self.markers.visible = False
            return
        endpoints = np.array([result.creators[row], result.destroyers[row]])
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
            self.markers.visible = True

    def show_mask(self, image, mode, level, enabled):
        """Compute at most one plane. A singleton axis keeps it in world space."""
        plane = current_plane(self.viewer, image)
        visible = enabled and self.viewer.dims.ndisplay == 2
        if image.ndim == 3:
            visible = visible and plane is not None and 0 <= plane[1] < image.data.shape[plane[0]]
        else:
            visible = visible and set(self.viewer.dims.displayed) == {
                self.viewer.dims.ndim - 2,
                self.viewer.dims.ndim - 1,
            }
        if not visible:
            if self.mask is not None:
                self.mask.visible = False
            return

        section = [slice(None)] * image.ndim
        translate = np.array(image.translate, dtype=float)
        if plane is not None:
            axis, index = plane
            section[axis] = slice(index, index + 1)
            translate[axis] += index * image.scale[axis]
        src = image.data[tuple(section)]
        mask = (to_filtration(src, mode) <= level).astype(np.uint8)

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
            self.mask.translate = translate
            self.mask.data = mask
            self.mask.visible = True

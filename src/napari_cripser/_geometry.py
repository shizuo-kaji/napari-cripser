"""Geometry of regions for endpoint queries and of cubical cycle cells."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from matplotlib.path import Path


def parallelogram(corner, edges, ellipse=False):
    """Test points against a rectangle or the ellipse in it. The boundary counts."""
    inverse = np.linalg.pinv(edges)

    def area(points):
        uv = (points - corner) @ inverse
        if ellipse:
            return np.sum((2 * uv - 1) ** 2, axis=1) <= 1 + 1e-7
        return np.all((uv >= -1e-7) & (uv <= 1 + 1e-7), axis=1)

    return area


def _polygon(vertices):
    """Test points against a polygon in its plane, or return None if it has no area."""
    center = vertices.mean(axis=0)
    _, sizes, directions = np.linalg.svd(vertices - center, full_matrices=False)
    if len(sizes) < 2 or sizes[1] <= 1e-6 * sizes[0]:
        return None
    plane = directions[:2].T
    corners = (vertices - center) @ plane
    outline = Path(np.vstack((corners, corners[:1])), closed=True)
    width = 1e-7 * sizes[0]

    def area(points):
        flat = (points - center) @ plane
        # The boundary counts. The sign that adds it depends on the orientation.
        return outline.contains_points(flat, radius=width) | outline.contains_points(
            flat, radius=-width
        )

    return area


def _nonzero(labels):
    """Test points against the nonzero pixels of a segmentation."""

    def area(points):
        # np.rint would round halves to even numbers and favor every other pixel.
        index = np.floor(points + 0.5).astype(np.intp)
        inside = np.all((index >= 0) & (index < labels.shape), axis=1)
        inside[inside] = labels[tuple(index[inside].T)] != 0
        return inside

    return area


@dataclass(eq=False)
class Region:
    """A union of areas in the data coordinates of a Shapes or Labels layer.

    An area extends along the axes that it does not use.
    """

    linear: np.ndarray
    origin: np.ndarray
    areas: list

    @classmethod
    def from_layer(cls, image, layer):
        # Both layers can have their own origin, scale and affine. Sample the
        # affine map only at a basis, then apply it to all endpoints in NumPy.
        basis = np.vstack([np.zeros(image.ndim), np.eye(image.ndim)])
        mapped = np.array([layer.world_to_data(image.data_to_world(p)) for p in basis])
        origin = mapped[0]
        areas = []
        if not hasattr(layer, "shape_type"):
            return cls(mapped[1:] - origin, origin, [_nonzero(layer.data)])
        for kind, vertices in zip(layer.shape_type, layer.data, strict=True):
            vertices = np.asarray(vertices, dtype=float)
            if kind in ("rectangle", "ellipse"):
                edges = vertices[[1, 3]] - vertices[0]
                if np.linalg.matrix_rank(edges) == 2:
                    areas.append(parallelogram(vertices[0], edges, kind == "ellipse"))
            elif kind == "polygon" and (area := _polygon(vertices)) is not None:
                areas.append(area)
        return cls(mapped[1:] - origin, origin, areas)

    def contains(self, points):
        points = points @ self.linear + self.origin
        hit = np.zeros(len(points), dtype=bool)
        for area in self.areas:
            hit |= area(points)
        return hit


# CubicalRipser src/cubical_cells.h, indexed by cell dimension and type.
# A type is the set of spanned axes, not the dimension of the interval.
_AXES = (
    ((),),
    ((0,), (1,), (2,), (3,)),
    ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)),
    ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
)


def cycle_geometry(result, row, section=()):
    """Wireframe of a generator at birth, sliced in the image's index space.

    Return napari vectors (origin, direction) and isolated intersections.
    T cells live on pixel boundaries. A face exactly between two adjacent
    slices is visible from either one.
    """
    cells = np.asarray(result.cycles[row], dtype=np.int64)
    dim = int(result.pairs[row, 0])
    rank = len(result.shape)
    offset = int(result.frame is not None)
    ndim = rank + offset
    anchors = result.in_layer(cells[:, :rank]).astype(float)
    if result.construction == "T":
        anchors[:, offset:] -= 0.5
    basis = np.eye(ndim)
    fixed = dict(section)
    segments, dots = [], []
    for kind in np.unique(cells[:, -1]):
        axes = [a + offset for a in _AXES[dim][kind]]
        starts = anchors[cells[:, -1] == kind]
        for axis, index in section:
            if axis in axes:
                keep = (starts[:, axis] <= index) & (index <= starts[:, axis] + 1)
            else:
                keep = np.abs(starts[:, axis] - index) <= 0.5
            starts = starts[keep]
            starts[:, axis] = index
        if len(starts) == 0:
            continue
        free = [a for a in axes if a not in fixed]
        if not free:
            dots.append(starts)
        # A sliced square contributes four edges, a cube contributes twelve.
        for axis in free:
            other = [a for a in free if a != axis]
            for corner in product((0, 1), repeat=len(other)):
                start = starts.copy()
                if other:
                    start[:, other] += corner
                direction = np.broadcast_to(basis[axis], start.shape)
                segments.append(np.stack([start, direction], axis=1))

    lines = np.unique(np.concatenate(segments), axis=0) if segments else np.empty((0, 2, ndim))
    points = np.unique(np.concatenate(dots), axis=0) if dots else np.empty((0, ndim))
    return lines, points

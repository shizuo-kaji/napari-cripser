"""Geometry of rectangular endpoint queries and cubical cycle cells."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Rectangles:
    """Map image indices into the unit squares of a napari Shapes layer."""

    maps: list

    @classmethod
    def from_layer(cls, image, shapes):
        # Both layers can have their own origin, scale and affine. Sample the
        # affine map only at a basis, then apply it to all endpoints in NumPy.
        basis = np.vstack([np.zeros(image.ndim), np.eye(image.ndim)])
        mapped = np.array([shapes.world_to_data(image.data_to_world(p)) for p in basis])
        origin = mapped[0]
        linear = mapped[1:] - origin
        maps = []
        for kind, vertices in zip(shapes.shape_type, shapes.data, strict=True):
            if kind != "rectangle":
                continue
            vertices = np.asarray(vertices, dtype=float)
            edges = vertices[[1, 3]] - vertices[0]
            if np.linalg.matrix_rank(edges) < 2:
                continue
            inv = np.linalg.pinv(edges)
            maps.append((linear @ inv, (origin - vertices[0]) @ inv))
        return cls(maps)

    def contains(self, points):
        # The rectangle extends along omitted axes. Boundary pixels count.
        hit = np.zeros(len(points), dtype=bool)
        for transform, offset in self.maps:
            uv = points @ transform + offset
            hit |= np.all((uv >= -1e-7) & (uv <= 1 + 1e-7), axis=1)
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

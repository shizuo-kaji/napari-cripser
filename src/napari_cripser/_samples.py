"""Small deterministic examples generated locally, with no data downloads."""

import numpy as np


def same_dice():
    """A boundary notch and two interior holes at a probability cutoff of 0.5."""
    target = np.zeros((7, 7), dtype=bool)
    target[1:6, 1:6] = True
    layers = []
    for name, pixel, score in (
        ("Boundary notch", (1, 3), 0.05),
        ("Short-lived hole", (3, 3), 0.49),
        ("Long-lived hole", (3, 3), 0.05),
    ):
        p = np.where(target, 0.95, 0.05)
        p[pixel] = score
        mask = p >= 0.5
        dice = 2 * (mask & target).sum() / (mask.sum() + target.sum())
        layers.append(
            (
                p,
                {
                    "name": name,
                    "metadata": {"napari_cripser": {"dice": float(dice)}},
                    "contrast_limits": (0, 1),
                    "visible": len(layers) == 2,
                    "rgb": False,
                },
                "image",
            )
        )
    return layers


def two_loops():
    """Two disjoint dark rings close and fill at identical levels."""
    y, x = np.ogrid[-32:33, -62:63]
    radius = np.hypot(y, np.abs(x) - 30)
    # A flat minimum keeps the digitized ring connected. The center fills last.
    image = np.clip((np.abs(radius - 18) - 1) / 17, 0, 1)
    return [(image, {"name": "Two loops", "rgb": False}, "image")]

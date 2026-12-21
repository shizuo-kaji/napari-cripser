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


def changing_labels():
    """Seven frames with zero, one, two, three, two, one and zero holes."""
    y, x = np.ogrid[-24:25, -44:45]
    labels = np.zeros((7, 49, 89), dtype=np.uint8)
    for t, count in enumerate((0, 1, 2, 3, 2, 1, 0)):
        labels[t, 4:-4, 4:-4] = 1
        for i in range(count):
            labels[t, (x - (i - 1) * 23) ** 2 + y**2 <= (9 - 2 * i) ** 2] = 0
        labels[t, :3, 8:12] = 2
    return [
        (
            labels,
            {
                "name": "Changing labels",
                "axis_labels": ("time", "y", "x"),
                "metadata": {"cripser_time": True},
            },
            "labels",
        )
    ]


def cavities():
    """Two 3D peaks close at different times in a small 4D image."""
    z, y, x = np.ogrid[-5:6, -6:7, -12:13]
    left = np.maximum(0, 4 - np.sqrt(z**2 + y**2 + (x + 6) ** 2))
    right = np.maximum(0, 3 - np.sqrt(z**2 + y**2 + (x - 6) ** 2))
    data = np.stack(
        [np.maximum(a * left, b * right) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))]
    )
    return [
        (
            data,
            {"name": "Changing cavities", "rgb": False, "axis_labels": ("time", "z", "y", "x")},
            "image",
        )
    ]

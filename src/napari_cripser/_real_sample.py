"""An editable threshold example from the CC0 eye photograph in scikit-image."""

import numpy as np
from scipy import ndimage as ndi


def real_vessels():
    """Show a single diagonal contact that changes the loop count between V and T."""
    from skimage.data import retina

    # Work in the green channel at the original resolution. Use a local
    # background so that vessels stay dark across the illumination gradient.
    green = retina()[123:453, 247:667, 1].astype(float)
    contrast = ndi.gaussian_filter(green, 2.5) - ndi.gaussian_filter(green, 20)
    image = contrast[::3, ::3].copy()

    # Isolate the largest 8-connected foreground component. No pixels are
    # hand-painted. The critical diagonal is already present in the data.
    components, _ = ndi.label(image <= -12, structure=np.ones((3, 3), dtype=bool))
    largest = 1 + np.argmax(np.bincount(components.ravel())[1:])
    mask = (components == largest).astype(np.uint8)

    source = {
        "source_image": "Fundus photograph of normal left eye, Mikael Häggström (2012)",
        "source_license": "CC0-1.0",
        "source_url": "https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg",
    }
    return [
        (
            image,
            {
                "name": "Retina contrast",
                "rgb": False,
                "contrast_limits": (-30, 25),
                "metadata": source,
            },
            "image",
        ),
        (
            mask,
            {
                "name": "Vessel mask",
                "opacity": 0.55,
                "metadata": {**source, "threshold": -12},
            },
            "labels",
        ),
    ]

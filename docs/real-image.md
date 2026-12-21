# One pixel changes the loop count

Can an apparent loop in a vessel mask depend on whether two pixels touch
at a corner? Explore a crop of an eye photograph, then use the intensity
diagram to find a one-pixel edit. This is an exercise in digital topology.
The mask comes from a threshold and has no clinical annotation.

[Watch the 60-second walkthrough](retina.mp4) (MP4, English captions).

![The yellow cycle follows the only loop in the thresholded vessel mask with diagonal connectivity.](retina.png)

## Try it in napari

Open **File → Open Sample → CubicalRipser Explorer → Retinal vessels
(image + labels)**. Two aligned layers appear. **Retina contrast** is a
grayscale image derived from the photograph. **Vessel mask** is an editable
Labels layer.

1. Select **Vessel mask** in the dock. Keep ID **1**, **Binary label**
   and **T**. Enable **Compute cycles** and click **Compute PH**.
   Choose H₁. At `t = 0.5`, the mask has one loop. Follow its yellow cycle.
2. Switch to **V** and compute again. The loop disappears. V connects
   pixels through shared sides. T also connects them at corners.
3. Select **Retina contrast** in the dock, use **Dark first** and **V**,
   then compute. Set **Min lifetime** to **40**. The longest H₁ interval
   remains. Enter `-12` for **t**, then click **Set t** beside **Birth**.
   The loop closes near `-11.05`. Zoom in on the teal circle at row **81**,
   column **30**. In the contrast image, this pixel joins two sides of
   the gap.
4. Select **Vessel mask** in both the dock and napari's layer list.
   Set **Binary label**, ID **1** and **V** again. Enable **Compute
   cycles** to see the new loop. With a brush size of
   **1**, paint the pixel at `(81, 30)`. Click **Compute PH**.
   The mask now contains one loop under V as well. Undo the stroke
   in napari and recompute to return to the starting mask.

Coordinates are zero-based and given as `(row, column)`. The 2 × 2 block at
rows 80–81 and columns 29–30 explains the change. The new pixel is the
lower-right entry.

```text
Before   After
0 1      0 1
1 0      1 1
```

| Mask at t = 0.5 | H₁ count with V | H₁ count with T |
| --- | ---: | ---: |
| Original | 0 | 1 |
| After painting (81, 30) | 1 | 1 |

Use the **contrast** diagram to locate this contact. In the binary mask,
many pixels enter together. Its birth marker may be far from the edited
pixel. A change in topology alone cannot establish whether a connection
is anatomically correct.

## Reproduce the measurement

The sample takes the green channel of `skimage.data.retina()` at
`[123:453, 247:667]`. It subtracts a Gaussian background (σ = 20 pixels)
from the smoothed crop (σ = 2.5 pixels), then samples every third row and
column. Dark vessels have negative contrast. The mask retains the largest
8-connected component at contrast ≤ −12. The image diagram uses the whole
110 × 140 contrast field, so its threshold preview includes smaller
components as well.

```python
import cripser
import numpy as np
from napari_cripser._real_sample import real_vessels

(image, _, _), (mask, _, _) = real_vessels()
p = cripser.compute_ph(image, filtration="V", maxdim=1)
loops = p[p[:, 0] == 1]
loop = loops[np.argmax(loops[:, 2] - loops[:, 1])]
row, col = map(int, loop[3:5])
print(loop[1:3], (row, col))  # approximately [-11.05, 30.31], (81, 30)

edited = mask.copy()
edited[row, col] = 1
for data in (mask, edited):
    for construction in ("V", "T"):
        pairs = cripser.compute_ph(
            (data != 1).astype(float), filtration=construction, maxdim=1
        )
        alive = (pairs[:, 1] <= 0.5) & (0.5 < pairs[:, 2])
        print(construction, np.count_nonzero((pairs[:, 0] == 1) & alive))
```

## Source and rights

Mikael Häggström, [*Fundus photograph of normal left eye*](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg)
(2012), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The photograph is bundled with [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.retina).
The plugin generates both layers locally. Its MIT license covers the sample
code. The source photograph retains its CC0 dedication.

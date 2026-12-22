# Connectivity and loop counts in a vessel mask

The number of loops in a binary mask can depend on whether pixels that touch
only at a corner are considered connected. This tutorial examines such a case
in a crop of a retinal photograph. The persistence diagram of the underlying
intensity image is used to locate the contact, and a one-pixel edit of the mask
then changes the loop count. The mask is obtained by thresholding and has no
clinical annotation. The example concerns digital topology only.

A [60-second video](retina.mp4) shows the same steps (MP4, English captions).

![Thresholded vessel mask with diagonal connectivity. The yellow cycle follows its only loop.](retina.png)

## Steps in napari

Open **File → Open Sample → CubicalRipser Explorer → Retinal vessels
(image + labels)**. Two aligned layers appear. **Retina contrast** is a
grayscale image derived from the photograph, and **Vessel mask** is an editable
Labels layer.

1. Select **Vessel mask** in the dock. Keep ID **1**, **Binary label**
   and **T**. Enable **Compute cycles**, click **Compute PH** and choose H₁.
   At `t = 0.5`, the mask has one loop, which the yellow cycle follows.
2. Switch to **V** and compute again. The loop is no longer present, since V
   connects pixels only through shared sides, while T also connects them at
   corners.
3. Select **Retina contrast** in the dock, use **Dark first** and **V**,
   and compute. Set **Min lifetime** to **40**, which leaves only the longest
   H₁ interval. Enter `-12` for **t**, then click **Set t** beside **Birth**.
   The loop closes near `-11.05`. The teal circle lies at row **81**, column
   **30**. In the contrast image, this pixel joins the two sides of the gap.
4. Select **Vessel mask** in both the dock and napari's layer list.
   Set **Binary label**, ID **1** and **V** again, and enable **Compute
   cycles** to display the new loop. With a brush size of **1**, paint the
   pixel at `(81, 30)` and click **Compute PH**. The mask now contains one
   loop under V as well. Under **Compare**, the result of step 2 can be chosen
   as the reference, which shows β₁ as 1 vs 0. To return to the original mask,
   undo the stroke in napari and compute again.

Coordinates are zero-based and given as `(row, column)`. The change can be seen
in the 2 × 2 block at rows 80–81 and columns 29–30, where the new pixel is the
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

The contact is located with the diagram of the **contrast** image rather than
that of the mask. In a binary mask many pixels enter at the same value, and the
birth marker may be far from the edited pixel. A change in topology does not by
itself establish whether a connection is anatomically correct.

## Reproduce the measurement

The sample takes the green channel of `skimage.data.retina()` at
`[123:453, 247:667]`. A Gaussian background (σ = 20 pixels) is subtracted
from the smoothed crop (σ = 2.5 pixels), and every third row and column is
retained. Dark vessels have negative contrast. The mask is the largest
8-connected component at contrast ≤ −12. The image diagram is computed from
the whole 110 × 140 contrast field, so its threshold preview also includes
smaller components.

```python
import napari_cripser as nc

layers = nc.load_sample("real-vessels")
image, mask = layers["Retina contrast"], layers["Vessel mask"]

result = nc.analyze(image, "dark", "V")
(loop,) = result.select(1, minimum=40)
row, col = map(int, result.creators[loop])
print(result.pairs[loop, 1:3], (row, col))  # approximately [-11.05, 30.31], (81, 30)

edited = mask.copy()
edited[row, col] = 1
for data in (mask, edited):
    for construction in ("V", "T"):
        betti = nc.analyze(data, "binary", construction, label=1).betti(0.5)
        print(construction, betti[1])
```

## Source and rights

Mikael Häggström, [*Fundus photograph of normal left eye*](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg)
(2012), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The photograph is bundled with [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.retina).
The plugin generates both layers locally. The sample code is covered by the
plugin's MIT license, and the source photograph retains its CC0 dedication.

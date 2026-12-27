# CubicalRipser Explorer

CubicalRipser Explorer is a [napari](https://napari.org/) plugin for examining
the persistent homology of images and segmentations. It computes persistence
diagrams with [CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/)
and links each point to the pixels or voxels where the corresponding connected
component, loop or cavity appears and disappears. Representative cycles can be
displayed on the image, results can be compared with earlier ones, and changes
over time can be summarized with zigzag barcodes. A curve of the living
intervals helps to choose a threshold, and drawn shapes or a painted mask select
a region. A map shows where long intervals are concentrated in a noisy image or
volume. For segmentations, the plugin lists the Betti numbers of all labels.

![A loop of a retinal vessel mask, drawn in yellow in the napari viewer, with its persistence diagram in the dock.](https://shizuo-kaji.github.io/napari-cripser/images/retina.png)

The [website](https://shizuo-kaji.github.io/napari-cripser/) contains an
interactive diagram of this image, a tutorial and the manual.

## Installation

The plugin requires Python 3.11 or later and should be installed in the same
environment as napari. In a new environment, first install napari with one Qt
binding, for example with `python -m pip install "napari[pyqt6]"`.

```sh
python -m pip install napari-cripser
python -m napari -w napari-cripser
```

If napari was already running, restart it. The dock is available from
**Plugins → CubicalRipser Explorer**.

## Examples

**Try Same Dice** opens three probability maps whose masks have the same Dice
score. One has a boundary notch, and the other two have holes with different
lifetimes. Select a map in the dock and click **Compute PH** to see its
diagram. **Compare** overlays the diagram of an earlier result. **Set t** beside
Death moves the threshold to the value at which the selected hole is filled.

Further examples are listed under **File → Open Sample → CubicalRipser
Explorer**. **Retinal vessels** shows how a small edit to a segmentation
changes its loop count. **Same counts, different histories** contains two
movies with identical loop counts and different zigzag barcodes.

## Scope

The plugin accepts single-scale Image and Labels layers in two to four
dimensions, backed by NumPy or lazy arrays. Cycle and zigzag computations are
optional and can require substantial memory. The computations can also be called
from Python scripts. The
[manual](https://shizuo-kaji.github.io/napari-cripser/manual.html) describes the
controls, data conventions and CSV output.

The plugin code is distributed under the MIT license.

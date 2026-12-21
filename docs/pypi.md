# CubicalRipser Explorer

Explore connected components, loops and cavities in [napari](https://napari.org/).
Click the persistence diagram to see where a feature appears and disappears.
Inspect a representative cycle, compare thresholds or follow changes over time.

## Install and open

Use Python 3.11 or later in the same environment as napari. For a fresh
environment, install one Qt binding with napari first, for example
`python -m pip install "napari[pyqt6]"`.

```sh
python -m pip install napari-cripser
python -m napari -w napari-cripser
```

In an existing viewer, restart napari and select **Plugins → CubicalRipser Explorer**.

## Try it in a minute

Click **Try Same Dice**. Three probability maps have the same Dice score.
One has a boundary notch and the others have holes of different lifetimes.
Switch maps and choose **Compute PH**. Click **Set t** beside Death to
see the selected hole fill.

In **File → Open Sample → CubicalRipser Explorer**, try **Retinal vessels**
to edit a segmentation or **Same counts, different histories** to compare
two movies with identical loop counts and different zigzag barcodes.

The plugin uses [CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/).
It supports single-scale NumPy images and Labels in two to four dimensions.
Cycle and zigzag computations are optional and can require substantial memory.
See the [illustrated guide](https://github.com/shizuo-kaji/napari-cripser#readme)
for GUI controls, data conventions and CSV output.

The plugin code is distributed under the MIT license.

# CubicalRipser Explorer

Click a persistence diagram point to find the pixels or voxels where a
component, loop or void appears and disappears. Explore 2D images, 3D volumes
and probability maps in [napari](https://napari.org/) using
[CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/).

![Two loops have the same interval. The first pair of endpoints is selected in napari.](docs/explorer.png)

## Try it locally

This plugin is in development. From a clone of this repository, use a Python
3.11+ environment with napari and a Qt binding installed.

```sh
python -X utf8 -m pip install .
python -X utf8 -m napari -w napari-cripser
```

For a fresh environment, install `"napari[pyqt6]"` or `"napari[pyside6]"`
with pip first. Use a single Qt binding in each environment.

If napari is already running, restart it after installation and open
**Plugins → CubicalRipser Explorer**. Both examples work offline.

* **Try Same Dice** opens three probability maps and analyzes the last one.
  Choose a different map in the dock and click **Compute PH**. At a probability
  cutoff of 0.5, each mask differs from the target square by one pixel.
  The Dice score is 0.9796 in all three cases. The notch has no loop, while
  the holes have lifetimes 0.46 and 0.90. Click **Set t** next to Death
  to see a hole fill. [Explore the example in a browser](https://shizuo-kaji.github.io/CubicalRipser/#dice).
* In **File → Open Sample**, choose **Two loops, one diagram point** under
  CubicalRipser Explorer. Click **Compute PH**. Both loops have the interval
  `[0, 1)`. Use the arrows below the diagram to visit each pair of locations.

## Explore your data

1. Choose a finite, single-scale NumPy **Image** in the dock. A rank-3 array
   is treated as a full spatial volume. Extract a channel or time point before
   loading a multichannel image or time series. RGB, Labels and lazy arrays are
   unsupported.
2. Pick the order of pixel values and the construction. **V** connects face
   neighbors (4 in 2D, 6 in 3D). **T** includes diagonals (8 or 26).
   Click **Compute PH** to run a single background computation over F₂.
3. Choose H₀ (components), H₁ (loops) or H₂ (3D voids) and adjust **Min lifetime**.
   A larger dot represents more intervals with the same birth and death.
   Scroll over the diagram to zoom. Double-click to reset.
4. Click a point. The teal circle and orange square mark the creator and
   destroyer in the original array. Ties can give several possible locations.
   The markers identify endpoints and do not trace a representative cycle.
   An interval in the ∞ band has no destroyer.
5. Move **t** to highlight intervals satisfying `birth ≤ t < death` in teal
   and preview `f ≤ t` in blue. The **Set t** buttons use the exact endpoint
   values even when the displayed numbers are rounded.

| Mode | Diagram and slider use | Mask includes |
| --- | --- | --- |
| Dark first | f = I | I ≤ t |
| Bright first | f = −I | I ≥ −t |
| Probability (values in [0, 1]) | f = 1 − p | p ≥ 1 − t |

In a volume, **Go** moves to the birth or death slice. The signed number next
to the coordinates gives the offset in slices. **Endpoint on slice** limits
the view to pairs with at least one endpoint on that slice. It does not
recompute persistence on a crop. When several pairs share a point, the
nearest endpoints are listed first. The mask and slice filter require
an axis-aligned 2D view. For 3D inputs the mask occupies just one plane.

**CSV** exports all intervals in the filtered view, including those inactive
at the current threshold. The zero-based row number identifies an interval
in the original `cripser.compute_ph` output. Birth and death use filtration
values. The `*_level` columns convert them to the input scale. Coordinates
follow NumPy axis order. A missing endpoint has coordinates −1 and an empty
input level. [Read about the coordinate convention](https://shizuo-kaji.github.io/CubicalRipser/concepts.html).

## Resource use

The worker takes a float64 copy of the input and requires additional memory
for CubicalRipser and the result table. A 512³ input copy alone needs 1 GiB.
The plugin respects `CRIPSER_NUM_THREADS` and otherwise requests one fewer
thread than the logical CPU count, with a minimum of one. Wait for the
current run to finish before starting another. Changing inputs or closing
the dock discards pending results. Avoid writing to the input buffer while
the worker is copying it. If you mutate an array in place from Python,
run **Compute PH** again.

## Development

With a Qt binding installed, run the following from the repository root.

```sh
python -X utf8 -m pip install -e ".[test]"
python -X utf8 -m npe2 validate napari-cripser
python -X utf8 -m pytest -q
```

The tests exercise the installed manifest, both samples, Qt workers,
the viewer, numerical parity with CubicalRipser, transforms and CSV export.
Use `xvfb-run -a python -m pytest -q` on headless Linux with OpenGL support.

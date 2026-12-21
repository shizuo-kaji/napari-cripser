# CubicalRipser Explorer

Click a persistence diagram point to locate the pixels or voxels where a
component, loop or cavity appears and disappears. Inspect a representative
cycle, filter by location or compare loop counts with zigzag barcodes. The
plugin runs [CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/)
inside [napari](https://napari.org/).

**Can one pixel close a loop?** [Watch the 60-second demo](docs/retina.mp4)
or [follow the steps](docs/real-image.md) to find a diagonal contact in a
vessel mask, edit the label and check the result.

![A yellow cycle follows the loop in a retinal vessel mask with diagonal connectivity.](docs/retina.png)

## Run locally

Use Python 3.11 or later with napari and one Qt binding. For a new environment,
install `"napari[pyqt6]"` or `"napari[pyside6]"` with pip first. From a clone
of this development repository, run

```sh
python -X utf8 -m pip install .
python -X utf8 -m napari -w napari-cripser
```

If napari was already running, restart it and open **Plugins → CubicalRipser
Explorer**.

## Six offline examples

**Try Same Dice** opens three probability maps and analyzes the last one.
Switch maps in the dock and click **Compute PH**. At a probability cutoff
of 0.5, each mask differs from the target square by one pixel. All three
score 0.9796. The notch has no loop. The two holes have lifetimes 0.46 and
0.90. Click **Set t** beside Death to see a hole fill.
[Try it in the browser](https://shizuo-kaji.github.io/CubicalRipser/#dice).

In **File → Open Sample → CubicalRipser Explorer**, try the other examples.

| Sample | What to do | What to look for |
| --- | --- | --- |
| [Retinal vessels (image + labels)](docs/real-image.md) | Compare **T** and **V** on the mask. Use the contrast image to locate the longest loop's birth. | Painting one pixel at (81, 30) changes the V loop count from 0 to 1. |
| [Same counts, different histories](#compare-two-movies-with-one-hole-per-frame) | For each movie click **Compute PH**, then **Compute zigzag**. | Both counts stay at 1. One movie gives one bar, the other gives two. |
| Changing holes (Labels movie) | Use label 1, **Signed distance**, **Time · axis 0** and **Compute cycles**. Click **Compute PH**. | At `t = 0`, β₁ runs through 0, 1, 2, 3, 2, 1, 0. Click the graph to change frames. |
| Two loops, one diagram point | Enable **Compute cycles**, run and use the arrows below the diagram. Then check **Birth cycle**. | Both loops have interval `[0, 1)`. Compare the two endpoint pairs and the two generators separately. |
| Changing cavities (4D) | Use **Dark first** and **V**. Run in time mode and choose H₂. Run again in **Full 4D** and choose H₃. | At `t = 2`, the five volumes contain 0, 1, 2, 1, 0 cavities. The single 4D complex has intervals `[0, 4)` and `[0, 3)`. |

## Choose the input and filtration

Select a single-scale **Image** or **Labels** layer backed by a finite, real
NumPy array. Extract one channel before loading an RGB or multichannel image.
Load lazy arrays into memory first. Check that napari has interpreted the axes
as intended. For a scalar volume ending in 3 or 4 pixels, use
`viewer.add_image(data, rgb=False)` in Python.

| Array | Default | Other choice |
| --- | --- | --- |
| 2D | Full image, H₀ and H₁ | |
| 3D | Full volume through H₂ | Time series of 2D frames `(t, y, x)` |
| 4D | Time series of 3D volumes `(t, z, y, x)` | One 4D complex through H₃ |

**Time · axis 0** computes each spatial frame independently. Keep the first
axis on a napari slider. **Full 4D** treats every axis as spatial and allows
cells to connect across the first axis. Choose **V** for face neighbors
(4, 6 or 8) or **T** to include diagonals (8, 26 or 80). Click **Compute PH**
to start the background calculation over F₂.

| Input | Mode | Filtration value f | Blue mask |
| --- | --- | --- | --- |
| Image | Dark first | I | I ≤ t |
| Image | Bright first | −I | I ≥ −t |
| Image | Probability | 1 − p for p in [0, 1] | p ≥ 1 − t |
| Labels | Binary label | 0 for the chosen ID, 1 elsewhere | The label for 0 ≤ t < 1 |
| Labels | Signed distance | Negative inside, positive outside | The label at t = 0 |

For **Labels**, select an ID in napari or type it in the dock. Every other
ID is background. Signed distance uses Euclidean distances between grid
centers. A one-pixel exterior border counts as background, including when the
label fills the field. **Use scale** uses the absolute values of the layer's
spatial scale as sample spacing. Use consistent units on those axes. By
default each step has length one. A frame missing the class has zero intervals
and a hidden mask. If every frame is missing it, the dock asks for another ID.

## Explore the diagram and image

* Choose H₀ (components), H₁ (loops), H₂ (cavities in 3D) or H₃ in 4D.
  Adjust **Min lifetime**. Larger dots indicate more intervals at identical
  coordinates. Scroll over the diagram to zoom and double-click to reset.
* Click a dot. A teal circle marks the creator and an orange square marks the
  destroyer. An interval in the ∞ band has no destroyer. When several pairs
  share a point, the nearest endpoints are listed first. **Go** moves the
  hidden axes to an endpoint. Signed offsets follow the slider order.
* Move **t** to color intervals satisfying `birth ≤ t < death` in teal and
  display `f ≤ t` in blue. **Set t** uses the exact endpoint even when the
  displayed number is rounded. Masks use one plane of an axis-aligned 2D
  view. A distance mask slices the field computed on the entire spatial grid.
* In time mode the graph counts all living intervals of the selected dimension
  at this threshold in each frame, before the location and lifetime filters.
  The count beside the diagram uses the current filters. These counts do not
  track individual features across frames.

![In frame 3 of the Labels movie, three loops are alive at distance zero. The yellow line shows a generator at birth.](docs/series.png)

### Compare two movies with one hole per frame

Open **Same counts, different histories**. Keep **Binary label**, ID **1**
and **Time · axis 0**. Click **Compute PH** and then **Compute zigzag**
with **Union** at `t = 0.5`. Switch between the two layers in the dock
and repeat. Both β₁ graphs are flat.

| Movie | What changes between frames 1 and 2 | H₁ time bars with Union |
| --- | --- | --- |
| Persistent hole | The hole stays in place. | [0, 3] |
| Replaced hole | The left hole fills and a new hole opens on the right. | [0, 1] and [2, 3] |

![The orange line marks frame 2. The count stays at one, but the first bar ended at frame 1 and the second begins at frame 2.](docs/zigzag.png)

[Zigzag persistence](https://shizuo-kaji.github.io/CubicalRipser/zigzag.html)
connects consecutive cubical complexes through their union or intersection
at a fixed threshold. Each bar includes its **first and last positions**.
Integers represent frames. Half steps represent the connecting complexes.
Try **Intersection** on **Replaced hole**. Both holes exist in the
intersection, giving bars [0, 1.5] and [1.5, 3]. The result describes
topological continuity under the chosen connection. It cannot identify
a moving object.

Click a bar to visit the nearest frame on it. Click its label to jump to
the first frame. A purple dot marks a half step. Some bars exist only
between frames. Scroll for more bars, longest first. Changing the threshold
or connection clears the result. Compute again to update it. Spatial and
lifetime filters leave the time bars unchanged.

### Filter by location

Click **Draw ROI** in a 2D view and drag a rectangle on the image, or select
an existing **Shapes** layer. The filter accepts either endpoint in any of
its rectangles, including the boundary. Rectangles extend through slices
and frames along the omitted directions. Other shapes are ignored.
**Endpoint on slice** requires an endpoint on the current section. With
both filters enabled, the same endpoint must satisfy both. Choose **All
locations** to clear the rectangle filter. Drawings remain after closing
the dock.

The diagram retains the original full-image or full-frame computation. A
location filter tests endpoints. A loop can cross the rectangle even if its
endpoints lie outside it.

![An editable rectangle selects the endpoint pair on the left of two loops with equal lifetime.](docs/explorer.png)

### Inspect a representative cycle

Select **Compute cycles** before running on a small input. **Birth cycle**
shows the generator returned at birth in yellow. It stays fixed as the
threshold moves. **Go** beside the cycle selector takes you to one of its
cells. Vertices and isolated intersections are dots. Higher-dimensional
cells appear as edges of the section, or as a wireframe in a 3D view.
V vertices sit at pixel centers and T vertices at pixel corners. A T face
between slices can appear in either adjacent slice.

Generators need not trace the shortest outline. CubicalRipser matches
[representatives](https://shizuo-kaji.github.io/CubicalRipser/cycles.html)
by dimension, birth and death. When these coincide, the dock initially
shows just the endpoints. Enabling **Birth cycle** hides their coordinates
and markers and lets you browse **all** generators for that interval, even
when a location filter leaves only one endpoint pair.

## Save results

**CSV** saves the current dimension and filtered rows, including inactive
intervals. **All frames CSV** saves all dimensions of every frame before
filtering. Row numbers are zero-based indices in the original
`cripser.compute_ph` output. In a movie, `frame` and `row` together identify
a pair. Coordinates use NumPy order within the analyzed array, with time
stored separately in frame mode. A missing endpoint has coordinates −1 and
a blank input level. Birth and death use filtration values. The `*_level`
columns convert them back to the input scale for images. Label exports
include the chosen ID and any explicit spacings.

The **CSV** button next to **Compute zigzag** exports the selected dimension
in the original `compute_zigzag` row order. The file includes both endpoint
positions, the connection, threshold and endpoint coordinates. The first and
last frame columns are empty for a bar that exists only between frames.

## Resource use

The background worker needs a float64 input buffer plus memory for PH and
the interval table. A 512³ buffer alone needs 1 GiB. Movie frames run in
sequence. All result tables, requested cycles and signed distance fields
are retained for interactive use. Distance transforms require additional
temporary arrays. Cycles require an extra reduction and can use much more
memory. They default to off each time you switch inputs.

The plugin respects `CRIPSER_NUM_THREADS`. Otherwise it requests one fewer
thread than the logical CPU count, with a minimum of one. **Stop** ends a
movie run after the current frame and discards the incomplete series.
Changing the input or closing the dock also discards pending results. A
single PH computation runs to completion. Avoid writing to the input buffer
during computation. After editing array data in place from Python, compute again.
Zigzag also runs to completion. It allocates a Boolean mask for the whole
movie and extra memory for the reduction. Start with a small or cropped
movie, especially for noisy volumes.

## Development

With a Qt binding installed, run the following from the repository root.

```sh
python -X utf8 -m pip install -e ".[test]"
python -X utf8 -m npe2 validate napari-cripser
python -X utf8 -m pytest -q
```

The tests exercise the installed plugin, samples, Qt workers, numerical
agreement with CubicalRipser, cycle sections, layer transforms and CSV.
Use `xvfb-run -a python -X utf8 -m pytest -q` on headless Linux with OpenGL.

See the [release checklist](docs/release.md) for a private installation
trial and the separate steps for a first public release.

## License

The plugin code uses the [MIT license](LICENSE). The
[retinal photograph](docs/real-image.md#source-and-rights) by Mikael
Häggström is CC0. CubicalRipser and other dependencies retain their own licenses.

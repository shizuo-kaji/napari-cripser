# CubicalRipser Explorer

CubicalRipser Explorer is a [napari](https://napari.org/) plugin for examining
the persistent homology of images and segmentations. It computes persistence
diagrams with [CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/)
and links each point to the pixels or voxels where the corresponding
component, loop or cavity appears and disappears. Representative cycles can be
displayed on the image, intervals can be filtered by location, and results can
be compared with earlier ones. A curve above the threshold slider shows how many
intervals are alive at each threshold. For segmentations, the plugin lists the
Betti numbers of all labels. Movies can be summarized with zigzag barcodes. The
same computations are available [from Python](#use-from-python).

![Retinal vessel mask with a representative cycle drawn in yellow, computed with diagonal connectivity.](docs/retina.png)

The figure shows a loop in a retinal vessel mask that is present only when
diagonal neighbors are connected. A [short tutorial](docs/real-image.md)
examines this example, and a [60-second video](docs/retina.mp4) shows the same
steps. The [website](https://shizuo-kaji.github.io/napari-cripser/) contains an
interactive diagram of the same image.

## Installation

The plugin requires Python 3.11 or later, napari and one Qt binding. It uses
CubicalRipser 0.1.1 or later, which pip installs with it. In a new environment,
first install `"napari[pyqt6]"` or `"napari[pyside6]"` with pip. Then, from a clone
of this repository, run

```sh
python -X utf8 -m pip install .
python -X utf8 -m napari -w napari-cripser
```

If napari was already running, restart it. The dock is available from
**Plugins → CubicalRipser Explorer**.

## Sample data

The plugin includes six examples that work offline. They are listed under
**File → Open Sample → CubicalRipser Explorer**.

| Sample | Settings | Result |
| --- | --- | --- |
| Same Dice, different hole lifetimes | See below. | Three masks have the same Dice score but different topology. |
| [Retinal vessels (image + labels)](docs/real-image.md) | Compare **T** and **V** on the mask, then locate the birth of the longest loop in the contrast image. | Painting the pixel at (81, 30) changes the V loop count from 0 to 1. |
| [Same counts, different histories](#compare-two-movies-with-one-hole-per-frame) | For each movie, run **Compute PH** and then **Compute zigzag**. | The loop count is 1 in every frame of both movies. One movie has a single bar and the other has two. |
| Changing holes (Labels movie) | Run with label 1, **Signed distance**, **Time · axis 0** and **Compute cycles**. | At `t = 0`, β₁ takes the values 0, 1, 2, 3, 2, 1, 0. Clicking the graph changes the frame. |
| Two loops, one diagram point | Run with **Compute cycles**. Use the arrows below the diagram, then **Birth cycle**. | Both loops have the interval `[0, 1)`. The two endpoint pairs and the two generators are listed separately. |
| Changing cavities (4D) | **Dark first** and **V**. Run in time mode and choose H₂, then run in **Full 4D** and choose H₃. | At `t = 2`, the five volumes contain 0, 1, 2, 1 and 0 cavities. The single 4D complex has the intervals `[0, 4)` and `[0, 3)`. |

The button **Try Same Dice** opens the first example and analyzes the last of
its three probability maps. At a cutoff of 0.5, each mask differs from the
target square by one pixel, and all three have a Dice score of 0.9796. The map
with a boundary notch has no loop. The other two contain holes with lifetimes
0.46 and 0.90. To compare them, select another map in the dock, click
**Compute PH** and choose an earlier result under
[Compare](#compare-with-an-earlier-result). **Set t** beside Death moves the
threshold to the value at which the hole is filled. Once another image is open,
the example is listed under **More**. It is also available
[in the browser](https://shizuo-kaji.github.io/CubicalRipser/#dice).

## Input and filtration

The input is a single-scale **Image** or **Labels** layer with finite, real
values. It can be a NumPy array or a lazy array from a library such as Dask,
Zarr or h5py. A lazy movie is read one frame at a time. A lazy volume that is
analyzed as a whole is read into memory, up to a limit of 2²⁹ voxels. For RGB
or multichannel images, extract one channel beforehand. It is worth
checking that napari has interpreted the axes as intended. In particular, a
scalar volume whose last axis has length 3 or 4 should be added with
`viewer.add_image(data, rgb=False)`.

| Array | Default | Alternative |
| --- | --- | --- |
| 2D | Full image, H₀ and H₁ | |
| 3D | Full volume through H₂ | Time series of 2D frames `(t, y, x)` |
| 4D | Time series of 3D volumes `(t, z, y, x)` | One 4D complex through H₃ |

**Time · axis 0** computes each spatial frame independently and requires the
first axis to be on a napari slider. **Full 4D** treats all axes as spatial, so
cells may connect across the first axis. The construction **V** joins face
neighbors (4, 6 or 8), and **T** also joins diagonal neighbors (8, 26 or 80).
**Compute PH** starts the calculation in the background, with coefficients in
F₂.

| Input | Mode | Filtration value f | Blue mask |
| --- | --- | --- | --- |
| Image | Dark first | I | I ≤ t |
| Image | Bright first | −I | I ≥ −t |
| Image | Probability | 1 − p for p in [0, 1] | p ≥ 1 − t |
| Labels | Binary label | 0 for the chosen ID, 1 elsewhere | The label for 0 ≤ t < 1 |
| Labels | Signed distance | Negative inside, positive outside | The label at t = 0 |

For a **Labels** layer, the label ID can be selected in napari or entered in
the dock. All other IDs are treated as background. Signed distance is the
Euclidean distance between grid centers. A one-pixel border outside the image
counts as background, so the distance is also defined when the label fills the
field. Each step has length one by default. With **Use scale**, the absolute
values of the layer's spatial scale are used as the sample spacing, and the
units on those axes should agree. A frame that does not contain the label has
no intervals and no mask. If the label is absent from every frame, the dock
asks for another ID.

## Diagram and image

* **Dimension and lifetime.** The available dimensions are H₀ (components), H₁
  (loops), H₂ (cavities in 3D) and H₃ (in 4D). **Min lifetime** hides shorter
  intervals. A larger dot represents several intervals with identical
  coordinates. Scrolling zooms the diagram and a double-click resets it.
* **Endpoints.** Clicking a dot marks the creator with a teal circle and the
  destroyer with an orange square. Intervals in the ∞ band have no destroyer.
  When several pairs share a point, those nearest to the current slice are
  listed first. **Go** moves the hidden axes to an endpoint. Signed offsets
  from the current slice are given in slider order. The **Endpoints** selector
  adds smaller marks for all filtered pairs, for those alive at the threshold, or
  for the 10 longest ones. The selected pair keeps its larger marks. Beyond
  10,000 pairs, only the longest intervals are marked, and a
  [lifetime map](#map-the-lifetimes) gives a better overview.
* **Threshold.** Intervals with `birth ≤ t < death` are colored teal, and the
  region `f ≤ t` is shown in blue. **Set t** uses the exact endpoint value,
  including when the displayed number is rounded. The mask is drawn on one
  plane of an axis-aligned 2D view. For signed distance, this plane is a slice
  of the field computed on the entire spatial grid.
* **Alive.** The curve above the slider shows how many of the intervals in the
  diagram are alive at each of its 1,001 positions. Clicking it sets the
  threshold. Without filters, the curve gives the Betti number. A long flat part
  suggests a range of thresholds with a stable topology, which helps to choose
  one for a segmentation. Intervals shorter than one step of the slider can be
  missing. With a minimum lifetime, short intervals caused by noise are left out.
* **Time series.** The graph shows the number of living intervals of the
  selected dimension in each frame at the current threshold, before the
  location and lifetime filters. The count below the diagram includes these
  filters. Neither count tracks individual features across frames.
* **Large diagrams.** Above 3,000 points, the longest intervals in view are
  drawn individually and the others as a density in gray. Zooming in shows them
  individually. All points can be selected in either case.

The dimension, minimum lifetime, threshold and slice filter are kept when the
same layer is computed again with the same type of filtration, for example after
an edit. A threshold outside the new range of values is reset.

![Frame 3 of the Labels movie, with three loops alive at distance zero. The yellow line is a generator at birth.](docs/series.png)

### Compare two movies with one hole per frame

The sample **Same counts, different histories** contains two movies. With
**Binary label**, ID **1** and **Time · axis 0**, run **Compute PH** and then
**Compute zigzag** with **Union** at `t = 0.5` for each of them. Both β₁ graphs
are constant, while the time bars differ.

| Movie | Change between frames 1 and 2 | H₁ time bars with Union |
| --- | --- | --- |
| Persistent hole | The hole stays in place. | [0, 3] |
| Replaced hole | The left hole is filled and a new hole opens on the right. | [0, 1] and [2, 3] |

![Replaced hole at frame 2, marked by the orange line. The loop count is constant, while the first bar ends at frame 1 and the second begins at frame 2.](docs/zigzag.png)

[Zigzag persistence](https://shizuo-kaji.github.io/CubicalRipser/zigzag.html)
connects consecutive cubical complexes at a fixed threshold through their union
or intersection. Each bar includes its **first and last positions**. Integers
represent frames, and half-integers represent the connecting complexes. With
**Intersection**, both holes of **Replaced hole** exist in the connecting
complex, and the bars are [0, 1.5] and [1.5, 3]. The result describes
topological continuity under the chosen connection. It does not identify a
moving object.

Clicking a bar moves to its nearest frame, and clicking its label moves to its
first frame. A purple circle marks a pixel whose change between two frames
starts the bar, and a purple square a pixel whose change ends it. Each is shown
on the first or last frame of the bar. For a half-integer position, it is shown
on both neighboring frames. The circle of a bar that starts at frame 0 marks a
pixel of the cell that creates the class in this frame. A bar that lasts until
the final frame has no square. When several pixels change at once, these
locations can depend on the order in which the cells are processed. Purple
dots in the list mark half-integer positions. Some bars exist only between
frames. Bars are listed from longest to shortest, and the list scrolls
when there are more than five. A change of threshold or connection clears the
result, which then has to be computed again. The spatial and lifetime filters
do not affect the time bars.

### Compare with an earlier result

Results are numbered in the order of computation. After a second one, the
**Compare** selector lists the earlier results that have the same number of
spatial dimensions. The chosen result is the reference. Its diagram is drawn as
white diamonds, its living intervals are a dashed line in the **Alive** curve,
and the Betti numbers of both results at the threshold are shown below. This
allows a comparison of two layers, such as a prediction and its ground truth, or
of a mask before and after an edit. In time mode, the reference is taken from the
same frame, and its counts appear as a dashed line in the graph. A single image
can serve as the reference for all frames of a movie.

![Two probability maps with equal Dice scores. The white diamond is the longer interval of the reference.](docs/compare.png)

The lifetime filter also applies to the reference, and the location filters
apply when both arrays have the same shape. The Betti numbers are counted before
these filters. Equal Betti numbers do not imply that the components or loops lie
at the same places. If the two filtrations differ, the same `t` can have a
different meaning in each of them.

**Distance** computes the 2-Wasserstein distance with the Euclidean ground
metric between the finite intervals shown in the diagram, for up to 2,000
intervals on each side. Intervals can be matched with the diagonal.

The interval tables of up to eight results are kept while the dock is open.
Older ones are removed earlier if their tables exceed 256 MiB in total.

### Count all labels

For a **Labels** layer, **Count all labels** lists the size and the Betti
numbers of every nonzero label with the chosen construction. In time mode, the
table has one row per frame and label. Clicking a column header sorts the table,
which brings labels with several components or with holes to the top. Clicking a
row selects the label and moves the view to one of its pixels. **Compute PH**
then gives its diagram. The table is cleared when the labels are edited.

### Filter by location

**Draw ROI** creates a Shapes layer in a 2D view, on which rectangles, ellipses
and polygons can be drawn. An existing **Shapes** layer can also be selected. An
interval is kept when either endpoint lies in one of the shapes or on its
boundary. Shapes extend through slices and frames along the omitted axes. Lines
and paths are ignored.

A **Labels** layer other than the input can be selected in the same list. Its
nonzero pixels form the region, for example a painted area or the mask of an
organ or a cell. With as many axes as the input, the region can differ between
slices and frames. The filter follows later edits of the layer. Lazy and
multiscale Labels layers are not listed.

**Endpoint on slice** requires an endpoint on the current section. When both
filters are active, the same endpoint must satisfy both. **All locations** removes
the region filter. The drawings remain in the viewer after the dock is closed.

The filter does not recompute the diagram, which still describes the full image
or frame. Since only endpoints are tested, a loop may cross the region while
both of its endpoints lie outside.

![Two loops with equal lifetime. A rectangle selects the endpoint pair on the left.](docs/explorer.png)

### Map the lifetimes

A large or noisy image can have too many intervals to inspect one by one.
**Endpoints → Lifetime map** shows where they are concentrated. The map divides
the image into blocks of equal size and colors each by the total lifetime of the
filtered intervals located in it. A component is located at the pixel of its
birth and any other class at the pixel of its death. For components, for loops
in 2D and for cavities in 3D, this pixel has the extreme value inside the
structure. Intervals without a death have no finite lifetime and are left out,
such as the component of H₀ that is born first.

![Retinal image with red blocks, which are more frequent along the dark vessels.](docs/map.png)

The figure shows the dark components in the contrast image of the retinal
sample. The vessel mask covers 9% of the image and contains 36% of the total
lifetime.

**Block** sets the edge length of the blocks in pixels. By default, there are at
most as many blocks as intervals, and at most 4,096 in an image or frame. The
largest sum is shown beside **Block** and has the brightest color. When the layer
**PH · Lifetime map** is selected, napari displays the sum below the cursor in its
status bar. Many short intervals can add up to a large sum, and a minimum
lifetime removes them. The threshold has no effect on the map.

The map of a volume extends over all slices. It can also be displayed in 3D,
where napari interpolates between the blocks by default. In time mode, all
frames share the same colors. The last block along an axis can be incomplete and
then reaches beyond the image.

### Representative cycles

Cycles are computed when **Compute cycles** is selected before the run. Small
inputs are recommended. **Birth cycle** displays in yellow the generator
returned at birth, which does not change with the threshold. **Go** beside the
cycle selector moves to one of its cells. Vertices and isolated intersections
are drawn as dots. Higher-dimensional cells appear as the edges of their
section, or as a wireframe in a 3D view. V vertices lie at pixel centers and T
vertices at pixel corners. A T face between two slices can appear in either of
them.

A generator is not necessarily the shortest outline of a loop. CubicalRipser
matches [representatives](https://shizuo-kaji.github.io/CubicalRipser/cycles.html)
to intervals by dimension, birth and death. When several intervals share these
values, the correspondence between generators and endpoint pairs is not
determined, and the dock initially shows only the endpoints. Selecting **Birth
cycle** then hides the endpoint coordinates and markers and lists **all**
generators for the interval, including when a location filter leaves a single
endpoint pair.

## Export

**Filtered CSV** saves the filtered rows of the current dimension, including
intervals that are not alive at the threshold. **All frames CSV** saves every
dimension and frame before filtering. Row numbers are zero-based indices in the
output of `cripser.compute_ph`. For a movie, `frame` and `row` together identify
a pair. Coordinates follow the NumPy order within the analyzed array, with time
stored separately in frame mode. A missing endpoint has coordinates −1 and a
blank input level. Birth and death are filtration values, and the `*_level`
columns give the corresponding values on the input scale for images. Exports
from Labels layers include the chosen ID and any explicit spacing.

**More → Statistics CSV** saves one row per dimension, and per frame for a movie,
for use in statistics or machine learning. Each row contains the number of
essential intervals and the 40 columns of
[`cripser.persistence_statistics`](https://shizuo-kaji.github.io/CubicalRipser/analysis.html#which-vectorization)
for the finite intervals, such as their number, total lifetime and entropy. The
filters of the dock do not apply.

**Bars CSV** saves the zigzag bars of the selected dimension in the row order of
`compute_zigzag`. The file contains both endpoint positions, the anchors of the
creating and destroying cells, the connection and the threshold. An anchor is
the grid position of a cell in CubicalRipser. It can differ by one along each
axis from the changed pixel marked on the image. The first and last frame
columns are empty for a bar that exists only between frames. **Labels CSV**
saves the table of all labels, with one row per label, or per frame and label
in time mode.

## Use from Python

The computations of the dock can be called without a viewer. The functions
accept the same arrays and return NumPy tables.

```python
import napari_cripser as nc

labels = nc.load_sample("changing-labels")["Changing labels"]

# One result per frame, as with Time · axis 0 in the dock.
frames = nc.analyze(labels, "distance", "T", label=1, by_frame=True)
print([int(r.betti(0)[1]) for r in frames])  # [0, 1, 2, 3, 2, 1, 0]
nc.export_csv("intervals.csv", frames)
nc.export_statistics("statistics.csv", frames)

bars = nc.zigzag(labels, frames, level=0, connect="union")
table = nc.summarize_labels(labels, "T", by_frame=True)
table.export("labels.csv")
```

The modes are `"dark"`, `"bright"` and `"probability"` for images, and
`"binary"` and `"distance"` for a label. A `Result` has the interval table
`pairs`, the coordinates `creators` and `destroyers`, and the methods
`select(dimension, minimum)`, `betti(level)`, `statistics()` and
`lifetime_map(dimension, block=8)`. The docstrings describe the remaining
parameters.

The table `pairs` has the format of `cripser.compute_ph`. The
[vectorizations and plots](https://shizuo-kaji.github.io/CubicalRipser/analysis.html)
of CubicalRipser can therefore be applied to it.

```python
import cripser
import napari_cripser as nc

image = nc.load_sample("real-vessels")["Retina contrast"]
result = nc.analyze(image, "dark", "V")
curves = cripser.betti_curve(result.pairs, homology_dims=(0, 1), n_bins=64)
longest = cripser.select_pairs(result.pairs, dim=1, top=5)
```

## Resource use

CubicalRipser reads the common integer types and float32 without a float64 copy of
the input. The computation takes about 24 bytes for each pixel or voxel,
which is 3 GiB for a 512³ volume, and more for noisy images. The dock shows this
estimate for large inputs. Up to eight 2D or small 3D movie frames, or four
larger volumes, are computed at once, as long as they have no more than 2²⁵
pixels or voxels in total. Larger frames, and all runs with cycles, are processed
one at a time. Result tables, requested cycles and signed distance fields are
kept in memory for interactive use. Distance transforms need additional temporary
arrays. Cycles need an extra reduction and can take considerably more memory, so
the option is cleared whenever another input is selected. Zigzag allocates a
Boolean mask for the whole movie in addition to the memory for its reduction. For
noisy volumes in particular, a small or cropped movie is a suitable starting
point.

The number of threads follows `CRIPSER_NUM_THREADS` when it is set. Otherwise
the plugin requests one fewer than the logical CPU count, with a minimum of
one. Frames computed at once share these threads, and so do the labels of a
count. CubicalRipser uses two threads for a 2D image even when one is requested.
The dock runs one PH, zigzag or label computation at a time.

**Stop** ends a movie run after the frames in progress and discards the
incomplete series. Changing the input or closing the dock also discards pending
results. A single PH or zigzag computation cannot be interrupted. The input
array should not be modified during a computation. After an in-place edit from
Python, the diagram has to be computed again.

## Development

With a Qt binding installed, run the following from the repository root.

```sh
python -X utf8 -m pip install -e ".[test]"
python -X utf8 -m npe2 validate napari-cripser
python -X utf8 -m pytest -q
```

The tests cover the installed plugin, the samples, Qt workers, numerical
agreement with CubicalRipser, cycle sections, layer transforms and CSV output.
On headless Linux with OpenGL, use `xvfb-run -a python -X utf8 -m pytest -q`.

## Citation

If the plugin contributes to a publication, please cite the paper on CubicalRipser.

```bibtex
@misc{2005.12692,
  author = {Shizuo Kaji and Takeki Sudo and Kazushi Ahara},
  title = {Cubical Ripser: Software for computing persistent homology of image and volume data},
  year = {2020},
  eprint = {arXiv:2005.12692}
}
```

## License

The plugin code is distributed under the [MIT license](LICENSE). The
[retinal photograph](docs/real-image.md#source-and-rights) by Mikael Häggström
is dedicated to the public domain under CC0. CubicalRipser and the other
dependencies retain their own licenses.

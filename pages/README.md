# Website of napari-cripser

The front page, its interactive figures and the page layout are in this folder.
The manual is the [project README](../README.md), and the tutorial is
[docs/real-image.md](../docs/real-image.md). The screenshots, the Python example
and the BibTeX entry on the front page also come from the README. The layout
follows the website of [CubicalRipser](https://shizuo-kaji.github.io/CubicalRipser/).

## Local preview

From the repository root, use a separate Python environment.

```sh
python -X utf8 -m pip install -r pages/requirements.txt
python -X utf8 pages/build.py
python -X utf8 -m http.server 8000 --bind 127.0.0.1 --directory dist/pages
```

Visit [the preview](http://127.0.0.1:8000/) or open `dist/pages/index.html` in a
browser. The build checks all local links and anchors, and that the front page
lists every sample in the manifest.

The installation command follows the version in `pyproject.toml`. For a
development version, it installs the plugin from GitHub. For a stable version,
it installs the plugin from PyPI.

## Data of the figures

The website replays results that [demo.py](demo.py) computes with the plugin. To
regenerate [demo.json](demo.json), install the plugin and run

```sh
python -X utf8 pages/demo.py
```

- The retinal image is the **Retina contrast** layer of the sample, rounded to
  hundredths. The file contains all its H₀ and H₁ intervals with **Dark first**
  and **V**, their endpoints, and one representative cycle for each loop.
- The loop counts of the vessel mask are computed with V and T before and after
  the pixel (81, 30) is painted.
- The time bars belong to the two movies of **Same counts, different histories**.

The test `tests/test_website.py` compares the file with the installed plugin.
`poster.jpg` is a frame of `docs/retina.mp4` at 9 seconds.

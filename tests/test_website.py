import json
from base64 import b64decode
from pathlib import Path
from runpy import run_path

import numpy as np

PAGES = Path(__file__).parents[1] / "pages"


def test_website_shows_results_of_the_plugin():
    data = json.loads((PAGES / "demo.json").read_text(encoding="utf-8"))
    demo = run_path(str(PAGES / "demo.py"))
    current = {name: demo[name]() for name in ("retina", "contact", "movies")}
    retina = data["retina"]
    cycles = retina.pop("cycles")
    current["retina"].pop("cycles")
    assert data == json.loads(json.dumps(current))

    # Other representatives are possible, but each has to be closed and appear at birth.
    image = np.frombuffer(b64decode(retina["image"]), "<i2").reshape(retina["shape"])
    steps = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
    assert len(cycles) == len(retina["pairs"][1])
    for (birth, *_), curves in zip(retina["pairs"][1], cycles, strict=True):
        values = []
        for row, column, moves in curves:
            path = (row, column) + np.cumsum(steps[[int(m) for m in moves]], axis=0)
            assert path[-1].tolist() == [row, column]
            values.append(image[tuple(path.T)].max())
        assert max(values) == birth

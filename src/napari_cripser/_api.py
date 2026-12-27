"""The dock's computations for use in scripts, without Qt or a viewer."""

from . import _analysis, _labels, _zigzag
from ._analysis import Options, Result


def analyze(
    data,
    mode="dark",
    construction="V",
    *,
    label=None,
    spacing=None,
    cycles=False,
    by_frame=False,
    threads=None,
):
    """Compute persistent homology with the conventions of the dock.

    Parameters
    ----------
    data : array
        A 2D, 3D or 4D NumPy or lazy array.
    mode : str
        ``"dark"``, ``"bright"`` or ``"probability"`` for an image, ``"binary"``
        or ``"distance"`` for one label of a segmentation.
    construction : str
        ``"V"`` joins face neighbors. ``"T"`` also joins diagonal neighbors.
    label : int, optional
        The label ID in the modes ``"binary"`` and ``"distance"``.
    spacing : sequence of float, optional
        One positive sample spacing per spatial axis for ``"distance"``.
    cycles : bool
        Also compute representative cycles, in ``Result.cycles``. Each is an
        array with one row per cell.
    by_frame : bool
        Treat axis 0 as time and compute each frame independently.
    threads : int, optional
        The total number of threads. A 2D image uses at least two.

    Returns
    -------
    Result, or a tuple with one Result per frame if ``by_frame`` is true.
    """
    spacing = None if spacing is None else tuple(map(float, spacing))
    options = Options(label, spacing, cycles, by_frame, threads)
    return _analysis.analyze(data, mode, construction, options)


def zigzag(data, frames, level, connect="union"):
    """Compute the zigzag barcode of a movie at one filtration level.

    ``frames`` is the result of ``analyze(data, ..., by_frame=True)``. The rows
    are those of ``cripser.compute_zigzag``, with the anchors of the cells.
    """
    return _zigzag.compute_barcode(data, frames, level, connect)


def summarize_labels(data, construction="V", *, by_frame=False):
    """Count the components, loops and cavities of every nonzero label."""
    return _labels.summarize_labels(data, construction, by_frame)


def export_csv(path, results):
    """Save every interval of one Result, or of all frames of a movie."""
    results = (results,) if isinstance(results, Result) else results
    _analysis.export_tables(path, [(r, range(len(r.pairs))) for r in results])


def export_statistics(path, results):
    """Save 40 statistics of the finite intervals for each frame and dimension.

    ``results`` is one Result or all frames of a movie. The columns are those of
    ``cripser.persistence_statistics``, with the number of essential intervals.
    """
    results = (results,) if isinstance(results, Result) else results
    _analysis.export_statistics(path, results)


def load_sample(key):
    """Return the arrays of a bundled sample as a dictionary from names to arrays.

    The keys are ``"real-vessels"``, ``"same-counts"``, ``"same-dice"``,
    ``"two-loops"``, ``"changing-labels"`` and ``"cavities"``.
    """
    from . import _real_sample, _samples

    samples = {
        "real-vessels": _real_sample.real_vessels,
        "same-counts": _zigzag.same_counts,
        "same-dice": _samples.same_dice,
        "two-loops": _samples.two_loops,
        "changing-labels": _samples.changing_labels,
        "cavities": _samples.cavities,
    }
    if key not in samples:
        raise ValueError(f"Unknown sample {key!r}. Choose from {', '.join(samples)}.")
    return {properties["name"]: data for data, properties, _ in samples[key]()}

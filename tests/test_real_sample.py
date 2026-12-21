"""Offline checks for the photograph, neighborhood choice and one-pixel edit."""

import socket

import numpy as np
from scipy import ndimage as ndi

from napari_cripser._analysis import Options, analyze
from napari_cripser._real_sample import real_vessels


def test_retinal_sample_one_diagonal(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Opening this bundled sample should not need the network")

    monkeypatch.setattr(socket.socket, "connect", offline)
    (image, image_info, image_type), (mask, mask_info, mask_type) = real_vessels()
    assert image_type == "image" and mask_type == "labels"
    assert image.shape == mask.shape == (110, 140)
    assert mask.dtype == np.uint8 and mask.flags.writeable
    assert image_info["metadata"]["source_license"] == "CC0-1.0"
    assert mask_info["metadata"]["threshold"] == -12
    np.testing.assert_array_equal(mask[80:82, 29:31], [[0, 1], [1, 0]])

    # Check the topology independently by counting bounded background regions.
    for construction, background_connectivity in (("T", 1), ("V", 2)):
        for painted in (False, True):
            data = mask.copy()
            if painted:
                data[81, 30] = 1
            background = np.pad(data == 0, 1, constant_values=True)
            structure = ndi.generate_binary_structure(2, background_connectivity)
            holes = ndi.label(background, structure=structure)[1] - 1
            assert holes == int(construction == "T" or painted)
            result = analyze(data, "binary", construction, Options(label=1))
            assert len(result.select(1)) == holes

    # The V birth on the contrast image identifies a pixel at this contact.
    result = analyze(image, "dark", "V")
    (loop,) = result.select(1, minimum=40)
    np.testing.assert_array_equal(result.creators[loop], (81, 30))
    assert result.pairs[loop, 1] == image[81, 30] > -12


def test_open_and_paint_retina(make_napari_viewer, qtbot):
    viewer = make_napari_viewer(show=False)
    container, dock = viewer.window.add_plugin_dock_widget("napari-cripser")
    viewer.open_sample("napari-cripser", "real-vessels")
    labels = viewer.layers["Vessel mask"]
    image = viewer.layers["Retina contrast"]
    assert dock.image is labels
    assert dock.mode.currentData() == "binary" and dock.label_id.text() == "1"

    def compute():
        assert dock.compute.isEnabled(), dock.info.text()
        dock.compute.click()
        qtbot.waitUntil(lambda: dock.worker is None, timeout=10000)
        assert dock.result is not None, dock.info.text()

    dock.representatives.setChecked(True)
    compute()
    assert dock.result.construction == "T" and len(dock.filtered) == 1
    assert dock.overlays.wire.visible

    dock.construction.setCurrentIndex(0)
    compute()
    assert dock.result.construction == "V" and not len(dock.filtered)

    dock.sources.setCurrentIndex(0)
    assert dock.image is image
    compute()
    dock.minimum.setText("40")
    dock.minimum.editingFinished.emit()
    assert dock.min_life == 40 and len(dock.filtered) == 1
    row, col = dock.result.creators[dock.row].astype(int)
    assert (row, col) == (81, 30)
    dock.level_edit.setText("-12")
    dock.level_edit.editingFinished.emit()
    assert not dock.overlays.mask.data[row, col]
    dock.at_value[0].click()
    assert dock.level == image.data[row, col]
    assert dock.overlays.mask.data[row, col]

    dock.sources.setCurrentIndex(1)
    dock.construction.setCurrentIndex(0)
    dock.representatives.setChecked(True)
    viewer.layers.selection.active = labels
    before = labels.data.copy()
    labels.brush_size = 1
    labels.paint((row, col), 1)
    assert np.count_nonzero(before != labels.data) == 1
    compute()
    # A lifetime of 40 on the contrast image would hide every binary loop.
    assert dock.min_life == 0 and dock.minimum.text() == "0"
    assert dock.result.construction == "V" and len(dock.filtered) == 1
    assert dock.overlays.wire.visible
    labels.undo()
    qtbot.waitUntil(lambda: dock.result is None)
    np.testing.assert_array_equal(labels.data, before)
    compute()
    assert not len(dock.filtered)
    labels.redo()
    qtbot.waitUntil(lambda: dock.result is None)
    assert labels.data[row, col] == 1
    compute()
    assert len(dock.filtered) == 1 and dock.overlays.wire.visible
    viewer.window.remove_dock_widget(container)
    assert list(viewer.layers) == [image, labels]

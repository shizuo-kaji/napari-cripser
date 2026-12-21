"""Confirm the installed distribution includes the plugin's license."""

from importlib.metadata import distribution
from pathlib import Path


def test_installed_mit_license():
    dist = distribution("napari-cripser")
    assert dist.metadata["License-Expression"] == "MIT"
    assert dist.metadata.get_all("License-File") == ["LICENSE"]
    (license_file,) = [p for p in dist.files if p.parts[-2:] == ("licenses", "LICENSE")]
    expected = Path(__file__).resolve().parents[1] / "LICENSE"
    assert license_file.read_text(encoding="utf-8") == expected.read_text(encoding="utf-8")

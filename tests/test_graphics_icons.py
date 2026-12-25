"""
Checks that the repository graphics/ icons used by V3–V5 exist and load.
"""

from pathlib import Path

from PyQt6.QtGui import QImage

REPO = Path(__file__).resolve().parents[1]
GRAPHICS = REPO / "graphics"

ICON_FILES = (
    "window_icon.png",
    "open_icon.png",
    "exit_icon.png",
    "about_icon.png",
    "data_analysis.png",
    "machine_learning.png",
    "reporting.png",
)


def test_graphics_icons_exist_and_are_readable():
    """The seven menu, toolbar, and window icons are present and readable."""
    assert GRAPHICS.is_dir()
    for name in ICON_FILES:
        path = GRAPHICS / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
        image = QImage(str(path))
        assert not image.isNull(), name
        assert image.width() > 0 and image.height() > 0, name

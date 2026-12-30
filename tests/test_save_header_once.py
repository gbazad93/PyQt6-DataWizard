"""
Save must write CSV headers once for V1 through V5.

Those versions load the header line as table row 0. Save should omit that
row when it still matches the horizontal header labels, and keep it when
the first row has been replaced.
"""

import importlib
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]

# folder, module, whether the window loads icons from ../graphics
VERSIONS = [
    pytest.param("V1_BasicDataHandling", "basic_data_handling", False, id="V1"),
    pytest.param("V2_DataVisualization", "DataVisualization", False, id="V2"),
    pytest.param("V3_MenuToolbarIntegration", "MenuToolbarIntegration", True, id="V3"),
    pytest.param("V4_DataValidation", "DataValidation", True, id="V4"),
    pytest.param("V5_MachineLearning", "MainWindow", True, id="V5"),
]


def _header_labels(window):
    table = window.ui.tableWidget
    return [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]


def _csv_rows(path):
    frame = pd.read_csv(path, header=None, dtype=str).fillna("")
    return frame.values.tolist()


def _header_count(rows, headers):
    return sum(1 for row in rows if row == headers)


def _open_bundled_window(qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics):
    work_root = tmp_path / "work"
    app_dir = work_root / folder if needs_graphics else work_root
    app_dir.mkdir(parents=True)
    shutil.copy(REPO / folder / "data.csv", app_dir / "data.csv")
    if needs_graphics:
        (work_root / "graphics").symlink_to(REPO / "graphics")
    monkeypatch.chdir(app_dir)

    module_dir = str(REPO / folder)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    window = importlib.import_module(module_name).ApplicationWindow()
    qtbot.addWidget(window)
    return window


def _save(window, qtbot, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: None)
    qtbot.mouseClick(window.ui.saveButton, QtCore.Qt.MouseButton.LeftButton)


@pytest.mark.parametrize("folder,module_name,needs_graphics", VERSIONS)
def test_save_writes_header_once(
    qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
):
    """After loading the bundled CSV, Save writes the header exactly once."""
    window = _open_bundled_window(
        qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
    )
    headers = _header_labels(window)
    table = window.ui.tableWidget
    first_row = [table.item(0, column).text() for column in range(table.columnCount())]
    assert first_row == headers

    _save(window, qtbot, monkeypatch)

    rows = _csv_rows("data.csv")
    assert rows[0] == headers
    assert _header_count(rows, headers) == 1
    assert rows[1] == [
        table.item(1, column).text() for column in range(table.columnCount())
    ]


@pytest.mark.parametrize("folder,module_name,needs_graphics", VERSIONS)
def test_save_reload_save_writes_header_once(
    qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
):
    """Saving, reloading the saved file, and saving again still writes one header."""
    window = _open_bundled_window(
        qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
    )
    headers = _header_labels(window)

    _save(window, qtbot, monkeypatch)
    window.read_csv_and_populate_table("data.csv")
    _save(window, qtbot, monkeypatch)

    rows = _csv_rows("data.csv")
    assert rows[0] == headers
    assert _header_count(rows, headers) == 1


@pytest.mark.parametrize("folder,module_name,needs_graphics", VERSIONS)
def test_save_keeps_first_row_when_it_is_not_the_header(
    qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
):
    """If the first table row is not the header, that row is still saved."""
    window = _open_bundled_window(
        qtbot, tmp_path, monkeypatch, folder, module_name, needs_graphics
    )
    table = window.ui.tableWidget
    headers = _header_labels(window)
    replacement = ["kept-row"] + [
        f"value-{column}" for column in range(1, table.columnCount())
    ]
    for column, value in enumerate(replacement):
        table.item(0, column).setText(value)
    assert replacement != headers

    _save(window, qtbot, monkeypatch)

    rows = _csv_rows("data.csv")
    assert rows[0] == headers
    assert _header_count(rows, headers) == 1
    assert rows[1] == replacement

"""
Unit tests for the V2 DataVisualization module.

Tests cover CSV loading into the table, table read/save, and plot refresh.
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "V2_DataVisualization"))

from DataVisualization import ApplicationWindow


# Five zones, two rows each, so the bar chart's five-color map lines up
# with the groups and each group's std is defined.
STARTUP_CSV = """Zone,Protein,Yield
Zone1,10.0,20.0
Zone1,12.0,22.0
Zone2,14.0,18.0
Zone2,16.0,20.0
Zone3,11.0,17.0
Zone3,13.0,19.0
Zone4,15.0,16.0
Zone4,17.0,18.0
Zone5,9.0,21.0
Zone5,11.0,23.0
"""

# read_csv_and_populate_table keeps the header line as row 0.
REPLACEMENT_CSV = """Zone,Protein,Yield
Zone9,1.5,2.5
Zone9,3.5,4.5
"""
REPLACEMENT_ROWS = [
    ["Zone", "Protein", "Yield"],
    ["Zone9", "1.5", "2.5"],
    ["Zone9", "3.5", "4.5"],
]


def _table_texts(window):
    table = window.ui.tableWidget
    return [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]


@pytest.fixture
def app_window(qtbot, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "data.csv").write_text(STARTUP_CSV)
    monkeypatch.chdir(work)

    window = ApplicationWindow()
    qtbot.addWidget(window)
    yield window

    for figure in (window.fig1, window.fig2):
        if figure is not None:
            plt.close(figure)


def test_read_csv_populates_table(app_window, tmp_path):
    """Loading a CSV fills the table, including the header line as row 0."""
    path = tmp_path / "fresh.csv"
    path.write_text(REPLACEMENT_CSV)

    app_window.read_csv_and_populate_table(str(path))

    table = app_window.ui.tableWidget
    headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    assert headers == ["Zone", "Protein", "Yield"]
    assert _table_texts(app_window) == REPLACEMENT_ROWS


def test_get_table_data_and_save_round_trip(app_window, qtbot, monkeypatch):
    """get_table_data matches the grid, and Save writes those rows back out."""
    frame = app_window.get_table_data()
    assert list(frame.columns) == ["Zone", "Protein", "Yield"]
    assert frame.astype(str).values.tolist() == _table_texts(app_window)
    assert len(frame) == 11  # header row plus ten observations

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: None)
    qtbot.mouseClick(app_window.ui.saveButton, QtCore.Qt.MouseButton.LeftButton)

    saved = pd.read_csv("data.csv", header=None, dtype=str)
    assert saved.iloc[0].tolist() == list(frame.columns)
    # Table row 0 is the header line; Save writes that header once, then the data rows.
    assert saved.iloc[1:].values.tolist() == frame.astype(str).values.tolist()[1:]


def test_plot_graphs_refreshes_both_views(app_window, qtbot):
    """Plot builds both zone charts and shows them without raising."""
    qtbot.mouseClick(app_window.ui.plotButton, QtCore.Qt.MouseButton.LeftButton)

    assert app_window.fig1 is not None
    assert app_window.fig2 is not None
    assert app_window.fig1.axes[0].get_title() == "Average Protein Content by Zone"
    assert app_window.fig2.axes[0].get_title() == "Average Yield by Zone"

    protein_labels = [tick.get_text() for tick in app_window.fig1.axes[0].get_xticklabels()]
    protein_heights = [patch.get_height() for patch in app_window.fig1.axes[0].patches]
    assert protein_labels == ["Zone1", "Zone2", "Zone3", "Zone4", "Zone5"]
    assert protein_heights == pytest.approx([11.0, 15.0, 12.0, 16.0, 10.0])

    yield_heights = [patch.get_height() for patch in app_window.fig2.axes[0].patches]
    assert yield_heights == pytest.approx([21.0, 19.0, 18.0, 17.0, 22.0])

    for view in (app_window.ui.graphicsView, app_window.ui.graphicsView2):
        scene = view.scene()
        assert scene is not None
        assert scene.items()

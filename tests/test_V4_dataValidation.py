"""
Unit tests for the V4 DataValidation module.

Tests cover the column-2 QStyledItemDelegate: numeric input is written
to the model, and non-numeric input is rejected with a warning.
"""

import os
import sys
from pathlib import Path

import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtWidgets import QLineEdit, QStyleOptionViewItem

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "V4_DataValidation"))

import DataValidation
from DataValidation import ApplicationWindow, CustomDelegate


# Same columns as V4_DataValidation/data.csv, trimmed so startup stays small.
# read_csv_and_populate_table keeps the header line as row 0.
STARTUP_CSV = """Zone,Replication,Protein,Moisture,Yield,SampleSize
Zone1,1,12.2,13,20,4
Zone1,2,12.6,13,19,4.1
Zone2,1,16,13,18.1,4
"""

PROTEIN_COLUMN = 2


@pytest.fixture
def app_window(qtbot, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "data.csv").write_text(STARTUP_CSV)
    monkeypatch.chdir(work)

    window = ApplicationWindow()
    qtbot.addWidget(window)
    return window


def _editor(delegate, table, index):
    editor = delegate.createEditor(table, QStyleOptionViewItem(), index)
    assert isinstance(editor, QLineEdit)
    delegate.setEditorData(editor, index)
    return editor


def test_numeric_delegate_is_installed_on_column_2(app_window):
    """Column 2 uses CustomDelegate and opens a line edit on the current cell."""
    table = app_window.ui.tableWidget
    delegate = table.itemDelegateForColumn(PROTEIN_COLUMN)
    assert isinstance(delegate, CustomDelegate)
    assert not isinstance(table.itemDelegateForColumn(0), CustomDelegate)

    index = table.model().index(1, PROTEIN_COLUMN)
    editor = _editor(delegate, table, index)
    assert editor.text() == table.item(index.row(), index.column()).text()
    assert app_window.ui.Label_Title.text() == "Data Analysis App, Version 4"


@pytest.mark.parametrize("text,expected", [("15.5", 15.5), ("20", 20.0), ("-3.25", -3.25)])
def test_delegate_accepts_numeric_input(app_window, text, expected):
    """A numeric string in column 2 is stored as a float."""
    table = app_window.ui.tableWidget
    delegate = table.itemDelegateForColumn(PROTEIN_COLUMN)
    index = table.model().index(1, PROTEIN_COLUMN)
    editor = _editor(delegate, table, index)
    editor.setText(text)

    delegate.setModelData(editor, table.model(), index)

    stored = index.data(QtCore.Qt.ItemDataRole.EditRole)
    assert float(stored) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["abc", "", "12abc", " "])
def test_delegate_rejects_non_numeric_input(app_window, monkeypatch, text):
    """Non-numeric column-2 input warns and leaves the cell unchanged."""
    warnings = []

    def fake_warning(parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(DataValidation.QMessageBox, "warning", fake_warning)

    table = app_window.ui.tableWidget
    delegate = table.itemDelegateForColumn(PROTEIN_COLUMN)
    index = table.model().index(1, PROTEIN_COLUMN)
    before = index.data(QtCore.Qt.ItemDataRole.EditRole)
    editor = _editor(delegate, table, index)
    editor.setText(text)

    delegate.setModelData(editor, table.model(), index)

    assert warnings == [("Invalid Input", "Please enter a valid number.")]
    assert index.data(QtCore.Qt.ItemDataRole.EditRole) == before


def test_delegate_allows_text_outside_numeric_column(app_window, monkeypatch):
    """Only column 2 is checked; other columns accept plain text."""
    warnings = []

    def fake_warning(*args, **kwargs):
        warnings.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(DataValidation.QMessageBox, "warning", fake_warning)

    table = app_window.ui.tableWidget
    delegate = table.itemDelegateForColumn(PROTEIN_COLUMN)
    index = table.model().index(1, 0)
    editor = _editor(delegate, table, index)
    editor.setText("Zone9")

    delegate.setModelData(editor, table.model(), index)

    assert warnings == []
    assert index.data(QtCore.Qt.ItemDataRole.EditRole) == "Zone9"

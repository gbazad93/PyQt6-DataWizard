"""
Unit tests for the V3 MenuToolbarIntegration module.

Tests cover menu and toolbar actions, the slots they call, and icons
loaded from graphics/.
"""

import os
import sys
from pathlib import Path

import pytest
from PyQt6 import QtGui, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "V3_MenuToolbarIntegration"))

import MenuToolbarIntegration
from MenuToolbarIntegration import ApplicationWindow


STARTUP_CSV = """Zone,Protein,Yield
Zone1,10.0,20.0
Zone1,12.0,22.0
"""

OPENED_CSV = """Zone,Protein,Yield
Zone9,1.5,2.5
Zone9,3.5,4.5
"""

ICON_FILES = (
    "window_icon.png",
    "open_icon.png",
    "exit_icon.png",
    "about_icon.png",
    "data_analysis.png",
    "machine_learning.png",
    "reporting.png",
)


def _write_png(path):
    image = QtGui.QImage(16, 16, QtGui.QImage.Format.Format_ARGB32)
    image.fill(QtGui.QColor(80, 150, 150))
    assert image.save(str(path), "PNG")


def _menu(window, title):
    for action in window.menuBar().actions():
        menu = action.menu()
        if menu is not None and menu.title().replace("&", "") == title:
            return menu
    raise AssertionError(f"missing {title} menu")


def _action(menu, text):
    for action in menu.actions():
        if action.text() == text:
            return action
    raise AssertionError(f"missing {text} action")


@pytest.fixture
def app_window(qtbot, tmp_path, monkeypatch):
    graphics = tmp_path / "graphics"
    app_dir = tmp_path / "V3_MenuToolbarIntegration"
    graphics.mkdir()
    app_dir.mkdir()
    for name in ICON_FILES:
        _write_png(graphics / name)
    (app_dir / "data.csv").write_text(STARTUP_CSV)
    # The window loads ../graphics/*.png relative to the process cwd, which
    # is the version folder when the example is launched from there.
    monkeypatch.chdir(app_dir)

    window = ApplicationWindow()
    qtbot.addWidget(window)
    return window


def test_menu_and_toolbar_actions_exist(app_window):
    """File and Help actions, plus the three toolbar actions, are created."""
    file_menu = _menu(app_window, "File")
    help_menu = _menu(app_window, "Help")
    open_action = _action(file_menu, "&Open")
    exit_action = _action(file_menu, "&Exit")
    about_action = _action(help_menu, "&About")

    assert [action.text() for action in file_menu.actions() if not action.isSeparator()] == [
        "&Open",
        "&Exit",
    ]
    assert any(action.isSeparator() for action in file_menu.actions())
    assert open_action.shortcut() == QtGui.QKeySequence("Ctrl+O")
    assert open_action.statusTip() == "Open CSV File"
    assert exit_action.shortcut() == QtGui.QKeySequence("Ctrl+Q")
    assert exit_action.statusTip() == "Exit application"
    assert open_action.receivers(open_action.triggered) >= 1
    assert exit_action.receivers(exit_action.triggered) >= 1
    assert about_action.receivers(about_action.triggered) >= 1

    toolbars = app_window.findChildren(QtWidgets.QToolBar)
    assert len(toolbars) == 1
    assert [action.text() for action in toolbars[0].actions()] == [
        "Tool 1",
        "Tool 2",
        "Tool 3",
    ]


def test_open_action_loads_selected_csv(app_window, tmp_path, monkeypatch):
    """Open is wired to openFile and replaces the table with the chosen CSV."""
    chosen = tmp_path / "chosen.csv"
    chosen.write_text(OPENED_CSV)
    monkeypatch.setattr(
        MenuToolbarIntegration.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(chosen), "CSV Files (*.csv)"),
    )

    _action(_menu(app_window, "File"), "&Open").trigger()

    table = app_window.ui.tableWidget
    assert table.rowCount() == 3
    assert table.item(1, 0).text() == "Zone9"
    assert table.item(1, 1).text() == "1.5"
    assert table.item(2, 2).text() == "4.5"
    assert app_window.ui.Label_Title.text() == "Data Analysis App, Version 3"


def test_about_and_exit_actions(app_window, monkeypatch):
    """About shows the version dialog, and Exit closes the window."""
    shown = []

    def fake_exec(self):
        shown.append((self.windowTitle(), self.text()))
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)
    _action(_menu(app_window, "Help"), "&About").trigger()
    assert shown == [(
        "About Application",
        "PyQt6-DataWizard\nVersion 3: Learn about integrating advanced UI elements like Menus and Toolbars.",
    )]

    app_window.show()
    assert app_window.isVisible()
    _action(_menu(app_window, "File"), "&Exit").trigger()
    assert not app_window.isVisible()


def test_icons_resolve_from_graphics(app_window):
    """Menu, toolbar, and window icons load from the graphics folder."""
    actions = [
        _action(_menu(app_window, "File"), "&Open"),
        _action(_menu(app_window, "File"), "&Exit"),
        _action(_menu(app_window, "Help"), "&About"),
    ]
    actions.extend(app_window.findChildren(QtWidgets.QToolBar)[0].actions())

    assert not app_window.windowIcon().isNull()
    assert not app_window.windowIcon().pixmap(16, 16).isNull()
    for action in actions:
        assert not action.icon().isNull(), action.text()
        assert not action.icon().pixmap(16, 16).isNull(), action.text()

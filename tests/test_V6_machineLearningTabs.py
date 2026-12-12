"""
Unit tests for the V6 MachineLearningTabs module.

Tests cover that each tab is built, and that model selection switches the
estimator among SVR, Decision Tree, Random Forest, and K-NN.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

import pytest
from PyQt6 import QtCore, QtWidgets
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

import sklearn.ensemble
import sklearn.neighbors
import sklearn.tree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "V6_MachineLearningTabs"))

import MachineLearningTabs
from MachineLearningTabs import MachineLearningWindow


BUNDLED_CSV = REPO / "V6_MachineLearningTabs" / "data.csv"


@pytest.fixture
def ml_window(qtbot, monkeypatch):
    # MachineLearningWindow reads data.csv from the working directory, which
    # is this version folder when the example is launched from there.
    monkeypatch.chdir(BUNDLED_CSV.parent)
    window = MachineLearningWindow()
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


def test_each_tab_builds(ml_window):
    """Startup builds the SVR tab, the DT/RF/K-NN tab, and the empty extra tab."""
    tabs = ml_window.tab_widget
    assert tabs.count() == 3
    assert [tabs.tabText(index) for index in range(tabs.count())] == [
        "SVR",
        "DT/ RF/ K-NN Models",
        "Extra Model",
    ]
    assert tabs.widget(0) is ml_window.tab1
    assert tabs.widget(1) is ml_window.tab2
    assert tabs.widget(2) is ml_window.tab3
    assert ml_window.windowTitle() == "Machine Learning"

    assert ml_window.comboBox.parent() is ml_window.tab1
    assert [ml_window.comboBox.itemText(i) for i in range(ml_window.comboBox.count())] == [
        "linear",
        "poly",
        "rbf",
        "sigmoid",
    ]
    assert ml_window.horizontalSlider.parent() is ml_window.tab1
    assert (ml_window.horizontalSlider.minimum(), ml_window.horizontalSlider.maximum()) == (10, 50)
    assert ml_window.gammaSpinBox.parent() is ml_window.tab1
    assert ml_window.gammaSpinBox_2.parent() is ml_window.tab1
    assert ml_window.trainButton.parent() is ml_window.tab1
    assert ml_window.testButton.parent() is ml_window.tab1
    assert ml_window.trainButton.text() == "Train"
    assert ml_window.testButton.text() == "Test"
    assert ml_window.graphicsView.parent() is ml_window.tab1
    assert ml_window.graphicsView2.parent() is ml_window.tab1

    assert ml_window.model_combo_box.parent() is ml_window.tab2
    model_names = [
        ml_window.model_combo_box.itemText(i)
        for i in range(ml_window.model_combo_box.count())
    ]
    assert model_names == [
        "Decision Tree",
        "Random Forest",
        "K-Nearest Neighbors",
    ]
    assert ml_window.param_spin_box1.parent() is ml_window.tab2
    assert (ml_window.param_spin_box1.minimum(), ml_window.param_spin_box1.maximum()) == (1, 100)
    assert ml_window.param_spin_box2.parent() is ml_window.tab2
    assert ml_window.param_spin_box2.minimum() == 2
    assert ml_window.train_button2.parent() is ml_window.tab2
    assert ml_window.train_button2.text() == "Train Second Model"
    assert ml_window.graphics_view3.parent() is ml_window.tab2

    # setup_tab3 is a placeholder, so the third tab is present and empty.
    assert ml_window.tab3.layout() is None
    assert ml_window.tab3.children() == []

    assert Path("data.csv").resolve() == BUNDLED_CSV.resolve()
    assert ml_window.features_processed.shape[0] == len(ml_window.data)
    assert "Yield_bushels_per_ac" not in ml_window.features.columns


def _spy(real, sink):
    """Return a constructor that records the real estimator the tab builds.

    Tab 2 does not keep the fitted model on the window, so the test wraps the
    class the train slot imports and records the instance it constructs.
    """

    def factory(*args, **kwargs):
        model = real(*args, **kwargs)
        sink.append(model)
        return model

    return factory


def _train(window, qtbot, button, view, dialogs):
    """Click train and wait until that view shows a new plot, or a dialog opens."""
    previous = view.scene()
    qtbot.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: bool(dialogs)
        or (
            button.isEnabled()
            and view.scene() is not previous
            and view.scene() is not None
        ),
        timeout=20000,
    )
    assert dialogs == [], dialogs


def test_model_selection_switches_estimator(ml_window, qtbot, monkeypatch):
    """The SVR tab builds an SVR; the second tab's combo switches DT, RF, and K-NN."""
    dialogs = []

    def fake_warning(parent, title, text, *args, **kwargs):
        dialogs.append(f"{title}: {text}")
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fake_warning)

    built = []
    monkeypatch.setattr(MachineLearningTabs, "SVR", _spy(SVR, built))
    monkeypatch.setattr(sklearn.tree, "DecisionTreeRegressor", _spy(DecisionTreeRegressor, built))
    monkeypatch.setattr(
        sklearn.ensemble, "RandomForestRegressor", _spy(RandomForestRegressor, built)
    )
    monkeypatch.setattr(
        sklearn.neighbors, "KNeighborsRegressor", _spy(KNeighborsRegressor, built)
    )

    # gammaSpinBox_2 is the epsilon control read by train_model.
    ml_window.comboBox.setCurrentText("poly")
    ml_window.gammaSpinBox.setValue(0.25)
    ml_window.gammaSpinBox_2.setValue(0.05)
    ml_window.horizontalSlider.setValue(20)
    before = len(built)
    _train(ml_window, qtbot, ml_window.trainButton, ml_window.graphicsView, dialogs)
    created = built[before:]
    assert len(created) == 1
    svr = created[0]
    assert type(svr) is SVR
    assert svr is ml_window.svr
    assert svr.kernel == "poly"
    assert svr.gamma == pytest.approx(0.25)
    assert svr.epsilon == pytest.approx(0.05)
    assert ml_window.graphicsView2.scene() is not None
    assert ml_window.graphicsView2.scene().items()

    second_tab = [
        (
            "Decision Tree",
            DecisionTreeRegressor,
            {"max_depth": 5, "min_samples_split": 4},
        ),
        (
            "Random Forest",
            RandomForestRegressor,
            {"n_estimators": 4, "max_depth": 3},
        ),
        (
            "K-Nearest Neighbors",
            KNeighborsRegressor,
            {"n_neighbors": 4},
        ),
    ]
    for label, cls, params in second_tab:
        ml_window.model_combo_box.setCurrentText(label)
        values = list(params.values())
        ml_window.param_spin_box1.setValue(values[0])
        if len(values) > 1:
            ml_window.param_spin_box2.setValue(values[1])
        else:
            # K-NN reads only the first spin box. A different second value
            # must not become n_neighbors.
            ml_window.param_spin_box2.setValue(9)

        before = len(built)
        _train(ml_window, qtbot, ml_window.train_button2, ml_window.graphics_view3, dialogs)
        created = [model for model in built[before:] if type(model) is cls]
        assert len(created) == 1, (label, [type(model) for model in built[before:]])
        model = created[0]
        for name, value in params.items():
            assert model.get_params()[name] == value
        assert ml_window.graphics_view3.scene().items()

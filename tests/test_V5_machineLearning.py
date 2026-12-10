"""
Unit tests for the V5 MachineLearning module.

Tests cover preprocessing of the bundled data.csv, train/test split shapes
for the slider ratio, and finite scores after SVR training.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "V5_MachineLearning"))

from MachineLearning import MachineLearningWindow


BUNDLED_CSV = REPO / "V5_MachineLearning" / "data.csv"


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


def test_bundled_csv_is_loaded_and_preprocessed(ml_window):
    """Startup reads V5's data.csv and builds a feature matrix from it."""
    bundled = pd.read_csv(BUNDLED_CSV)
    assert Path("data.csv").resolve() == BUNDLED_CSV.resolve()
    assert list(ml_window.data.columns) == list(bundled.columns)
    assert len(ml_window.data) == len(bundled)
    assert "Yield_bushels_per_ac" not in ml_window.features.columns
    assert ml_window.target.name == "Yield_bushels_per_ac"
    assert not ml_window.target.isna().any()
    assert ml_window.features_processed.shape[0] == len(ml_window.data)
    # Zone is one-hot encoded, so the processed matrix is wider than the raw features.
    assert ml_window.features_processed.shape[1] > ml_window.features.shape[1]


def _train(window, qtbot, monkeypatch, test_percent):
    """Fit SVR on the UI thread's worker and wait until the window is idle."""
    dialogs = []

    def fake_warning(parent, title, text, *args, **kwargs):
        dialogs.append(f"{title}: {text}")
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fake_warning)

    window.comboBox.setCurrentText("linear")
    window.gammaSpinBox.setValue(0.25)
    window.gammaSpinBox_2.setValue(0.05)
    window.horizontalSlider.setValue(test_percent)
    window.svr = None

    qtbot.mouseClick(window.trainButton, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: window.svr is not None and window.trainButton.isEnabled(),
        timeout=20000,
    )
    assert dialogs == [], dialogs


def test_train_test_split_shapes_follow_slider(ml_window, qtbot, monkeypatch):
    """The slider percent is the test_size passed to train_test_split."""
    n_rows = ml_window.features_processed.shape[0]
    for test_percent in (20, 40):
        _train(ml_window, qtbot, monkeypatch, test_percent)
        reference_x_train, reference_x_test, reference_y_train, reference_y_test = train_test_split(
            ml_window.features_processed,
            ml_window.target,
            test_size=test_percent / 100.0,
            random_state=42,
        )
        assert ml_window.X_train.shape == reference_x_train.shape
        assert ml_window.X_test.shape == reference_x_test.shape
        assert np.allclose(np.asarray(ml_window.X_train), np.asarray(reference_x_train))
        assert np.allclose(np.asarray(ml_window.X_test), np.asarray(reference_x_test))
        assert np.allclose(np.asarray(ml_window.y_train), np.asarray(reference_y_train))
        assert np.allclose(np.asarray(ml_window.y_test), np.asarray(reference_y_test))
        assert ml_window.X_train.shape[0] + ml_window.X_test.shape[0] == n_rows
        assert ml_window.X_train.shape[1] == ml_window.features_processed.shape[1]
        assert ml_window.X_test.shape[1] == ml_window.X_train.shape[1]
        assert len(ml_window.y_train) == ml_window.X_train.shape[0]
        assert len(ml_window.y_test) == ml_window.X_test.shape[0]
        assert ml_window.X_train.shape[0] > 0
        assert ml_window.X_test.shape[0] > 0
        # A float test_size lands within one row of the requested ratio.
        assert abs(ml_window.X_test.shape[0] / n_rows - test_percent / 100.0) <= (1 / n_rows)


def test_model_trains_on_bundled_csv_with_finite_metrics(ml_window, qtbot, monkeypatch):
    """SVR fits the bundled dataset, and R2 and MSE are finite."""
    _train(ml_window, qtbot, monkeypatch, 20)

    assert isinstance(ml_window.svr, SVR)
    assert ml_window.svr.kernel == "linear"
    assert ml_window.svr.epsilon == pytest.approx(0.05)
    assert ml_window.svr.gamma == pytest.approx(0.25)

    y_pred_test = ml_window.svr.predict(ml_window.X_test)
    y_pred_train = ml_window.svr.predict(ml_window.X_train)
    r2 = float(r2_score(ml_window.y_test, y_pred_test))
    mse = float(mean_squared_error(ml_window.y_test, y_pred_test))
    assert math.isfinite(r2)
    assert math.isfinite(mse)
    assert mse >= 0
    assert all(math.isfinite(float(value)) for value in y_pred_test)
    assert all(math.isfinite(float(value)) for value in y_pred_train)

    shown = []

    def fake_exec(self):
        shown.append((self.windowTitle(), self.text()))
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)
    qtbot.mouseClick(ml_window.testButton, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: bool(shown) and ml_window.testButton.isEnabled(),
        timeout=10000,
    )

    title, text = shown[0]
    assert title == "Test Results"
    displayed = float(text.removeprefix("R2 Score:").strip())
    assert math.isfinite(displayed)
    assert displayed == pytest.approx(r2, abs=0.01)

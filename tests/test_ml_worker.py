"""Background training must leave the GUI thread free to repaint.

The worker runs scikit-learn ``fit`` / ``predict`` on a ``QThread`` and emits
``finished`` on the GUI thread. Train and Test stay disabled until that
signal (or ``error``) is delivered.
"""

import importlib
import os
import sys
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "V5_MachineLearning"))
sys.path.insert(0, str(REPO / "V6_MachineLearningTabs"))

from PyQt6 import QtCore, QtWidgets

from ml_worker import BackgroundTask


@pytest.fixture
def task(qtbot):
    background = BackgroundTask()
    yield background
    background.shutdown()


def test_fit_and_predict_run_off_gui_thread(task, qtbot):
    """``fit``/``predict`` run off the main thread and ``finished`` returns them."""
    import numpy as np
    from sklearn.svm import SVR

    main_ident = threading.get_ident()
    slot_ident = []

    def work():
        model = SVR(kernel="linear")
        x_values = np.arange(20, dtype=float).reshape(-1, 1)
        y_values = x_values.ravel() * 0.5 + 1.0
        model.fit(x_values, y_values)
        predicted = model.predict(x_values)
        return {
            "thread": threading.get_ident(),
            "n": int(predicted.shape[0]),
            "mean": float(predicted.mean()),
        }

    task.finished.connect(
        lambda result: slot_ident.append(threading.get_ident()))

    with qtbot.waitSignal(task.finished, timeout=10000) as blocker:
        assert task.start(work)

    result = blocker.args[0]
    assert result["thread"] != main_ident
    assert result["n"] == 20
    # y = 0.5x + 1 on x = 0..19 has mean 5.75; linear SVR stays near that line.
    assert result["mean"] == pytest.approx(5.75, abs=1.0)
    assert slot_ident == [main_ident]
    qtbot.waitUntil(lambda: not task.is_running(), timeout=5000)


def test_fit_error_emits_error_signal(task, qtbot):
    """A failure inside ``fit`` is delivered on ``error``, not raised across threads."""
    finished = []
    task.finished.connect(lambda result: finished.append(result))

    def work():
        class _Model:
            def fit(self, x_values, y_values):
                raise ValueError("fit failed")

        _Model().fit([[0.0]], [0.0])

    with qtbot.waitSignal(task.error, timeout=5000) as blocker:
        assert task.start(work)

    assert blocker.args == ["ValueError: fit failed"]
    assert finished == []
    qtbot.waitUntil(lambda: not task.is_running(), timeout=5000)


def _small_dataset(self, file_path):
    import numpy as np

    self.data = True
    self.features_processed = np.linspace(0.0, 1.0, 160).reshape(80, 2)
    self.target = np.linspace(0.0, 1.0, 80)


def _open_window(monkeypatch, module_name):
    module = importlib.import_module(module_name)
    monkeypatch.setattr(
        module.MachineLearningWindow,
        "read_and_preprocess_data",
        _small_dataset,
    )
    window = module.MachineLearningWindow()
    window.horizontalSlider.setValue(40)
    return window


@pytest.mark.parametrize("module_name", ["MachineLearning", "MachineLearningTabs"])
def test_train_button_disabled_while_fit_runs_off_thread(qtbot, monkeypatch, module_name):
    import numpy as np
    from sklearn.svm import SVR

    window = _open_window(monkeypatch, module_name)
    qtbot.addWidget(window)
    window.show()

    entered = threading.Event()
    release = threading.Event()
    fit_threads = []

    def blocking_fit(self, x_values, y_values, sample_weight=None):
        fit_threads.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release fit")
        return self

    def fake_predict(self, x_values):
        return np.zeros(x_values.shape[0])

    monkeypatch.setattr(SVR, "fit", blocking_fit)
    monkeypatch.setattr(SVR, "predict", fake_predict)

    try:
        qtbot.mouseClick(window.trainButton, QtCore.Qt.MouseButton.LeftButton)
        assert entered.wait(5)
        assert window.trainButton.isEnabled() is False
        assert window.testButton.isEnabled() is False
        assert window.progressBar.isVisible()
        release.set()
        qtbot.waitUntil(lambda: window.trainButton.isEnabled(), timeout=10000)
    finally:
        release.set()

    assert window.testButton.isEnabled()
    assert window.progressBar.isVisible() is False
    assert fit_threads
    assert fit_threads[0] != threading.get_ident()
    assert window.graphicsView.scene() is not None
    assert window.graphicsView.scene().items()


def test_training_error_reenables_buttons_and_uses_message_box(qtbot, monkeypatch):
    from sklearn.svm import SVR

    window = _open_window(monkeypatch, "MachineLearning")
    qtbot.addWidget(window)
    window.show()

    def bad_fit(self, x_values, y_values, sample_weight=None):
        raise RuntimeError("fit failed")

    dialogs = []

    def fake_warning(parent, title, text, *args, **kwargs):
        dialogs.append((title, text))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(SVR, "fit", bad_fit)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fake_warning)

    qtbot.mouseClick(window.trainButton, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: bool(dialogs) and window.trainButton.isEnabled(),
        timeout=5000,
    )

    assert dialogs[0][0] == "Training Error"
    assert "fit failed" in dialogs[0][1]
    assert window.testButton.isEnabled()
    assert window.progressBar.isVisible() is False


def test_test_button_predict_runs_off_gui_thread(qtbot, monkeypatch):
    import numpy as np
    from sklearn.svm import SVR

    window = _open_window(monkeypatch, "MachineLearning")
    qtbot.addWidget(window)
    window.show()

    monkeypatch.setattr(SVR, "fit", lambda self, x, y, sample_weight=None: self)

    predict_threads = []

    def fast_predict(self, x_values):
        predict_threads.append(threading.get_ident())
        return np.zeros(x_values.shape[0])

    monkeypatch.setattr(SVR, "predict", fast_predict)
    qtbot.mouseClick(window.trainButton, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: window.trainButton.isEnabled() and window.svr is not None,
        timeout=10000,
    )

    entered = threading.Event()
    release = threading.Event()
    shown = []

    def blocking_predict(self, x_values):
        predict_threads.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release predict")
        return np.zeros(x_values.shape[0])

    def fake_exec(self):
        shown.append((self.windowTitle(), self.text()))
        return 0

    monkeypatch.setattr(SVR, "predict", blocking_predict)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)

    try:
        qtbot.mouseClick(window.testButton, QtCore.Qt.MouseButton.LeftButton)
        assert entered.wait(5)
        assert window.testButton.isEnabled() is False
        assert window.trainButton.isEnabled() is False
        release.set()
        qtbot.waitUntil(
            lambda: window.testButton.isEnabled() and bool(shown),
            timeout=5000,
        )
    finally:
        release.set()

    assert predict_threads
    assert any(ident != threading.get_ident() for ident in predict_threads)
    assert shown[0][0] == "Test Results"
    assert shown[0][1].startswith("R2 Score:")


def test_v6_second_model_fit_runs_off_thread(qtbot, monkeypatch):
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor

    window = _open_window(monkeypatch, "MachineLearningTabs")
    qtbot.addWidget(window)
    window.show()

    entered = threading.Event()
    release = threading.Event()
    fit_threads = []

    def blocking_fit(self, x_values, y_values, *args, **kwargs):
        fit_threads.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release fit")
        return self

    def fake_predict(self, x_values):
        return np.zeros(x_values.shape[0])

    monkeypatch.setattr(DecisionTreeRegressor, "fit", blocking_fit)
    monkeypatch.setattr(DecisionTreeRegressor, "predict", fake_predict)

    try:
        qtbot.mouseClick(window.train_button2, QtCore.Qt.MouseButton.LeftButton)
        assert entered.wait(5)
        assert window.train_button2.isEnabled() is False
        assert window.trainButton.isEnabled() is False
        assert window.progressBar.isVisible()
        release.set()
        qtbot.waitUntil(lambda: window.train_button2.isEnabled(), timeout=10000)
    finally:
        release.set()

    assert fit_threads[0] != threading.get_ident()
    assert window.progressBar.isVisible() is False
    assert window.graphics_view3.scene() is not None
    assert window.graphics_view3.scene().items()


def test_v5_real_svr_fit_populates_plots(qtbot, monkeypatch):
    """Train against the bundled CSV; fit itself still happens off the GUI thread."""
    from sklearn.svm import SVR

    monkeypatch.chdir(REPO / "V5_MachineLearning")
    import MachineLearning

    fit_threads = []
    real_fit = SVR.fit

    def wrapped_fit(self, *args, **kwargs):
        fit_threads.append(threading.get_ident())
        return real_fit(self, *args, **kwargs)

    dialogs = []

    def fake_warning(parent, title, text, *args, **kwargs):
        dialogs.append((title, text))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(SVR, "fit", wrapped_fit)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", fake_warning)

    window = MachineLearning.MachineLearningWindow()
    qtbot.addWidget(window)
    window.show()
    window.comboBox.setCurrentText("linear")

    qtbot.mouseClick(window.trainButton, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.trainButton.isEnabled() and window.svr is not None, timeout=15000)

    assert dialogs == []
    assert fit_threads
    assert fit_threads[0] != threading.get_ident()
    assert window.graphicsView.scene() is not None
    assert window.graphicsView2.scene() is not None
    assert window.progressBar.isVisible() is False

"""Run scikit-learn fit/predict off the Qt GUI thread.

The window creates an ``MLJobController``, hands it a callable that only
touches model data, and updates widgets from the ``finished`` callback.
That callback always runs on the thread that owns the controller (the GUI
thread). The worker never touches widgets.
"""

from PyQt6.QtCore import QCoreApplication, QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QMessageBox


class FitWorker(QObject):
    """Execute one callable on the thread this object is moved to.

    ``finished`` carries the callable's return value. ``error`` carries
    ``ExceptionType: message`` when the callable raises.
    """

    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    @pyqtSlot()
    def run(self):
        try:
            result = self._fn()
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)
        finally:
            # Drop the closure so training data can be freed with the worker.
            self._fn = None


class BackgroundTask(QObject):
    """Own a ``QThread`` + ``FitWorker`` and re-emit the result on this thread.

    Create the task on the GUI thread, connect ``finished`` / ``error``, then
    call ``start``. Both signals are delivered on the task's thread, so their
    slots may update widgets.
    """

    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._worker = None
        self._retired = []
        self._running = False
        self._generation = 0
        self._accept = True

    def is_running(self):
        return self._running

    def start(self, fn):
        """Run ``fn`` in the background. Return False if a job is in progress."""
        if self._running:
            return False

        self._retire_current()
        self._generation += 1
        generation = self._generation

        thread = QThread()
        thread.generation = generation
        worker = FitWorker(fn)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(
            self._emit_finished, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(
            self._emit_error, Qt.ConnectionType.QueuedConnection)
        # Invoke quit() on the worker thread. An auto connection would queue
        # it to the GUI thread, which is blocked inside wait() during shutdown.
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        worker.error.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(
            self._release, Qt.ConnectionType.QueuedConnection)

        self._thread = thread
        self._worker = worker
        self._running = True
        thread.start()
        return True

    @pyqtSlot(object)
    def _emit_finished(self, result):
        # The fit is done. Clear the flag before notifying so a slot may
        # start another job; the previous thread is only shutting down.
        self._running = False
        if self._accept:
            self.finished.emit(result)

    @pyqtSlot(str)
    def _emit_error(self, message):
        self._running = False
        if self._accept:
            self.error.emit(message)

    @pyqtSlot()
    def _release(self):
        sender = self.sender()
        generation = getattr(sender, "generation", None)
        if sender is self._thread:
            # Keep the Python wrapper. ~QThread waits without releasing the
            # GIL, so dropping the last reference here deadlocks if the
            # worker thread is still inside Python.
            self._retired.append((self._thread, self._worker))
            self._thread = None
            self._worker = None
        if generation == self._generation:
            self._running = False
        # The sender is mid-delivery. Reap only older threads.
        self._reap(keep=sender)

    def _retire_current(self):
        thread = self._thread
        worker = self._worker
        if thread is None:
            return
        self._thread = None
        self._worker = None
        if thread.isRunning():
            thread.quit()
            thread.wait()
        # Leave the pair for _release / shutdown. Destroying it now races
        # the queued finished signal, whose sender would dangle.
        self._retired.append((thread, worker))

    def _reap(self, keep=None):
        """Drop finished wrappers on this thread, worker before QThread."""
        still = []
        finished_workers = []
        finished_threads = []
        for thread, worker in self._retired:
            if thread is keep or (thread is not None and thread.isRunning()):
                still.append((thread, worker))
            else:
                finished_workers.append(worker)
                finished_threads.append(thread)
        self._retired = still
        thread = None
        worker = None
        finished_workers.clear()
        finished_threads.clear()

    def shutdown(self):
        """Stop accepting results and wait until the worker thread exits."""
        self._accept = False
        self.blockSignals(True)
        # Drop queued finished/error deliveries before the wrappers go away.
        QCoreApplication.removePostedEvents(self)
        self._retire_current()
        self._running = False
        for thread, _worker in self._retired:
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait()
        self._reap()


class MLJobController(QObject):
    """Disable train/predict buttons and show an indeterminate progress bar.

    ``on_success`` is invoked on the GUI thread with the worker's return
    value. Exceptions from that callback and from the worker are reported
    with ``QMessageBox.warning``, which is how these windows already report
    data errors.
    """

    def __init__(self, parent, buttons, progress_bar, status_bar):
        super().__init__(parent)
        self._buttons = list(buttons)
        self._progress = progress_bar
        self._status = status_bar
        self._on_success = None
        self._error_title = "Training Error"
        self._busy = False
        self._task = BackgroundTask(self)
        self._task.finished.connect(self._finished)
        self._task.error.connect(self._failed)

    def start(self, fn, on_success, message, error_title):
        """Start ``fn``. Return False when a job is already running."""
        if self._busy or self._task.is_running():
            return False
        self._busy = True
        self._on_success = on_success
        self._error_title = error_title
        self._set_busy(True, message)
        if not self._task.start(fn):
            self._busy = False
            self._on_success = None
            self._set_busy(False)
            return False
        return True

    def shutdown(self):
        try:
            self._task.finished.disconnect(self._finished)
        except TypeError:
            pass
        try:
            self._task.error.disconnect(self._failed)
        except TypeError:
            pass
        self._task.shutdown()

    @pyqtSlot(object)
    def _finished(self, result):
        callback = self._on_success
        self._on_success = None
        try:
            if callback is not None:
                callback(result)
        except Exception as exc:
            self._mark_idle()
            QMessageBox.warning(
                self.parent(),
                self._error_title,
                f"{type(exc).__name__}: {exc}",
            )
        else:
            self._mark_idle()

    @pyqtSlot(str)
    def _failed(self, message):
        self._on_success = None
        self._mark_idle()
        QMessageBox.warning(self.parent(), self._error_title, message)

    def _mark_idle(self):
        self._busy = False
        self._set_busy(False)

    def _set_busy(self, busy, message=""):
        for button in self._buttons:
            button.setEnabled(not busy)
        self._progress.setVisible(busy)
        if busy:
            self._status.showMessage(message)
        else:
            self._status.clearMessage()

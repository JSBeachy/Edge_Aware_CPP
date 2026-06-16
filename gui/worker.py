"""Worker: runs a heavy model operation off the UI thread.

The reachability IK pass and coacd decomposition take seconds to minutes; running
them on the GUI thread would freeze the window.  ``Worker`` wraps a single
callable and is moved onto a ``QThread`` by the controller.  The callable
receives a ``progress`` function it can call with status strings, which are
re-emitted as a Qt signal (queued onto the UI thread).
"""

from PySide6.QtCore import QObject, Signal, Slot


class Worker(QObject):
    progress = Signal(str)
    finished = Signal()
    failed   = Signal(str)

    def __init__(self, fn):
        """``fn`` is a callable taking one argument: a ``progress(str)`` emitter."""
        super().__init__()
        self._fn = fn

    @Slot()
    def run(self):
        try:
            self._fn(self.progress.emit)
        except Exception as exc:                      # surface the failure to the UI
            import traceback
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit()

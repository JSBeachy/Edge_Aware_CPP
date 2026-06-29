"""Runnable entry point for the segmentation GUI.

Start the GUI by running this file directly (e.g. the Run button in your IDE, or
``python gui/main.py``).  It also backs ``python -m gui`` via ``__main__.py``.
"""

import os
import sys

# pyvistaqt resolves its Qt binding through qtpy; pin it to PySide6 before import.
os.environ.setdefault("QT_API", "pyside6")

# Allow running this file directly (then sys.path[0] is gui/, not the project
# root) so that the ``gui`` package imports below still resolve.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PySide6.QtWidgets import QApplication

from gui.model import SegmentationModel
from gui.view import MainWindow
from gui.controller import Controller


def main():
    app = QApplication(sys.argv)
    model = SegmentationModel()
    view = MainWindow()
    controller = Controller(model, view)   # noqa: F841  (keeps wiring alive)
    view.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
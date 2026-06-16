"""Entry point: ``python -m gui``."""

import os
# pyvistaqt resolves its Qt binding through qtpy; pin it to PySide6 before import.
os.environ.setdefault("QT_API", "pyside6")

import sys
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

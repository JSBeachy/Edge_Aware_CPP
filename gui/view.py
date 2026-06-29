"""View: the Qt window, control panel, and embedded PyVista viewport.

Passive: it builds widgets, emits high-level signals on user interaction
(``loadRequested``, ``poseEdited``, ``methodChanged``, ``runRequested``), and
exposes methods the controller calls to update what is shown.  Parameter controls
for the selected segmentation method are built dynamically from specs the
controller supplies.
"""

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QPushButton, QLabel, QSlider, QDoubleSpinBox, QSpinBox, QComboBox,
    QFileDialog, QFrame,
)
from pyvistaqt import QtInteractor

from gui import segmentation_methods as sm

NONE_LABEL = "— none —"


class PoseControl(QWidget):
    """A labelled slider + spin box kept in sync, emitting a float on change."""

    valueChanged = Signal(float)

    def __init__(self, label, minimum, maximum, step, initial):
        super().__init__()
        self._min, self._step = minimum, step
        self._n = int(round((maximum - minimum) / step))

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self._n)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(minimum, maximum)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(3)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setFixedWidth(22)
        lay.addWidget(lbl)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)

        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.set_value(initial)

    def _to_slider(self, value):
        return int(round((value - self._min) / self._step))

    def _from_slider(self, ipos):
        value = self._min + ipos * self._step
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.valueChanged.emit(value)

    def _from_spin(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_slider(value))
        self.slider.blockSignals(False)
        self.valueChanged.emit(value)

    def value(self):
        return self.spin.value()

    def set_value(self, value):
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(value)
        self.slider.setValue(self._to_slider(value))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)


class StageWidget(QGroupBox):
    """One level of the segmentation hierarchy: a method picker + its parameters.

    Stages after the first allow a "none" choice so the hierarchy can stop early.
    Parameter widgets rebuild themselves from ``segmentation_methods.METHODS`` when
    the method changes.
    """

    def __init__(self, title, allow_none):
        super().__init__(title)
        self.combo = QComboBox()
        names = list(sm.METHODS.keys())
        self.combo.addItems(([NONE_LABEL] if allow_none else []) + names)

        self.param_form = QFormLayout()
        lay = QVBoxLayout(self)
        lay.addWidget(self.combo)
        lay.addLayout(self.param_form)

        self._param_widgets = {}
        self.combo.currentTextChanged.connect(self._rebuild)
        self._rebuild(self.combo.currentText())

    def _rebuild(self, name):
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets = {}
        for p in sm.METHODS.get(name, {}).get("params", []):
            if p.kind == "int":
                w = QSpinBox()
                w.setRange(int(p.minimum), int(p.maximum))
                w.setSingleStep(int(p.step))
                w.setValue(int(p.default))
            else:
                w = QDoubleSpinBox()
                w.setRange(p.minimum, p.maximum)
                w.setSingleStep(p.step)
                w.setDecimals(p.decimals)
                w.setValue(p.default)
            self._param_widgets[p.name] = w
            self.param_form.addRow(p.label, w)

    def method(self):
        text = self.combo.currentText()
        return None if text == NONE_LABEL else text

    def params(self):
        return {name: w.value() for name, w in self._param_widgets.items()}


class MainWindow(QMainWindow):

    loadRequested = Signal()
    poseEdited    = Signal(list, list)     # position [x,y,z], orientation [r,p,y]
    runRequested  = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Edge-Aware CPP — Mesh Segmentation")
        self.resize(1500, 950)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        panel = QVBoxLayout()
        panel_w = QWidget()
        panel_w.setFixedWidth(340)
        panel_w.setLayout(panel)
        root.addWidget(panel_w)

        # Mesh group
        mesh_group = QGroupBox("Mesh")
        mg = QVBoxLayout(mesh_group)
        self.load_btn = QPushButton("Load mesh…")
        self.mesh_label = QLabel("(no mesh loaded)")
        self.mesh_label.setWordWrap(True)
        self.mesh_label.setStyleSheet("color: #888;")
        mg.addWidget(self.load_btn)
        mg.addWidget(self.mesh_label)
        panel.addWidget(mesh_group)

        # Pose group (display only)
        pose_group = QGroupBox("Mesh pose (display)")
        pg = QVBoxLayout(pose_group)
        self.ctl_x = PoseControl("X", -1.0, 1.0, 0.005, 0.0)
        self.ctl_y = PoseControl("Y", -1.0, 1.0, 0.005, 0.0)
        self.ctl_z = PoseControl("Z", -1.0, 1.0, 0.005, 0.0)
        self.ctl_r = PoseControl("R", -np.pi, np.pi, 0.01, 0.0)
        self.ctl_p = PoseControl("P", -np.pi, np.pi, 0.01, 0.0)
        self.ctl_w = PoseControl("Yaw", -np.pi, np.pi, 0.01, 0.0)
        for c in (self.ctl_x, self.ctl_y, self.ctl_z, self.ctl_r, self.ctl_p, self.ctl_w):
            pg.addWidget(c)
            c.valueChanged.connect(self._emit_pose)
        panel.addWidget(pose_group)

        # Segmentation group — hierarchical stages
        seg_group = QGroupBox("Segmentation (hierarchical)")
        sg = QVBoxLayout(seg_group)
        self.stage1 = StageWidget("Stage 1", allow_none=False)
        self.stage2 = StageWidget("Stage 2 (refine stage 1)", allow_none=True)
        self.stage3 = StageWidget("Stage 3 (refine stage 2)", allow_none=True)
        self.stages_widgets = [self.stage1, self.stage2, self.stage3]
        for sw in self.stages_widgets:
            sg.addWidget(sw)
        self.run_btn = QPushButton("Run segmentation")
        self.run_btn.setEnabled(False)
        sg.addWidget(self.run_btn)
        panel.addWidget(seg_group)

        # Status
        self.progress = QLabel("Load a mesh to begin.")
        self.progress.setWordWrap(True)
        self.progress.setFrameShape(QFrame.StyledPanel)
        self.progress.setMinimumHeight(48)
        self.progress.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        panel.addWidget(self.progress)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("font-family: monospace; font-size: 11px;")
        self.info.setFrameShape(QFrame.StyledPanel)
        self.info.setMinimumHeight(80)
        self.info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        panel.addWidget(self.info)
        panel.addStretch(1)

        # 3D viewport
        self.plotter = QtInteractor(central)
        self.plotter.set_background("dimgray")
        root.addWidget(self.plotter.interactor, 1)

        self.mesh_actor = None

        # Signals out
        self.load_btn.clicked.connect(self.loadRequested.emit)
        self.run_btn.clicked.connect(self.runRequested.emit)

    # ── Segmentation stages ─────────────────────────────────────────────────────

    def stages(self):
        """Selected stages as a list of ``(method_name, params)`` in order,
        skipping any stage left on "none"."""
        out = []
        for sw in self.stages_widgets:
            m = sw.method()
            if m:
                out.append((m, sw.params()))
        return out

    # ── Pose helpers ───────────────────────────────────────────────────────────

    def current_pose(self):
        pos = [self.ctl_x.value(), self.ctl_y.value(), self.ctl_z.value()]
        rpy = [self.ctl_r.value(), self.ctl_p.value(), self.ctl_w.value()]
        return pos, rpy

    def _emit_pose(self, *_):
        pos, rpy = self.current_pose()
        self.poseEdited.emit(pos, rpy)

    # ── Status helpers ─────────────────────────────────────────────────────────

    def set_progress(self, msg):
        self.progress.setText(msg)

    def set_info(self, msg):
        self.info.setText(msg)

    def open_mesh_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select mesh", "plane_segments", "Meshes (*.stl *.ply *.obj)")
        return path

    def set_busy(self, busy):
        self.load_btn.setEnabled(not busy)
        self.run_btn.setEnabled(not busy and self.run_btn_enabled)
        for sw in self.stages_widgets:
            sw.setEnabled(not busy)
        for c in (self.ctl_x, self.ctl_y, self.ctl_z,
                  self.ctl_r, self.ctl_p, self.ctl_w):
            c.setEnabled(not busy)

    run_btn_enabled = False
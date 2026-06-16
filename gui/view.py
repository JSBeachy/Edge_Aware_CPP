"""View: the Qt window, control panel, and embedded PyVista viewport.

The view is deliberately passive: it builds widgets, emits high-level signals when
the user interacts (``loadRequested``, ``poseEdited``, ``runRequested``), and
exposes methods the controller calls to update what is shown.  All domain logic
(FK, picking, analysis) lives in the controller/model.
"""

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QPushButton, QLabel, QSlider, QDoubleSpinBox, QSpinBox, QCheckBox,
    QFileDialog, QFrame,
)
from pyvistaqt import QtInteractor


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


class MainWindow(QMainWindow):

    loadRequested = Signal()
    poseEdited    = Signal(list, list)     # position [x,y,z], orientation [r,p,y]
    runRequested  = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Edge-Aware CPP — Segmentation")
        self.resize(1500, 950)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # ── Control panel ──────────────────────────────────────────────────────
        panel = QVBoxLayout()
        panel_w = QWidget()
        panel_w.setFixedWidth(330)
        panel_w.setLayout(panel)
        root.addWidget(panel_w)

        # Mesh group
        mesh_group = QGroupBox("Mesh")
        mg = QVBoxLayout(mesh_group)
        self.load_btn = QPushButton("Load mesh…")
        self.mesh_label = QLabel("(no mesh loaded)")
        self.mesh_label.setWordWrap(True)
        self.mesh_label.setStyleSheet("color: #888;")
        npr = QFormLayout()
        self.num_points = QSpinBox()
        self.num_points.setRange(100, 20000)
        self.num_points.setSingleStep(500)
        self.num_points.setValue(2000)
        npr.addRow("Sample points", self.num_points)
        mg.addWidget(self.load_btn)
        mg.addWidget(self.mesh_label)
        mg.addLayout(npr)
        panel.addWidget(mesh_group)

        # Pose group
        pose_group = QGroupBox("Mesh pose")
        pg = QVBoxLayout(pose_group)
        self.ctl_x = PoseControl("X", -1.0, 1.0, 0.005, 0.4)
        self.ctl_y = PoseControl("Y", -1.0, 1.0, 0.005, 0.0)
        self.ctl_z = PoseControl("Z", -0.5, 1.5, 0.005, 0.3)
        self.ctl_r = PoseControl("R", -np.pi, np.pi, 0.01, 0.0)
        self.ctl_p = PoseControl("P", -np.pi, np.pi, 0.01, 0.0)
        self.ctl_w = PoseControl("Yaw", -np.pi, np.pi, 0.01, 0.0)
        for c in (self.ctl_x, self.ctl_y, self.ctl_z, self.ctl_r, self.ctl_p, self.ctl_w):
            pg.addWidget(c)
            c.valueChanged.connect(self._emit_pose)
        panel.addWidget(pose_group)

        # Segmentation group
        seg_group = QGroupBox("Segmentation")
        sg = QFormLayout(seg_group)
        self.wrist_only = QCheckBox("Wrist-only (2 seeds, fast)")
        self.seg_radius = QDoubleSpinBox()
        self.seg_radius.setRange(0.005, 0.5)
        self.seg_radius.setSingleStep(0.005)
        self.seg_radius.setDecimals(3)
        self.seg_radius.setValue(0.05)
        self.run_btn = QPushButton("Run segmentation")
        self.run_btn.setEnabled(False)
        sg.addRow(self.wrist_only)
        sg.addRow("Cell radius", self.seg_radius)
        sg.addRow(self.run_btn)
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
        self.info.setMinimumHeight(120)
        self.info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        panel.addWidget(self.info)
        panel.addStretch(1)

        # ── 3D viewport ─────────────────────────────────────────────────────────
        self.plotter = QtInteractor(central)
        self.plotter.set_background("dimgray")
        root.addWidget(self.plotter.interactor, 1)

        # Actor handles (filled by the controller)
        self.mesh_actor = None
        self.link_actors = []

        # Signals out
        self.load_btn.clicked.connect(self.loadRequested.emit)
        self.run_btn.clicked.connect(self.runRequested.emit)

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
        for c in (self.ctl_x, self.ctl_y, self.ctl_z,
                  self.ctl_r, self.ctl_p, self.ctl_w):
            c.setEnabled(not busy)

    # The controller sets this once a mesh is loaded.
    run_btn_enabled = False

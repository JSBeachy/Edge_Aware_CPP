"""Controller: connects the view and model, owns rendering and the worker thread.

Heavy model operations (mesh load, segmentation) run on a ``Worker`` thread so the
UI stays responsive.  The controller turns segmentation labels into mesh colours
(per-vertex or per-triangle) and applies the display pose as the mesh actor's
transform matrix.  No robot / IK logic here — that is a future addition
(see ``gui/reachability_template.py``).
"""

import os
import numpy as np
import pyvista as pv
from PySide6.QtCore import QObject, QThread

from gui.worker import Worker


def _rpy_to_R(rpy):
    """Roll-pitch-yaw (XYZ intrinsic) -> 3x3 rotation matrix."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _pose_matrix(position, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy_to_R(rpy)
    T[:3, 3]  = position
    return T


def _label_colors(labels, n_expected):
    """Map integer labels -> RGB rows (grey for negative / unlabelled)."""
    labels = np.asarray(labels)
    valid = labels[labels >= 0]
    n = int(valid.max()) + 1 if valid.size else 1
    palette = np.random.default_rng(42).uniform(0.2, 0.9, (max(n, 1), 3))
    colors = np.full((n_expected, 3), 0.35, dtype=np.float32)
    ok = labels >= 0
    colors[ok] = palette[labels[ok] % n]
    return colors


class Controller(QObject):

    def __init__(self, model, view):
        super().__init__()
        self.model = model
        self.view = view

        self._thread = None
        self._worker = None
        self._on_success = None
        self._mesh_pv = None
        self._mesh_matrix = np.eye(4)

        view.loadRequested.connect(self.on_load)
        view.runRequested.connect(self.on_run)
        view.poseEdited.connect(self.on_pose_edited)

    # ── Thread plumbing ────────────────────────────────────────────────────────

    def _run_in_thread(self, fn, on_success):
        self.view.set_busy(True)
        self._on_success = on_success
        self._thread = QThread()
        self._worker = Worker(fn)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        # Connect to bound methods of this QObject (main-thread affinity) so the
        # completion handlers — which render — run on the main thread via a queued
        # connection.  Local closures would run on the worker thread (no QObject
        # receiver => direct connection) and touch the GL context off-thread,
        # which VTK reports as "wglMakeCurrent failed ... resource is in use".
        self._worker.progress.connect(self.view.set_progress)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._thread.start()

    def _cleanup_thread(self):
        self._thread.quit()
        self._thread.wait()
        self.view.set_busy(False)

    def _on_worker_finished(self):
        self._cleanup_thread()
        if self._on_success is not None:
            self._on_success()

    def _on_worker_failed(self, msg):
        self._cleanup_thread()
        self.view.set_progress(f"Error: {msg}")

    # ── Load ───────────────────────────────────────────────────────────────────

    def on_load(self):
        path = self.view.open_mesh_dialog()
        if not path:
            return
        self._run_in_thread(
            lambda progress: self.model.load_mesh(path, progress=progress),
            on_success=lambda: self._after_load(path),
        )

    def _after_load(self, path):
        mesh = self.model.mesh
        self.view.mesh_label.setText(os.path.basename(path))
        self.view.run_btn_enabled = True
        self.view.run_btn.setEnabled(True)

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        tris  = np.asarray(mesh.triangles, dtype=np.int32)
        faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int32), tris]).ravel()
        self._mesh_pv = pv.PolyData(verts, faces)

        self._refresh_mesh(colors=None, kind=None)
        self._apply_pose_to_view()
        self.view.plotter.reset_camera()
        self.view.set_info("Pick a method and run segmentation.")

    # ── Mesh rendering ─────────────────────────────────────────────────────────

    def _refresh_mesh(self, colors, kind):
        """(Re)add the mesh actor, plain or coloured by label, keeping its pose.

        Both colour paths previously stored their array under the same name
        ("rgb") in point_data vs cell_data; when both lingered on the reused
        PolyData, ``scalars="rgb"`` resolved to the point array by default and
        later runs of the other kind showed stale colours.  We clear both arrays
        every time and bind the scalars with an explicit ``preference``.
        """
        if self.view.mesh_actor is not None:
            self.view.plotter.remove_actor(self.view.mesh_actor)

        self._mesh_pv.point_data.pop("rgb", None)
        self._mesh_pv.cell_data.pop("rgb", None)

        if colors is None:
            actor = self.view.plotter.add_mesh(
                self._mesh_pv, color="lightgray", smooth_shading=True, opacity=1.0)
        elif kind == "vertex":
            self._mesh_pv.point_data["rgb"] = colors
            actor = self.view.plotter.add_mesh(
                self._mesh_pv, scalars="rgb", rgb=True, preference="point",
                smooth_shading=True, show_scalar_bar=False)
        else:  # triangle / cell colours
            self._mesh_pv.cell_data["rgb"] = colors
            actor = self.view.plotter.add_mesh(
                self._mesh_pv, scalars="rgb", rgb=True, preference="cell",
                show_scalar_bar=False)
        self.view.mesh_actor = actor
        actor.user_matrix = self._mesh_matrix
        self.view.plotter.render()

    def _apply_pose_to_view(self):
        pos, rpy = self.view.current_pose()
        self._mesh_matrix = _pose_matrix(pos, rpy)
        if self.view.mesh_actor is not None:
            self.view.mesh_actor.user_matrix = self._mesh_matrix
        self.view.plotter.render()

    # ── Pose edits (display only; segmentation is pose-invariant) ───────────────

    def on_pose_edited(self, pos, rpy):
        self.model.set_pose(pos, rpy)
        self._apply_pose_to_view()

    # ── Run segmentation ───────────────────────────────────────────────────────

    def on_run(self):
        if not self.model.is_loaded:
            return
        stages = self.view.stages()
        if not stages:
            return
        self._run_in_thread(
            lambda progress: self.model.run_segmentation(stages, progress=progress),
            on_success=self._after_run,
        )

    def _after_run(self):
        labels = self.model.labels
        kind = self.model.kind
        n_expected = (len(self._mesh_pv.points) if kind == "vertex"
                      else self._mesh_pv.n_cells)
        colors = _label_colors(labels, n_expected)
        self._refresh_mesh(colors=colors, kind=kind)
        self._apply_pose_to_view()
        n_seg = len(np.unique(labels[labels >= 0])) if len(labels) else 0
        self.view.set_info(
            f"Method: {self.model.method}\n"
            f"Labels: {kind}\n"
            f"Segments: {n_seg}")
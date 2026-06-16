"""Controller: connects the view and model, owns rendering and the worker thread.

Heavy model operations (mesh load, segmentation) are dispatched to a ``Worker`` on
a ``QThread`` so the UI stays responsive.  The controller also owns the PyVista
rendering details that bridge domain and view: building the mesh actor, loading
the robot link meshes, forward kinematics, surface picking, and cycling through a
point's valid robot configurations.
"""

import os
import numpy as np
import mujoco
import pyvista as pv
from scipy.spatial import cKDTree
from PySide6.QtCore import QObject, QThread

from Reachability_Parallel import _rpy_to_quat_wxyz, _quat_wxyz_to_R
from .worker import Worker


def _pose_matrix(position, rpy):
    """4x4 world transform for the mesh from position + RPY orientation."""
    T = np.eye(4)
    T[:3, :3] = _quat_wxyz_to_R(_rpy_to_quat_wxyz(rpy))
    T[:3, 3]  = position
    return T


class Controller(QObject):

    def __init__(self, model, view):
        super().__init__()
        self.model = model
        self.view = view

        self._thread = None
        self._worker = None

        self._mj_data = None
        self._mesh_pv = None          # canonical mesh as PolyData (display)
        self._mesh_matrix = np.eye(4)
        self._tree = None             # KDTree over world-frame surface points

        # Surface-pick / config-cycle state
        self._pick = {"idx": None, "valid": [], "cycle": 0}

        view.loadRequested.connect(self.on_load)
        view.runRequested.connect(self.on_run)
        view.poseEdited.connect(self.on_pose_edited)

    # ── Thread plumbing ────────────────────────────────────────────────────────

    def _run_in_thread(self, fn, on_success):
        self.view.set_busy(True)
        self._thread = QThread()
        self._worker = Worker(fn)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.view.set_progress)

        def cleanup():
            self._thread.quit()
            self._thread.wait()
            self.view.set_busy(False)

        def success():
            cleanup()
            on_success()

        def failure(msg):
            cleanup()
            self.view.set_progress(f"Error: {msg}")

        self._worker.finished.connect(success)
        self._worker.failed.connect(failure)
        self._thread.start()

    # ── Load ───────────────────────────────────────────────────────────────────

    def on_load(self):
        path = self.view.open_mesh_dialog()
        if not path:
            return
        num_points = self.view.num_points.value()
        pos, rpy = self.view.current_pose()
        self.model.set_pose(pos, rpy)   # store starting pose before construction

        self._run_in_thread(
            lambda progress: self.model.load_mesh(path, num_points, progress=progress),
            on_success=lambda: self._after_load(path),
        )

    def _after_load(self, path):
        reach = self.model.reach
        self.view.mesh_label.setText(os.path.basename(path))
        self.view.run_btn_enabled = True
        self.view.run_btn.setEnabled(True)
        self._mj_data = mujoco.MjData(reach.mj_model)

        # Canonical mesh -> PolyData (display); pose applied via actor matrix.
        verts = np.asarray(reach._canonical_mesh.vertices, dtype=np.float32)
        tris  = np.asarray(reach._canonical_mesh.triangles, dtype=np.int32)
        faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int32), tris]).ravel()
        self._mesh_pv = pv.PolyData(verts, faces)

        self._load_robot_actors(reach)
        self._refresh_mesh(colors=None)
        self._apply_pose_to_view()
        self._show_robot_config([0.0] * reach.n_joints)
        self._setup_picking()
        self.view.plotter.reset_camera()

    def _load_robot_actors(self, reach):
        for a in self.view.link_actors:
            self.view.plotter.remove_actor(a)
        mesh_dir = os.path.join(os.path.dirname(os.path.abspath(reach.urdf_path)),
                                "meshes", "irb120_3_58", "visual")
        link_files = ["base_link.stl"] + [f"link_{i}.stl" for i in range(1, 7)]
        actors = []
        for f in link_files:
            lm = pv.read(os.path.join(mesh_dir, f))
            actors.append(self.view.plotter.add_mesh(
                lm, color="darkorange", smooth_shading=True, pickable=False))
        self.view.link_actors = actors

    # ── Mesh rendering ─────────────────────────────────────────────────────────

    def _refresh_mesh(self, colors):
        """(Re)add the mesh actor, plain grey or coloured by cell, keeping its pose."""
        if self._mesh_actor() is not None:
            self.view.plotter.remove_actor(self._mesh_actor())
        if colors is None:
            actor = self.view.plotter.add_mesh(
                self._mesh_pv, color="lightgray", smooth_shading=True,
                opacity=0.9, pickable=True)
        else:
            self._mesh_pv.point_data["rgb"] = colors
            actor = self.view.plotter.add_mesh(
                self._mesh_pv, scalars="rgb", rgb=True, smooth_shading=True,
                opacity=0.9, show_scalar_bar=False, pickable=True)
        self.view.mesh_actor = actor
        actor.user_matrix = self._mesh_matrix

    def _mesh_actor(self):
        return self.view.mesh_actor

    def _apply_pose_to_view(self):
        pos, rpy = self.view.current_pose()
        self._mesh_matrix = _pose_matrix(pos, rpy)
        if self._mesh_actor() is not None:
            self._mesh_actor().user_matrix = self._mesh_matrix
        self.view.plotter.render()

    # ── Pose edits ─────────────────────────────────────────────────────────────

    def on_pose_edited(self, pos, rpy):
        # Move the displayed mesh instantly via its actor matrix.
        self._apply_pose_to_view()
        if not self.model.is_loaded:
            return
        # Keep the analysis object's world points in sync (cheap); this also
        # clears any prior results, so revert the colouring and robot/info.
        had_results = self.model.has_results
        self.model.set_pose(pos, rpy)
        if had_results:
            self._tree = None
            self._pick = {"idx": None, "valid": [], "cycle": 0}
            self._refresh_mesh(colors=None)
            self._apply_pose_to_view()
            self.view.set_info("")
            self.view.set_progress("Pose changed — re-run segmentation.")

    # ── Run segmentation ───────────────────────────────────────────────────────

    def on_run(self):
        if not self.model.is_loaded:
            return
        pos, rpy = self.view.current_pose()
        self.model.set_pose(pos, rpy)
        wrist_only = self.view.wrist_only.isChecked()
        seg_radius = self.view.seg_radius.value()
        self._run_in_thread(
            lambda progress: self.model.run_segmentation(
                wrist_only=wrist_only, seg_radius=seg_radius, progress=progress),
            on_success=self._after_run,
        )

    def _after_run(self):
        reach = self.model.reach
        cell_ids = np.asarray(reach.vertex_cell_ids)
        num = int(cell_ids.max()) + 1 if cell_ids.size and cell_ids.max() >= 0 else 0
        rng = np.random.default_rng(42)
        palette = rng.uniform(0.2, 0.9, (num + 1, 3))
        colors = np.array(
            [[0.8, 0.1, 0.1] if c == -1 else palette[c] for c in cell_ids],
            dtype=np.float32)
        self._refresh_mesh(colors=colors)
        self._apply_pose_to_view()
        self._tree = cKDTree(reach.points)
        self.view.set_info("Click a surface point to inspect robot configs.\n"
                           "Left/Right arrows cycle configurations.")

    # ── Robot FK ───────────────────────────────────────────────────────────────

    def _show_robot_config(self, q):
        reach = self.model.reach
        d = self._mj_data
        d.qpos[:] = q
        mujoco.mj_kinematics(reach.mj_model, d)
        T0 = np.eye(4)
        T0[:3, 3] = np.asarray(reach.base_position, dtype=float)
        self.view.link_actors[0].user_matrix = T0
        for li, bid in enumerate(reach.link_body_ids):
            T = np.eye(4)
            T[:3, :3] = _quat_wxyz_to_R(d.xquat[bid])
            T[:3, 3]  = d.xpos[bid]
            self.view.link_actors[li + 1].user_matrix = T
        self.view.plotter.render()

    # ── Surface picking + config cycling ───────────────────────────────────────

    def _setup_picking(self):
        plotter = self.view.plotter
        plotter.enable_surface_point_picking(
            callback=self._on_pick, left_clicking=True,
            show_message=False, pickable_window=False)
        plotter.add_key_event("Left",  lambda: self._cycle(-1))
        plotter.add_key_event("Right", lambda: self._cycle(+1))

    def _on_pick(self, point, *args):
        if self._tree is None or not self.model.has_results:
            return
        _, idx = self._tree.query(point)
        reach = self.model.reach
        keys = self.model.seed_keys
        sig = reach.signatures[idx]
        self._pick = {"idx": int(idx),
                      "valid": [k for k, v in enumerate(sig) if v],
                      "cycle": 0}
        if not self._pick["valid"]:
            self.view.set_info(f"Point {idx}: no reachable configuration.")
            return
        self._show_pick()

    def _cycle(self, direction):
        valid = self._pick["valid"]
        if not valid:
            return
        self._pick["cycle"] = (self._pick["cycle"] + direction) % len(valid)
        self._show_pick()

    def _show_pick(self):
        reach = self.model.reach
        keys = self.model.seed_keys
        idx = self._pick["idx"]
        valid = self._pick["valid"]
        ci = self._pick["cycle"]
        k = valid[ci]
        q = reach.solved_configs[idx][k]
        manip = reach.manipulabilities[idx][k]
        cell = int(reach.cell_ids[idx]) if len(reach.cell_ids) else -1
        if q is None:
            self.view.set_info(f"Point {idx} | {keys[k]}: no stored IK solution.")
            return
        self._show_robot_config(q)
        names = ", ".join(keys[v] for v in valid)
        self.view.set_info(
            f"Point {idx}  |  Cell {cell}\n"
            f"Config [{ci+1}/{len(valid)}]: {keys[k]}\n"
            f"Manipulability: {manip:.4f}\n"
            f"Valid ({len(valid)}): {names}\n"
            f"Left/Right arrows to cycle")

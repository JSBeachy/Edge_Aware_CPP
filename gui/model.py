"""Model: domain state for the segmentation GUI.

Qt-free.  Owns the loaded mesh (in a canonical, centred frame), the display pose,
and the latest segmentation result.  Mesh segmentation is pure geometry, so the
display pose is purely visual and never affects the result.

Robot-reachability segmentation is intentionally *not* wired in here yet — see
``gui/reachability_template.py`` for the future integration hook.
"""

import numpy as np
import open3d as o3d

from gui import segmentation_methods as sm


class SegmentationModel:

    def __init__(self):
        self.mesh = None              # canonical (centred) Open3D mesh
        self.mesh_path = None

        # Display pose (visual only).
        self.position    = [0.0, 0.0, 0.0]
        self.orientation = [0.0, 0.0, 0.0]

        # Latest result.
        self.kind = None              # "vertex" | "triangle" | None
        self.labels = None
        self.method = None

    # ── Heavy ops (run on the worker thread) ───────────────────────────────────

    def load_mesh(self, mesh_path, progress=None):
        """Load + clean a mesh, centre it at the origin, scale mm->m if it looks
        like millimetres.  Pose is applied separately as a display transform."""
        if progress:
            progress(f"Loading {mesh_path} ...")
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if not mesh.has_triangles():
            raise ValueError("Failed to load mesh (no triangles).")
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        mesh.compute_vertex_normals()

        diag = np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())
        if diag > 10.0:                       # almost certainly millimetres
            mesh.scale(0.001, center=mesh.get_center())
        mesh.translate(-mesh.get_center())    # canonical: centred at origin

        self.mesh = mesh
        self.mesh_path = mesh_path
        self.kind = self.labels = self.method = None
        if progress:
            progress(f"Mesh ready: {len(mesh.vertices)} verts, "
                     f"{len(mesh.triangles)} triangles.")

    def run_segmentation(self, stages, progress=None):
        """Run one or more segmentation stages hierarchically.

        ``stages`` is a list of ``(method_name, params)``; later stages re-segment
        each segment produced by the previous stage.
        """
        if self.mesh is None:
            raise RuntimeError("Load a mesh first.")
        kind, labels = sm.run_hierarchy(self.mesh, stages, progress=progress)
        self.kind, self.labels = kind, labels
        self.method = " -> ".join(name for name, _ in stages)
        n_seg = len(np.unique(labels[labels >= 0])) if len(labels) else 0
        if progress:
            progress(f"{self.method}: {n_seg} segments.")

    # ── Cheap ops (UI thread) ──────────────────────────────────────────────────

    def set_pose(self, position, orientation):
        self.position = list(position)
        self.orientation = list(orientation)

    # ── Accessors ──────────────────────────────────────────────────────────────

    @property
    def is_loaded(self):
        return self.mesh is not None

    @property
    def has_results(self):
        return self.labels is not None
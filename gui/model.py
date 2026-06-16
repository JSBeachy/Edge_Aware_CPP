"""Model: domain state for the segmentation GUI.

Thin, Qt-free wrapper around ``RobotReachability``.  It owns the heavy analysis
object and the current mesh pose, and exposes coarse operations that the worker
thread drives.  Keeping this free of Qt makes the domain logic testable and the
threading boundary explicit (the worker calls these methods; the controller
wires the signals).
"""

import numpy as np

from Reachability_Parallel import RobotReachability


class SegmentationModel:
    """Owns the RobotReachability instance, the mesh pose, and analysis results."""

    def __init__(self):
        self.reach = None                       # RobotReachability | None
        self.mesh_path = None
        self.num_points = 2000

        # Current pose (metres / radians).  Kept here so the view can read it
        # without touching the heavy analysis object.
        self.position    = [0.4, 0.0, 0.3]
        self.orientation = [0.0, 0.0, 0.0]

        self.has_results = False

    # ── Heavy operations (run on the worker thread) ────────────────────────────

    def load_mesh(self, mesh_path, num_points, progress=None):
        """Construct a RobotReachability for ``mesh_path`` (runs coacd; cached).

        ``progress`` is an optional ``callable(str)`` for status updates.
        """
        def say(msg):
            if progress:
                progress(msg)

        say(f"Loading mesh ({num_points} points) ...")
        self.mesh_path  = mesh_path
        self.num_points = num_points
        self.reach = RobotReachability(
            num_points, mesh_path,
            mesh_position=list(self.position),
            mesh_orientation=list(self.orientation),
            robot_name="abb_irb120",
        )
        self.has_results = False
        say(f"Mesh ready: {len(self.reach.points)} surface points.")

    def run_segmentation(self, wrist_only=False, seg_radius=0.05,
                         map_threshold=0.05, progress=None):
        """Run the full reachability + segmentation pipeline at the current pose."""
        if self.reach is None:
            raise RuntimeError("Load a mesh first.")

        def say(msg):
            if progress:
                progress(msg)

        # Make sure the analysis object is at the pose currently shown in the UI.
        self.reach.set_mesh_pose(self.position, self.orientation)

        say("Running reachability IK (this can take a few minutes) ...")
        self.reach.run_jax_analysis(wrist_only=wrist_only)

        say("Segmenting into cells ...")
        self.reach.segment_into_cells(radius=seg_radius)

        say("Mapping cells to mesh ...")
        self.reach.map_cells_to_mesh(distance_threshold=map_threshold)

        self.has_results = True
        n_cells = len(np.unique(self.reach.cell_ids))
        n_reach = sum(1 for s in self.reach.signatures if any(s))
        say(f"Done: {n_reach}/{len(self.reach.points)} reachable, {n_cells} cells.")

    # ── Cheap operations (safe on the UI thread) ───────────────────────────────

    def set_pose(self, position, orientation):
        """Update the stored pose and push it into the analysis object (cheap).

        Repositioning invalidates any prior analysis; ``set_mesh_pose`` clears it.
        """
        self.position    = list(position)
        self.orientation = list(orientation)
        if self.reach is not None:
            self.reach.set_mesh_pose(self.position, self.orientation)
            self.has_results = False

    # ── Accessors used by the view ─────────────────────────────────────────────

    @property
    def is_loaded(self):
        return self.reach is not None

    @property
    def seed_keys(self):
        if self.reach is None or not getattr(self.reach, "seeds", None):
            return []
        return list(self.reach.seeds.keys())

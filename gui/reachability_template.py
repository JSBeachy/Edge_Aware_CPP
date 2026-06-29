"""Template hook for robot-reachability segmentation (NOT wired in yet).

The reachability pipeline (IK over 8 robot seed configurations, then flood-fill
into reachable cells) lives in ``Reachability_Parallel.py``.  It is deliberately
kept out of the GUI for now: this module is a placeholder describing how a future
version would plug it in as just another segmentation method.

To enable it later:
  1. Construct a ``RobotReachability`` for the loaded mesh at the current pose
     (position/orientation matter here, unlike the pure-geometry methods).
  2. Run ``run_jax_analysis`` -> ``segment_into_cells`` -> ``map_cells_to_mesh``.
  3. Return per-vertex labels (``reach.vertex_cell_ids``) so the GUI colours the
     mesh exactly like the other methods, with ``kind == "vertex"``.

Then add an entry to ``segmentation_methods.METHODS`` pointing at
``reachability_segmentation`` with the parameters you want to expose
(e.g. sample points, wrist-only, cell radius).
"""


def reachability_segmentation(mesh, position=(0.0, 0.0, 0.0),
                              orientation=(0.0, 0.0, 0.0),
                              num_points=2000, wrist_only=False,
                              seg_radius=0.05, progress=None, **_):
    """Future entry point — returns ``(kind, labels)`` like the other methods.

    Currently a stub so the wiring exists without pulling MuJoCo/JAX into the GUI.
    """
    raise NotImplementedError(
        "Robot-reachability segmentation is not enabled in the GUI yet. "
        "See gui/reachability_template.py for the integration plan.")
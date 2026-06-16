# Reachability_Parallel.py
# MuJoCo + JAX rewrite.  The heavy IK loop (DLS with null-space regularisation,
# 8 seeds × N surface points) runs as a single batched JAX call – all seeds and
# points are vmapped simultaneously so no multiprocessing is needed.
# Collision detection is performed on the CPU via regular MuJoCo after the JAX
# pass, but only for the subset of solutions that passed the FK-error gate.

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import mujoco
import mujoco.mjx as mjx
import jax
import jax.numpy as jnp
import open3d as o3d
import numpy as np
import time
import os
import trimesh
import coacd
from scipy.spatial import cKDTree

# ──────────────────────────────────────────────────────────────────────────────
# Robot profiles
# ──────────────────────────────────────────────────────────────────────────────

ROBOT_PROFILES = {
    "abb_irb120": {
        "urdf_path":            r"abbIrb120.urdf",
        "ee_body_name":         "link_6",
        "link_body_names":      ["link_1", "link_2", "link_3", "link_4", "link_5", "link_6"],
        "elbow_singularity":    -1.34,
        "wrist_singularity":    0.0,
        "shoulder_front_hint":  0.0,
        "shoulder_back_hint":   -2.0,
        "elbow_up_hint":        -1.57,
        "elbow_down_hint":      0.0,
        "wrist_up_hint":        -1.57,
        "wrist_down_hint":      1.57,
        "shoulder_joint_idx":   0,
        "elbow_joint_idx":      2,
        "wrist_joint_idx":      4,
    },
    "ur5": {
        "urdf_path":            r"ur5.urdf",
        "ee_body_name":         "ee_link",
        "link_body_names":      ["shoulder_link", "upper_arm_link", "forearm_link",
                                 "wrist_1_link", "wrist_2_link", "wrist_3_link"],
        "elbow_singularity":    0.0,
        "wrist_singularity":    0.0,
        "shoulder_front_hint":  0.0,
        "shoulder_back_hint":   1.57,
        "elbow_up_hint":        -1.57,
        "elbow_down_hint":      1.57,
        "wrist_up_hint":        -1.57,
        "wrist_down_hint":      1.57,
        "shoulder_joint_idx":   0,
        "elbow_joint_idx":      2,
        "wrist_joint_idx":      4,
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# Morton Z-order sort (keeps warm-seed locality in boundary refinement)
# ──────────────────────────────────────────────────────────────────────────────

def _morton_sort_indices(points):
    mins  = points.min(axis=0)
    spans = np.where(points.max(axis=0) > mins, points.max(axis=0) - mins, 1.0)
    coords = ((points - mins) / spans * 1023).clip(0, 1023).astype(np.uint32)
    def _spread(v):
        v = (v | (v << np.uint32(16))) & np.uint32(0x030000FF)
        v = (v | (v << np.uint32(8)))  & np.uint32(0x0300F00F)
        v = (v | (v << np.uint32(4)))  & np.uint32(0x030C30C3)
        v = (v | (v << np.uint32(2)))  & np.uint32(0x09249249)
        return v
    morton = (_spread(coords[:, 0])
              | (_spread(coords[:, 1]) << np.uint32(1))
              | (_spread(coords[:, 2]) << np.uint32(2)))
    return np.argsort(morton, kind='stable')

# ──────────────────────────────────────────────────────────────────────────────
# MuJoCo model construction helpers
# ──────────────────────────────────────────────────────────────────────────────

def _rpy_to_quat_wxyz(rpy):
    """RPY Euler angles → MuJoCo quaternion (w, x, y, z)."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


def _quat_wxyz_to_R(q):
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _decompose_mesh_coacd(stl_path, output_dir, threshold=0.05):
    """Decompose a (possibly non-convex) STL into convex parts via coacd.
    Returns list of output STL paths.  Re-uses existing files when output_dir
    already contains results from a previous run on the same mesh."""
    marker = os.path.join(output_dir, "coacd_done.txt")
    if os.path.isfile(marker):
        paths = sorted(
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir) if f.startswith("cvx_") and f.endswith(".stl")
        )
        if paths:
            print(f"  Re-using {len(paths)} cached convex hulls from {output_dir}")
            return paths

    os.makedirs(output_dir, exist_ok=True)
    mesh = trimesh.load(stl_path, force="mesh")
    imesh = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64),
                       np.asarray(mesh.faces,    dtype=np.int32))
    parts = coacd.run_coacd(imesh, threshold=threshold)
    paths = []
    for i, (verts, faces) in enumerate(parts):
        out = os.path.join(output_dir, f"cvx_{i}.stl")
        trimesh.Trimesh(vertices=verts, faces=faces).export(out)
        paths.append(out)
    with open(marker, "w") as f:
        f.write(f"{len(paths)} parts\n")
    print(f"  coacd decomposed part into {len(paths)} convex hulls -> {output_dir}")
    return paths


def _build_robot_model(urdf_path, base_position):
    """Load robot from URDF via MjSpec and apply base offset."""
    spec = mujoco.MjSpec.from_file(os.path.abspath(urdf_path))
    # Move the first body (shoulder joint) to base_position
    first_body = spec.worldbody.first_body()
    first_body.pos = list(base_position)
    model = spec.compile()
    return model


def _build_combined_model(urdf_path, base_position, part_convex_paths,
                           part_pos, part_euler_rpy):
    """Robot model + static part geoms for collision detection."""
    spec = mujoco.MjSpec.from_file(os.path.abspath(urdf_path))
    first_body = spec.worldbody.first_body()
    first_body.pos = list(base_position)

    # Add convex hull mesh assets
    for i, cvx_path in enumerate(part_convex_paths):
        mesh = spec.add_mesh()
        mesh.name = f"part_cvx_{i}"
        mesh.file = os.path.abspath(cvx_path)

    # Add part as static body (no mass → merged into worldbody, geoms kept)
    part_body = spec.worldbody.add_body()
    part_body.name = "part"
    part_body.pos  = list(part_pos)
    part_body.quat = list(_rpy_to_quat_wxyz(part_euler_rpy))

    for i in range(len(part_convex_paths)):
        g = part_body.add_geom()
        g.name        = f"part_g_{i}"
        g.type        = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname    = f"part_cvx_{i}"
        g.contype     = 1
        g.conaffinity = 1

    return spec.compile()

# ──────────────────────────────────────────────────────────────────────────────
# JAX quaternion utilities  (MuJoCo convention: w, x, y, z)
# ──────────────────────────────────────────────────────────────────────────────

def _quat_conj(q):
    return jnp.array([q[0], -q[1], -q[2], -q[3]])

def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return jnp.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def _quat_error(q_target, q_current):
    """3-D rotation error from q_current toward q_target."""
    q_diff = _quat_mul(q_target, _quat_conj(q_current))
    q_diff = jnp.where(q_diff[0] < 0, -q_diff, q_diff)   # shortest-path
    return 2.0 * q_diff[1:]   # ≈ axis-angle for small errors


def _normal_to_quat_wxyz(normal):
    """NumPy: quaternion (w,x,y,z) that aligns tool Z with -normal."""
    tool_axis   = np.array([0.0, 0.0, 1.0])
    n           = np.asarray(normal, dtype=float)
    target_axis = -n / (np.linalg.norm(n) + 1e-8)
    cross       = np.cross(tool_axis, target_axis)
    sin_a       = np.linalg.norm(cross)
    cos_a       = float(np.dot(tool_axis, target_axis))
    if sin_a < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0]) if cos_a > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    axis  = cross / sin_a
    angle = np.arctan2(sin_a, cos_a)
    h     = angle / 2
    return np.array([np.cos(h), *(np.sin(h) * axis)])

# ──────────────────────────────────────────────────────────────────────────────
# JAX IK engine builder
# ──────────────────────────────────────────────────────────────────────────────

def _build_jax_ik_v2(mjx_model, mj_model, ee_body_id, n_joints, n_iters=500, lam=0.001):
    """Return JIT-compiled batched IK (clean factory form)."""
    ee_id_i32  = jnp.int32(ee_body_id)
    data_tmpl  = mjx.put_data(mj_model, mujoco.MjData(mj_model))
    I6         = jnp.eye(6)
    In         = jnp.eye(n_joints)

    def _ik_one(q0, ll, ul, rest_q, target_pos, target_quat):
        def step(q, _):
            # fwd_position computes cdof (needed by mjx.jac); kinematics alone does not
            d       = mjx.fwd_position(mjx_model, data_tmpl.replace(qpos=q))
            ee_pos  = d.xpos[ee_body_id]
            ee_quat = d.xquat[ee_body_id]
            jacp, jacr = mjx.jac(mjx_model, d, ee_pos, ee_id_i32)
            # jacp, jacr: (nv, 3); full Jacobian J: (6, nv) = (6, n_joints)
            J      = jnp.concatenate([jacp, jacr], axis=1).T
            e      = jnp.concatenate([target_pos - ee_pos,
                                      _quat_error(target_quat, ee_quat)])
            JJT    = J @ J.T + lam * I6
            JJT_inv_e = jnp.linalg.solve(JJT, e)          # (6,)
            JJT_inv_J = jnp.linalg.solve(JJT, J)          # (6, n_joints)
            dq = J.T @ JJT_inv_e + (In - J.T @ JJT_inv_J) @ (rest_q - q)
            return jnp.clip(q + dq, ll, ul), None
        q_final, _ = jax.lax.scan(step, q0, None, length=n_iters)
        return q_final

    # vmap over seeds for a single point
    _ik_point = jax.vmap(_ik_one, in_axes=(0, 0, 0, 0, None, None))
    # vmap over points (rest_q, target_pos, target_quat vary per point)
    _ik_all   = jax.vmap(_ik_point, in_axes=(None, None, None, 0, 0, 0))
    return jax.jit(_ik_all)


def _build_jax_fk_check(mjx_model, mj_model, ee_body_id, fk_threshold=0.01):
    data_tmpl = mjx.put_data(mj_model, mujoco.MjData(mj_model))
    def _check_one(q, target_pos):
        d = mjx.kinematics(mjx_model, data_tmpl.replace(qpos=q))
        return jnp.linalg.norm(d.xpos[ee_body_id] - target_pos) < fk_threshold
    _check_seeds = jax.vmap(_check_one, in_axes=(0, None))
    _check_all   = jax.vmap(_check_seeds, in_axes=(0, 0))
    return jax.jit(_check_all)


def _build_jax_manip(mjx_model, mj_model, ee_body_id):
    data_tmpl = mjx.put_data(mj_model, mujoco.MjData(mj_model))
    ee_id_i32 = jnp.int32(ee_body_id)
    def _manip_one(q):
        d = mjx.fwd_position(mjx_model, data_tmpl.replace(qpos=q))
        jacp, jacr = mjx.jac(mjx_model, d, d.xpos[ee_body_id], ee_id_i32)
        J = jnp.concatenate([jacp, jacr], axis=1).T
        return jnp.sqrt(jnp.maximum(jnp.linalg.det(J @ J.T), 0.0))
    _manip_seeds = jax.vmap(_manip_one)
    _manip_all   = jax.vmap(_manip_seeds)
    return jax.jit(_manip_all)

# ──────────────────────────────────────────────────────────────────────────────
# CPU collision check
# ──────────────────────────────────────────────────────────────────────────────

def _has_bad_contact(model, data, part_geom_start, dist_threshold=-0.005):
    """True if any active penetrating contact is self-collision or robot-part."""
    for c in range(data.ncon):
        if data.contact.dist[c] >= dist_threshold:
            continue
        g1, g2 = int(data.contact.geom[c, 0]), int(data.contact.geom[c, 1])
        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])
        is_part1 = g1 >= part_geom_start
        is_part2 = g2 >= part_geom_start
        if is_part1 != is_part2:        # robot ↔ part
            return True
        if not is_part1 and not is_part2:  # robot self-collision (non-adjacent)
            if abs(b1 - b2) > 1:
                return True
    return False


def _check_collisions_cpu(full_model, q_solutions, fk_valid, part_geom_start):
    """
    q_solutions : (N_pts, N_seeds, n_joints) numpy
    fk_valid    : (N_pts, N_seeds) bool numpy
    Returns     : (N_pts, N_seeds) bool – True means valid (no collision)
    """
    result = fk_valid.copy()
    mj_data = mujoco.MjData(full_model)
    N_pts, N_seeds = fk_valid.shape
    for i in range(N_pts):
        for k in range(N_seeds):
            if not fk_valid[i, k]:
                continue
            mj_data.qpos[:] = q_solutions[i, k]
            mujoco.mj_forward(full_model, mj_data)
            if _has_bad_contact(full_model, mj_data, part_geom_start):
                result[i, k] = False
    return result

# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class RobotReachability:

    def __init__(self, num_points, mesh_path, mesh_position=[0, 0, 0],
                 mesh_orientation=[0, 0, 0], base_position=[0, 0, 0],
                 robot_name="abb_irb120", sample_points=True,
                 shared_mesh_path=None, coacd_threshold=0.05):

        if robot_name not in ROBOT_PROFILES:
            raise ValueError(f"Unsupported robot '{robot_name}'.")
        self.profile          = ROBOT_PROFILES[robot_name]
        self.urdf_path        = self.profile["urdf_path"]
        self.mesh_path        = mesh_path
        self.mesh_position    = mesh_position
        self.mesh_orientation = mesh_orientation
        self.base_position    = base_position
        self.robot_name       = robot_name
        self.shared_mesh_path = shared_mesh_path
        self.coacd_threshold  = coacd_threshold

        self.signatures      = []
        self.manipulabilities = []
        self.solved_configs  = []
        self.cell_ids        = []

        # ── Mesh processing ───────────────────────────────────────────────────
        # The mesh is prepped and sampled ONCE in a canonical frame (centred at
        # the origin, scaled mm->m).  The world pose (position + orientation) is
        # applied separately in set_mesh_pose(), so repositioning the part is
        # cheap (a single rotate+translate of cached geometry) and never needs
        # re-sampling or re-running coacd.
        if sample_points:
            print(f"Loaded profile for {robot_name}")
            mesh = o3d.io.read_triangle_mesh(mesh_path)
            if not mesh.has_triangles():
                raise ValueError("Failed to load mesh.")
            mesh.remove_duplicated_vertices()
            mesh.remove_duplicated_triangles()
            mesh.remove_degenerate_triangles()
            mesh.compute_vertex_normals()
            mesh = mesh.subdivide_midpoint(number_of_iterations=2)
            print("Center:", mesh.get_center(), flush=True)
            mesh.scale(0.001, center=(0, 0, 0))
            mesh.translate(-mesh.get_center())          # canonical: centred at origin
            self.shared_mesh_path = os.path.abspath("shared_temp_mesh.stl")
            o3d.io.write_triangle_mesh(self.shared_mesh_path, mesh)

            # Sample once in the canonical frame
            pcd = mesh.sample_points_poisson_disk(number_of_points=num_points)
            self._canonical_mesh    = mesh
            self._canonical_points  = np.asarray(pcd.points)
            self._canonical_normals = np.asarray(pcd.normals)
            print(f"Loaded mesh with {len(self._canonical_points)} subsampled points")
        else:
            self._canonical_mesh    = None
            self._canonical_points  = None
            self._canonical_normals = None
            self.mesh    = None
            self.points  = []
            self.normals = []

        # ── MuJoCo robot model (IK / FK / visualisation) ─────────────────────
        self.mj_model  = _build_robot_model(self.urdf_path, base_position)
        self.mjx_model = mjx.put_model(self.mj_model)

        # Body IDs
        self.ee_body_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY,
            self.profile["ee_body_name"])
        if self.ee_body_id < 0:
            # Fallback: last non-world body
            self.ee_body_id = self.mj_model.nbody - 1
            print(f"WARNING: EE body '{self.profile['ee_body_name']}' not found; "
                  f"using body {self.ee_body_id}")

        self.link_body_ids = []
        for bname in self.profile["link_body_names"]:
            bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            self.link_body_ids.append(bid)

        # Number of movable joints = model.nq
        self.n_joints = self.mj_model.nq

        # Max reach (sum of body_pos norms × safety factor)
        self.max_reach = self._calculate_max_reach()

        if sample_points:
            # coacd runs on the pose-independent canonical mesh (cache-reused)
            cache_dir = self.shared_mesh_path.replace(".stl", "_coacd")
            print("Running coacd convex decomposition of part mesh...")
            self.convex_paths = _decompose_mesh_coacd(
                self.shared_mesh_path, cache_dir, threshold=coacd_threshold)

            # Apply the initial pose -> world-frame mesh/points/normals,
            # reachability mask, and robot+part collision model.
            self.set_mesh_pose(mesh_position, mesh_orientation)
        else:
            self.reachable_mask   = None
            self.convex_paths     = []
            self.full_model       = self.mj_model
            self.part_geom_start  = self.mj_model.ngeom

        # ── JAX functions (JIT compiled on first call) ────────────────────────
        self.jit_ik         = _build_jax_ik_v2(
            self.mjx_model, self.mj_model,
            self.ee_body_id, self.n_joints)
        self.jit_fk_check   = _build_jax_fk_check(
            self.mjx_model, self.mj_model, self.ee_body_id)
        self.jit_manip      = _build_jax_manip(
            self.mjx_model, self.mj_model, self.ee_body_id)

    # ── Mesh pose ──────────────────────────────────────────────────────────────

    def set_mesh_pose(self, mesh_position, mesh_orientation):
        """Reposition the (already-prepped) canonical mesh to a new world pose.

        Cheap: transforms the cached canonical mesh / points / normals by a single
        rotation + translation.  No re-sampling and no re-running coacd.  Rebuilds
        the robot+part collision model and the distance-based reachability mask,
        and clears any prior analysis results (they become stale on a pose change).
        """
        if self._canonical_mesh is None:
            raise RuntimeError("set_mesh_pose requires a sampled mesh (sample_points=True).")

        self.mesh_position    = list(mesh_position)
        self.mesh_orientation = list(mesh_orientation)

        R = _quat_wxyz_to_R(_rpy_to_quat_wxyz(mesh_orientation))
        t = np.asarray(mesh_position, dtype=float)

        # World-frame mesh (fresh copy of the canonical mesh)
        self.mesh = o3d.geometry.TriangleMesh(self._canonical_mesh)
        self.mesh.rotate(R, center=(0, 0, 0))
        self.mesh.translate(t)

        # World-frame sampled points / normals (rotation+translation; normals rotate only)
        self.points  = self._canonical_points  @ R.T + t
        self.normals = self._canonical_normals @ R.T

        # Pose-dependent: reachability pre-filter and the collision model
        self.reachable_mask = self._filter_unreachable_by_distance(self.max_reach)
        if getattr(self, "convex_paths", None):
            self.full_model      = _build_combined_model(
                self.urdf_path, self.base_position, self.convex_paths,
                self.mesh_position, self.mesh_orientation)
            self.part_geom_start = self.mj_model.ngeom

        # Pose changed -> previous analysis is no longer valid
        self.signatures       = []
        self.manipulabilities = []
        self.solved_configs   = []
        self.cell_ids         = []

    # ── Seed generation ───────────────────────────────────────────────────────

    def generate_all_seeds(self):
        self.seeds = {}
        prof = self.profile
        for s in ["front", "back"]:
            for e in ["elbow_up", "elbow_down"]:
                for w in ["wrist_up", "wrist_down"]:
                    name = f"{s}_{e}_{w}"
                    j1 = prof["shoulder_front_hint"] if s == "front" else prof["shoulder_back_hint"]
                    j3 = prof["elbow_up_hint"]        if e == "elbow_up"   else prof["elbow_down_hint"]
                    j5 = prof["wrist_up_hint"]        if w == "wrist_up"   else prof["wrist_down_hint"]
                    j2 = 0.0 if s == "front" else -1.57
                    self.seeds[name] = [j1, j2, j3, 0.0, j5, 0.0]
        print(f"Generated {len(self.seeds)} seeds.")

    # ── Cage limits / rest-pose builders ─────────────────────────────────────

    def _build_cage_arrays(self, keys):
        """Return (q0, ll, ul): each (N_seeds, n_joints) numpy arrays."""
        prof = self.profile
        buf  = 0.05  # singularity buffer
        q0_list, ll_list, ul_list = [], [], []
        for key in keys:
            is_front    = "front"    in key
            is_elbow_up = "elbow_up" in key
            is_wrist_up = "wrist_up" in key
            q0 = list(self.seeds[key])
            ll, ul = [], []
            for jidx in range(self.n_joints):
                jnt_id  = jidx   # for ABB, joint body mapping is 1-1 with index
                lo = float(self.mj_model.jnt_range[jidx, 0])
                hi = float(self.mj_model.jnt_range[jidx, 1])
                # Wrist cage
                if jidx == prof["wrist_joint_idx"]:
                    split = prof["wrist_singularity"]
                    if is_wrist_up:  hi = split - buf
                    else:            lo = split + buf
                # Elbow cage
                if jidx == prof["elbow_joint_idx"]:
                    split = prof["elbow_singularity"]
                    if is_elbow_up:  hi = split - buf
                    else:            lo = split + buf
                ll.append(lo)
                ul.append(hi)
            q0_list.append(q0)
            ll_list.append(ll)
            ul_list.append(ul)
        return (np.array(q0_list, dtype=np.float32),
                np.array(ll_list, dtype=np.float32),
                np.array(ul_list, dtype=np.float32))

    def _build_rest_poses(self, points, keys, ll_base, ul_base):
        """Return rest_q: (N_pts, N_seeds, n_joints) numpy array.
        Joint-0 (shoulder) rest pose is set to target azimuth for each point."""
        prof = self.profile
        N_pts, N_seeds = len(points), len(keys)
        azimuths = np.arctan2(points[:, 1], points[:, 0])  # (N_pts,)
        # Start from the base seed configs
        rest_q = np.broadcast_to(
            np.array([self.seeds[k] for k in keys], dtype=np.float32)[None],
            (N_pts, N_seeds, self.n_joints)
        ).copy()
        si = prof["shoulder_joint_idx"]
        for ki, key in enumerate(keys):
            is_front = "front" in key
            if is_front:
                az = azimuths.copy()
            else:
                az = (azimuths % (2 * np.pi)) - np.pi
            # Clamp to cage limits
            az = np.clip(az, ll_base[ki, si] + 0.1, ul_base[ki, si] - 0.1)
            rest_q[:, ki, si] = az
        return rest_q

    # ── Max reach / distance filter ───────────────────────────────────────────

    def _calculate_max_reach(self):
        total = 0.0
        for bid in range(1, self.mj_model.nbody):
            total += float(np.linalg.norm(self.mj_model.body_pos[bid]))
        return total * 1.5

    def _filter_unreachable_by_distance(self, max_reach):
        dists = np.linalg.norm(self.points - np.array(self.base_position), axis=1)
        mask  = dists < (max_reach + 0.1)
        print(f"Distance culling: {len(self.points) - np.sum(mask)} points skipped")
        return mask

    # ── Core JAX analysis ─────────────────────────────────────────────────────

    def _run_jax_on_points(self, points, normals, keys, label=""):
        """Run full IK+collision pipeline on an arbitrary set of surface points.
        Returns (signatures, manipulabilities, solved_configs) – all length N_pts."""
        N_pts, N_seeds = len(points), len(keys)
        if N_pts == 0:
            empty_sig  = [tuple([False] * N_seeds)] * 0
            empty_man  = [tuple([0.0]   * N_seeds)] * 0
            empty_cfg  = [tuple([None]  * N_seeds)] * 0
            return empty_sig, empty_man, empty_cfg

        q0, ll, ul = self._build_cage_arrays(keys)             # (N_seeds, nj)
        rest_q     = self._build_rest_poses(points, keys, ll, ul)  # (N_pts, N_seeds, nj)
        target_pos  = np.array(points,  dtype=np.float32)
        target_quat = np.array([_normal_to_quat_wxyz(nm) for nm in normals],
                                dtype=np.float32)

        print(f"  JAX IK{label}: {N_pts}pts x {N_seeds}seeds "
              f"({N_pts*N_seeds} problems, 500 iters each)  [JIT on first call]")
        t0 = time.time()
        q_sol = np.array(self.jit_ik(
            jnp.array(q0),
            jnp.array(ll),
            jnp.array(ul),
            jnp.array(rest_q),
            jnp.array(target_pos),
            jnp.array(target_quat),
        ))   # (N_pts, N_seeds, n_joints)
        print(f"  IK done in {time.time()-t0:.2f}s")

        # FK validity
        fk_valid = np.array(self.jit_fk_check(
            jnp.array(q_sol), jnp.array(target_pos)))   # (N_pts, N_seeds) bool

        # Manipulability (only for valid solutions; zeros elsewhere)
        manips_raw = np.array(self.jit_manip(jnp.array(q_sol)))   # (N_pts, N_seeds)
        manips     = np.where(fk_valid, manips_raw, 0.0)

        # CPU collision check
        n_valid = int(fk_valid.sum())
        print(f"  Checking collisions for {n_valid}/{N_pts*N_seeds} FK-valid solutions...")
        t1 = time.time()
        sig_arr = _check_collisions_cpu(
            self.full_model, q_sol, fk_valid, self.part_geom_start)
        print(f"  Collision done in {time.time()-t1:.2f}s")

        # Pack into lists
        sigs, mans, cfgs = [], [], []
        for i in range(N_pts):
            sigs.append(tuple(bool(v) for v in sig_arr[i]))
            mans.append(tuple(float(v) for v in manips[i]))
            cfgs.append(tuple(
                q_sol[i, k].tolist() if sig_arr[i, k] else None
                for k in range(N_seeds)
            ))
        return sigs, mans, cfgs

    def run_jax_analysis(self, wrist_only=False):
        self.generate_all_seeds()
        keys = list(self.seeds.keys())
        if wrist_only:
            keys = keys[:2]
        print(f"JAX analysis with seeds: {keys}")
        t0 = time.time()

        valid_idx = np.where(self.reachable_mask)[0]
        sort_idx  = _morton_sort_indices(self.points[valid_idx])
        valid_idx = valid_idx[sort_idx]

        sigs, mans, cfgs = self._run_jax_on_points(
            self.points[valid_idx], self.normals[valid_idx], keys)

        N_pts  = len(self.points)
        N_seeds = len(keys)
        self.signatures       = [tuple([False] * N_seeds)] * N_pts
        self.manipulabilities = [tuple([0.0]   * N_seeds)] * N_pts
        self.solved_configs   = [tuple([None]  * N_seeds)] * N_pts
        for i, orig in enumerate(valid_idx):
            self.signatures[orig]       = sigs[i]
            self.manipulabilities[orig] = mans[i]
            self.solved_configs[orig]   = cfgs[i]
        print(f"JAX analysis complete in {time.time()-t0:.2f}s")

    # ── Boundary refinement ───────────────────────────────────────────────────

    def refine_boundaries(self, total_dense_points=10000, boundary_radius=0.04,
                          wrist_only=False):
        print("\n--- Adaptive Boundary Refinement ---")
        keys = list(self.seeds.keys())
        if wrist_only:
            keys = keys[:2]

        # Find boundary points
        tree = cKDTree(self.points)
        boundary_indices = set()
        _, neighbors = tree.query(self.points, k=6)
        for i, nb in enumerate(neighbors):
            my_sig = self.signatures[i]
            for n_idx in nb[1:]:
                if self.signatures[n_idx] != my_sig:
                    boundary_indices.add(i)
                    break
        if not boundary_indices:
            print("No boundary points found.")
            return

        boundary_pts = self.points[list(boundary_indices)]
        dense_pcd    = self.mesh.sample_points_poisson_disk(
            number_of_points=total_dense_points)
        dense_pts  = np.asarray(dense_pcd.points)
        dense_nms  = np.asarray(dense_pcd.normals)
        btree      = cKDTree(boundary_pts)
        dists, _   = btree.query(dense_pts)
        near_mask  = dists < boundary_radius
        new_pts    = dense_pts[near_mask]
        new_nms    = dense_nms[near_mask]
        print(f"Evaluating {len(new_pts)} near-boundary points")
        if len(new_pts) == 0:
            return

        sort_idx = _morton_sort_indices(new_pts)
        new_pts  = new_pts[sort_idx]
        new_nms  = new_nms[sort_idx]

        sigs, mans, cfgs = self._run_jax_on_points(new_pts, new_nms, keys,
                                                    label=" [boundary]")
        t_ref = time.time()

        # Merge
        self.points = np.vstack((self.points, new_pts))
        self.normals = np.vstack((self.normals, new_nms))
        self.signatures.extend(sigs)
        self.manipulabilities.extend(mans)
        self.solved_configs.extend(cfgs)

        self.pcd = o3d.geometry.PointCloud()
        self.pcd.points  = o3d.utility.Vector3dVector(self.points)
        self.pcd.normals = o3d.utility.Vector3dVector(self.normals)
        print(f"Refinement done in {time.time()-t_ref:.2f}s. "
              f"Total points: {len(self.points)}")

    # ── Segmentation ──────────────────────────────────────────────────────────

    def segment_into_cells(self, radius=0.02):
        tree = cKDTree(self.points)
        self.cell_ids   = -1 * np.ones(len(self.points), dtype=int)
        current_cell_id = 0
        for i in range(len(self.points)):
            if self.cell_ids[i] != -1:
                continue
            current_sig = self.signatures[i]
            queue = [i]
            self.cell_ids[i] = current_cell_id
            while queue:
                idx      = queue.pop(0)
                nb_idx   = tree.query_ball_point(self.points[idx], r=radius)
                for n in nb_idx:
                    if self.cell_ids[n] == -1 and self.signatures[n] == current_sig:
                        self.cell_ids[n] = current_cell_id
                        queue.append(n)
            current_cell_id += 1
        print(f"Segmentation complete. {current_cell_id} cells.")

    # ── Cell resolution ───────────────────────────────────────────────────────

    def resolve_overlapping_greedy_smooth(self, radius=0.5, smoothing_iterations=5):
        print(f"\n--- Resolving Multi-Config Cells (Greedy + Smooth) ---")
        t0 = time.time()
        tree = cKDTree(self.points)
        self.labels = -1 * np.ones(len(self.points), dtype=int)
        locked = np.zeros(len(self.points), dtype=bool)
        anchor_count = overlap_count = 0
        for i in range(len(self.points)):
            sig = self.signatures[i]
            valid_configs = sum(sig)
            if valid_configs == 0:
                continue
            elif valid_configs == 1:
                self.labels[i] = sig.index(True)
                locked[i] = True
                anchor_count += 1
            else:
                valid_manips = [m if v else -1 for m, v in zip(self.manipulabilities[i], sig)]
                self.labels[i] = int(np.argmax(valid_manips))
                overlap_count += 1
        print(f"  {anchor_count} anchors, {overlap_count} overlaps")
        for iteration in range(smoothing_iterations):
            flips = 0
            new_labels = np.copy(self.labels)
            for i in range(len(self.points)):
                if locked[i] or self.labels[i] == -1:
                    continue
                nb = tree.query_ball_point(self.points[i], r=radius)
                if len(nb) <= 1:
                    continue
                counts = {}
                for n in nb:
                    lbl = self.labels[n]
                    if lbl != -1:
                        counts[lbl] = counts.get(lbl, 0) + 1
                if not counts:
                    continue
                best = max(counts, key=counts.get)
                if best != self.labels[i] and self.signatures[i][best]:
                    new_labels[i] = best
                    flips += 1
            self.labels = new_labels
            print(f"  Iter {iteration+1}: {flips} flips")
            if flips == 0:
                break
        self.cell_ids = self.labels
        print(f"Resolution done in {time.time()-t0:.2f}s")

    def resolve_overlapping_regions(self, radius=0.05, alpha=1.0, beta=2.5,
                                    iterations=150000):
        print(f"\n--- Resolving Multi-Config Cells (MRF, α={alpha}, β={beta}) ---")
        t0 = time.time()
        tree  = cKDTree(self.points)
        edges = tree.query_pairs(r=radius)
        nb    = {i: [] for i in range(len(self.points))}
        for i, j in edges:
            nb[i].append(j)
            nb[j].append(i)
        self.labels = -1 * np.ones(len(self.points), dtype=int)
        locked = np.zeros(len(self.points), dtype=bool)
        anchor_count = overlap_count = 0
        for i in range(len(self.points)):
            sig = self.signatures[i]
            vc  = sum(sig)
            if vc == 0:
                continue
            elif vc == 1:
                self.labels[i] = sig.index(True)
                locked[i] = True
                anchor_count += 1
            else:
                vm = [m if v else -1 for m, v in zip(self.manipulabilities[i], sig)]
                self.labels[i] = int(np.argmax(vm))
                overlap_count += 1
        print(f"  {anchor_count} anchors, {overlap_count} overlaps")
        boundary_list = [i for i in range(len(self.points))
                         if not locked[i] and self.labels[i] != -1
                         and any(self.labels[n] != -1 and self.labels[n] != self.labels[i]
                                 for n in nb[i])]
        flips = 0
        for _ in range(iterations):
            if not boundary_list:
                break
            idx       = boundary_list[np.random.choice(len(boundary_list))]
            old_label = self.labels[idx]
            nb_labels = [self.labels[n] for n in nb[idx] if self.labels[n] != -1]
            if not nb_labels:
                continue
            new_label = np.random.choice(nb_labels)
            if new_label == old_label:
                continue
            if not self.signatures[idx][new_label]:
                continue
            delta_data   = self.manipulabilities[idx][old_label] - self.manipulabilities[idx][new_label]
            m_old        = sum(1 for n in nb[idx] if self.labels[n] == old_label)
            m_new        = sum(1 for n in nb[idx] if self.labels[n] == new_label)
            delta_smooth = m_old - m_new
            if (alpha * delta_data) + (beta * delta_smooth) < 0:
                self.labels[idx] = new_label
                flips += 1
                for n in nb[idx]:
                    if not locked[n] and self.labels[n] != -1:
                        boundary_list.append(n)
        self.cell_ids = self.labels
        print(f"Done in {time.time()-t0:.2f}s, {flips} flips.")

    # ── Mesh mapping ──────────────────────────────────────────────────────────

    def map_cells_to_mesh(self, distance_threshold=0.05):
        mesh_vertices = np.asarray(self.mesh.vertices)
        valid_mask    = self.cell_ids != -1
        valid_pts     = self.points[valid_mask]
        valid_cids    = self.cell_ids[valid_mask]
        self.vertex_cell_ids = -1 * np.ones(len(mesh_vertices), dtype=int)
        if len(valid_pts) == 0:
            return
        tree = cKDTree(valid_pts)
        dists, near = tree.query(mesh_vertices)
        ok = dists < distance_threshold
        self.vertex_cell_ids[ok] = valid_cids[near[ok]]
        print(f"Mapped {ok.sum()}/{len(mesh_vertices)} vertices to "
              f"{len(np.unique(valid_cids))} cells.")

    # ── Visualisation ─────────────────────────────────────────────────────────

    def visualize_result(self):
        num_cells = self.cell_ids.max() + 1
        cmap      = np.random.uniform(0, 1, (num_cells, 3))
        colors    = []
        for i in range(len(self.points)):
            if not any(self.signatures[i]):
                colors.append([1, 0, 0])
            else:
                colors.append(cmap[self.cell_ids[i]])
        pcd = o3d.geometry.PointCloud()
        pcd.points  = o3d.utility.Vector3dVector(self.points)
        pcd.colors  = o3d.utility.Vector3dVector(np.array(colors))
        wire = o3d.geometry.LineSet.create_from_triangle_mesh(self.mesh)
        o3d.visualization.draw_geometries([pcd, wire])

    def visualize_with_plotly(self, filename="reachability_map.html"):
        import plotly.graph_objects as go
        import plotly.colors as pc
        keys   = list(self.seeds.keys())
        v      = np.asarray(self.mesh.vertices)
        t      = np.asarray(self.mesh.triangles)
        fig    = go.Figure()
        fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2],
                                i=t[:,0], j=t[:,1], k=t[:,2],
                                color='lightgrey', opacity=0.5))
        unique_cells = np.unique(self.cell_ids)
        palette = (pc.sample_colorscale("Turbo", len(unique_cells))
                   if len(unique_cells) > 1 else ['rgb(17,157,255)'])
        for i, cid in enumerate(unique_cells):
            if cid == -1:
                continue
            indices = np.where(self.cell_ids == cid)[0]
            pts     = self.points[indices]
            sig     = self.signatures[indices[0]]
            valid   = [keys[k] for k, ok in enumerate(sig) if ok]
            hover   = (f"<b>Cell {cid}</b><br>Points: {len(pts)}<br>"
                       + "<br>".join(valid))
            fig.add_trace(go.Scatter3d(
                x=pts[:,0], y=pts[:,1], z=pts[:,2],
                mode='markers',
                marker=dict(size=4, color=palette[i], line=dict(width=0)),
                name=f"Cell {cid}",
                text=[hover]*len(pts), hoverinfo='text'))
        fig.update_layout(
            title=f"Segmentation ({len(unique_cells)} regions)",
            scene=dict(aspectmode='data'))
        fig.write_html(filename)

    def visualize_manipulability_plotly(self, filename="manipulability_map.html"):
        import plotly.graph_objects as go
        keys = list(self.seeds.keys())
        v    = np.asarray(self.mesh.vertices)
        t    = np.asarray(self.mesh.triangles)
        fig  = go.Figure()
        fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2],
                                i=t[:,0], j=t[:,1], k=t[:,2],
                                color='lightgrey', opacity=0.3,
                                name='Part', hoverinfo='skip'))
        buttons = []
        for i, key in enumerate(keys):
            scores = [m[i] for m in self.manipulabilities]
            reach  = [s[i] for s in self.signatures]
            pts    = self.points[reach]
            sc     = np.array(scores)[reach]
            fig.add_trace(go.Scatter3d(
                x=pts[:,0], y=pts[:,1], z=pts[:,2],
                mode='markers',
                marker=dict(size=4, color=sc, colorscale='Viridis',
                            colorbar=dict(title="Yoshikawa", x=-0.1), showscale=True),
                name=key, visible=(i == 0),
                text=[f"{key}<br>{s:.4f}" for s in sc], hoverinfo='text'))
            vis = [True] + [False]*len(keys)
            vis[i+1] = True
            buttons.append(dict(label=key, method="update",
                                args=[{"visible": vis},
                                      {"title": f"Manipulability: {key}"}]))
        fig.update_layout(
            updatemenus=[dict(active=0, buttons=buttons, x=1.0, y=1.0)],
            title=f"Manipulability: {keys[0]}",
            scene=dict(aspectmode='data'))
        fig.write_html(filename)
        print(f"Saved {filename}")

    def visualize_solid_mesh(self):
        num_cells = int(np.max(self.cell_ids)) + 1
        np.random.seed(42)
        cmap   = np.random.uniform(0.1, 0.9, (num_cells, 3))
        vcolors = np.zeros((len(self.vertex_cell_ids), 3))
        for i, vid in enumerate(self.vertex_cell_ids):
            vcolors[i] = [1, 0, 0] if vid == -1 else cmap[vid]
        self.mesh.vertex_colors = o3d.utility.Vector3dVector(vcolors)
        o3d.visualization.draw_geometries([self.mesh], mesh_show_back_face=True)

    def visualize_with_pyvista(self):
        import pyvista as pv
        import numpy as np

        if not hasattr(self, 'cell_ids') or len(self.cell_ids) == 0:
            raise RuntimeError("Run segment_into_cells() first.")
        if not hasattr(self, 'solved_configs') or len(self.solved_configs) == 0:
            raise RuntimeError("solved_configs empty – re-run run_jax_analysis().")
        if not hasattr(self, 'seeds') or not self.seeds:
            self.generate_all_seeds()

        keys = list(self.seeds.keys())

        # ── Surface mesh: Open3D → PyVista ────────────────────────────────────
        verts = np.asarray(self.mesh.vertices, dtype=np.float32)
        tris  = np.asarray(self.mesh.triangles, dtype=np.int32)
        faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int32), tris]).ravel()
        surface_pv = pv.PolyData(verts, faces)
        num_cells  = int(np.max(self.cell_ids)) + 1
        rng        = np.random.default_rng(42)
        palette    = rng.uniform(0.2, 0.9, (num_cells + 1, 3))
        vcolors    = np.array([[0.8, 0.1, 0.1] if cid == -1 else palette[cid]
                                for cid in self.vertex_cell_ids], dtype=np.float32)
        surface_pv.point_data["cell_color"] = vcolors

        # ── Robot link STL meshes ─────────────────────────────────────────────
        mesh_dir   = os.path.join(os.path.dirname(os.path.abspath(self.urdf_path)),
                                  "meshes", "irb120_3_58", "visual")
        link_files = ["base_link.stl"] + [f"link_{i}.stl" for i in range(1, 7)]
        link_meshes = [pv.read(os.path.join(mesh_dir, f)) for f in link_files]

        # ── Plotter ───────────────────────────────────────────────────────────
        pl = pv.Plotter(title="Reachability Viewer", window_size=[1400, 900])
        pl.set_background("dimgray")
        pl.add_mesh(surface_pv, scalars="cell_color", rgb=True,
                    smooth_shading=True, opacity=0.85,
                    show_scalar_bar=False, pickable=True, name="surface")
        link_actors = [
            pl.add_mesh(lm.copy(), color="darkorange", smooth_shading=True,
                        pickable=False, name=f"robot_link_{i}")
            for i, lm in enumerate(link_meshes)
        ]

        # ── FK helper (MuJoCo) ────────────────────────────────────────────────
        _mj_data = mujoco.MjData(self.mj_model)

        def _apply_config(q):
            _mj_data.qpos[:] = q
            mujoco.mj_kinematics(self.mj_model, _mj_data)
            # base_link at base_position (static)
            T0 = np.eye(4, dtype=np.float64)
            T0[:3, 3] = np.array(self.base_position)
            link_actors[0].user_matrix = T0
            for li, bid in enumerate(self.link_body_ids):
                pos  = _mj_data.xpos[bid].copy()
                qwxyz = _mj_data.xquat[bid].copy()   # (w,x,y,z)
                w, x, y, z = qwxyz
                R = np.array([
                    [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
                    [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
                    [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
                ])
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3]  = pos
                link_actors[li + 1].user_matrix = T
            pl.render()

        _apply_config([0.0] * self.n_joints)

        # ── Interaction state ─────────────────────────────────────────────────
        _st  = {'pt_idx': None, 'valid': [], 'cycle': 0}
        tree = cKDTree(self.points)

        def _update_text(msg):
            pl.add_text(msg, position="lower_left", font_size=11,
                        color="white", name="info")

        _update_text("Click a surface point to inspect robot configurations\n"
                     "Left/Right arrows cycle through valid configs")

        def _show_current():
            idx   = _st['pt_idx']
            valid = _st['valid']
            ci    = _st['cycle']
            seed  = valid[ci]
            ki    = keys.index(seed)
            q     = self.solved_configs[idx][ki]
            manip = self.manipulabilities[idx][ki]
            cell  = int(self.cell_ids[idx])
            if q is not None:
                _apply_config(q)
            else:
                _update_text(f"Point {idx} | seed {seed}: no stored IK solution")
                return
            _update_text(
                f"Point {idx}  |  Cell {cell}\n"
                f"Config [{ci+1}/{len(valid)}]: {seed}\n"
                f"Manipulability: {manip:.4f}\n"
                f"All valid ({len(valid)}): {', '.join(valid)}\n"
                f"Left/Right arrows to cycle")

        def on_pick(point):
            _, idx = tree.query(point)
            _st['pt_idx'] = idx
            sig = self.signatures[idx]
            _st['valid'] = [keys[k] for k, v in enumerate(sig) if v]
            _st['cycle'] = 0
            if not _st['valid']:
                _update_text(f"Point {idx}: no valid configurations")
                return
            _show_current()

        pl.enable_surface_point_picking(callback=on_pick, left_clicking=True,
                                        show_message=False, pickable_window=False)

        def on_left():
            if _st['pt_idx'] is None or not _st['valid']:
                return
            _st['cycle'] = (_st['cycle'] - 1) % len(_st['valid'])
            _show_current()

        def on_right():
            if _st['pt_idx'] is None or not _st['valid']:
                return
            _st['cycle'] = (_st['cycle'] + 1) % len(_st['valid'])
            _show_current()

        pl.add_key_event("Left",  on_left)
        pl.add_key_event("Right", on_right)
        pl.camera.position    = (1.5, -1.5, 1.2)
        pl.camera.focal_point = (0.5,  0.0, 0.3)
        pl.camera.up          = (0.0,  0.0, 1.0)
        pl.show(auto_close=False)

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup(self):
        if self.shared_mesh_path and os.path.exists(self.shared_mesh_path):
            try:
                os.remove(self.shared_mesh_path)
            except OSError:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    t_start = time.time()

    mesh_file = r"plane_segments\Airfoil_Surface_example.stl"
    part_pos   = [0.5, 0, 0.3]
    part_euler = [0, 1.57, 3.14]
    num_points = 5000
    rob        = "abb_irb120"

    segmenter = RobotReachability(
        num_points, mesh_file,
        mesh_position=part_pos, mesh_orientation=part_euler,
        robot_name=rob)

    segmenter.run_jax_analysis(wrist_only=False)
    segmenter.refine_boundaries(total_dense_points=15000, boundary_radius=0.05,
                                wrist_only=False)
    segmenter.segment_into_cells(radius=0.05)
    segmenter.map_cells_to_mesh(distance_threshold=0.05)

    print(f"Total execution time: {time.time()-t_start:.2f}s")

    segmenter.visualize_with_pyvista()
    segmenter.visualize_result()
    segmenter.visualize_with_plotly("my_robot_cells.html")
    segmenter.visualize_manipulability_plotly("manipulability_map.html")
    segmenter.visualize_solid_mesh()

    segmenter.cleanup()

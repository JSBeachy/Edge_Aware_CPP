"""Mesh-segmentation algorithms, ported from ``Segmentation.ipynb``.

These are pure geometry methods (no robot / IK): they take an Open3D triangle
mesh and return per-vertex or per-triangle integer labels.  The notebook's inline
``draw_geometries`` / matplotlib calls have been removed; rendering is the GUI's
job.  Algorithm logic is otherwise kept faithful to the notebook.

Each method is registered in ``METHODS`` with the parameters it exposes so the
view can build its controls generically.  ``run(name, mesh, params, progress)``
dispatches to the chosen method and returns ``(kind, labels)`` where ``kind`` is
``"vertex"`` or ``"triangle"``.
"""

from collections import defaultdict, namedtuple

import numpy as np
import open3d as o3d


# ──────────────────────────────────────────────────────────────────────────────
# Shared mesh helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_per_triangle_normals(mesh):
    """Normalized normal vector of every triangle."""
    tri_verts = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    v0s = tri_verts[:, 1] - tri_verts[:, 0]
    v1s = tri_verts[:, 2] - tri_verts[:, 0]
    normals = np.cross(v0s, v1s)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / norms


def vertex_to_triangle_adjacency(mesh):
    """For each vertex, the indices of triangles it belongs to."""
    tri_adj = [[] for _ in range(len(mesh.vertices))]
    for index, tri in enumerate(np.asarray(mesh.triangles)):
        for v in tri:
            tri_adj[v].append(index)
    return tri_adj


def build_vertex_adjacency(mesh):
    """For each vertex, a sorted array of neighbouring vertex indices."""
    n = len(mesh.vertices)
    adj = [set() for _ in range(n)]
    for tri in np.asarray(mesh.triangles):
        a, b, c = tri
        adj[a].update([b, c])
        adj[b].update([a, c])
        adj[c].update([a, b])
    return [np.array(sorted(s), dtype=int) for s in adj]


def build_triangle_adjacency(mesh):
    """For each triangle, the list of triangles sharing a vertex with it."""
    mesh.compute_vertex_normals()
    n_tris = len(mesh.triangles)
    triangles = np.asarray(mesh.triangles)
    vert_to_tri = [[] for _ in range(len(mesh.vertices))]
    for t_idx, tri in enumerate(triangles):
        for v in tri:
            vert_to_tri[v].append(t_idx)
    tri_adj = [set() for _ in range(n_tris)]
    for tri_idx, tri in enumerate(triangles):
        for v in tri:
            tri_adj[tri_idx].update(vert_to_tri[v])
        tri_adj[tri_idx].discard(tri_idx)
    return [list(s) for s in tri_adj]


# ──────────────────────────────────────────────────────────────────────────────
# 1. Normal-based k-means clustering  (per-triangle labels)
# ──────────────────────────────────────────────────────────────────────────────

def kmeans_normals(mesh, k_clusters=6, progress=None, **_):
    from sklearn.cluster import KMeans
    if progress:
        progress(f"k-means on triangle normals (k={k_clusters}) ...")
    mesh.compute_triangle_normals()
    normals = np.asarray(mesh.triangle_normals)
    kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(normals)
    return "triangle", labels.astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Watershed segmentation  (per-vertex labels)
# ──────────────────────────────────────────────────────────────────────────────

def compute_vertex_curvature(mesh):
    """Per-vertex curvature: Frobenius norm of the covariance of adjacent
    triangle normals."""
    tri_normals = compute_per_triangle_normals(mesh)
    tri_adj = vertex_to_triangle_adjacency(mesh)
    n = len(mesh.vertices)
    curvature = np.zeros(n, dtype=float)
    for vertex in range(n):
        tri_indx = tri_adj[vertex]
        if len(tri_indx) == 0:
            continue
        neighbor_normals = tri_normals[tri_indx]
        if neighbor_normals.shape[0] == 1:
            continue
        cov = np.cov(neighbor_normals.T)
        curvature[vertex] = np.linalg.norm(cov, ord="fro")
    return curvature


def find_local_minima(curv, adj):
    n = len(curv)
    is_min = np.zeros(n, dtype=bool)
    for vertex in range(n):
        neigh = adj[vertex]
        if np.all(curv[vertex] < curv[neigh] - 1e-12):
            is_min[vertex] = True
    return is_min


def find_flat_components(curv, adj, flat_tol=1e-6):
    """DFS over near-equal-curvature vertices to find flat connected components."""
    n = len(curv)
    visited = np.zeros(n, dtype=bool)
    comp_id = -np.ones(n, dtype=int)
    components = []
    cid = 0
    for vertex in range(n):
        if visited[vertex]:
            continue
        stack = [vertex]
        visited[vertex] = True
        comp = []
        is_real_patch = False
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v] and abs(curv[u] - curv[v]) <= flat_tol:
                    is_real_patch = True
                    visited[v] = True
                    stack.append(v)
        if is_real_patch:
            components.append(np.array(comp, dtype=int))
            for v in comp:
                comp_id[v] = cid
            cid += 1
    return components, comp_id


def classify_and_label_flat_components(components, comp_id, curv, adj):
    """Label flat minima; mark plateaus (which descend later)."""
    labels = -np.ones(len(curv), dtype=int)
    next_label = 0
    comp_type = ["flat_min"] * len(components)
    for cid, comp in enumerate(components):
        is_a_plateau = False
        for vertex in comp:
            outside = np.array([u for u in adj[vertex] if comp_id[u] != cid], dtype=int)
            if outside.size == 0:
                continue
            if np.any(curv[outside] < curv[vertex] - 1e-12):
                is_a_plateau = True
                break
        if is_a_plateau:
            comp_type[cid] = "plateau"
        else:
            for v in comp:
                labels[v] = next_label
            next_label += 1
    return labels, next_label, comp_type


def steepest_descent_path(start, curv, adj, labels):
    path = []
    seen = set()
    u = start
    while True:
        path.append(u)
        seen.add(u)
        if labels[u] != -1:
            return path, labels[u]
        neigh = adj[u]
        if neigh.size == 0:
            return path, -2
        min_idx = int(neigh[np.argmin(curv[neigh])])
        if curv[min_idx] >= curv[u] - 1e-15:
            return path, -1
        u = min_idx
        if u in seen:
            return path, -2


def descend_plateaus(components, comp_id, comp_type, curv, adj, labels, next_label):
    for cid, comp in enumerate(components):
        if comp_type[cid] == "flat_min":
            continue
        if np.any(labels[comp] != -1):
            continue
        boundary = []
        for v in comp:
            for nb in adj[v]:
                if comp_id[nb] != cid:
                    boundary.append(nb)
        if len(boundary) == 0:
            newlabel = next_label
            next_label += 1
            labels[comp] = newlabel
            continue
        boundary = np.array(boundary, dtype=int)
        seed = int(boundary[np.argmin(curv[boundary])])
        path, encountered_label = steepest_descent_path(seed, curv, adj, labels)
        if encountered_label == -1:
            encountered_label = next_label
            next_label += 1
        labels[comp] = encountered_label
        for v in path:
            labels[v] = encountered_label
    return labels, next_label


def descend_remaining_vertices(curv, adj, labels, next_label):
    n = len(curv)
    for i in range(n):
        if labels[i] != -1:
            continue
        path, encountered_label = steepest_descent_path(i, curv, adj, labels)
        if encountered_label == -1:
            encountered_label = next_label
            next_label += 1
        for v in path:
            labels[v] = encountered_label
    return labels, next_label


def compute_region_boundary_vertices(labels, adj):
    region_vertices = defaultdict(list)
    for v_idx, label in enumerate(labels):
        region_vertices[label].append(v_idx)
    boundaries = {}
    for label, verts in region_vertices.items():
        border_vs = set()
        for v in verts:
            for nb in adj[v]:
                if labels[nb] != label:
                    border_vs.add(v)
                    break
        boundaries[label] = np.array(sorted(border_vs), dtype=int)
    return boundaries


def compute_watershed_depths(curv, labels, adj):
    unique_labels = np.unique(labels)
    depths = {}
    boundaries = compute_region_boundary_vertices(labels, adj)
    for lab in unique_labels:
        lab = int(lab)
        region_vs = np.where(labels == lab)[0]
        region_min = curv[region_vs].min()
        border_vs = boundaries.get(lab, np.array([], dtype=int))
        if border_vs.size == 0:
            depths[lab] = np.inf
        else:
            depths[lab] = curv[border_vs].min() - region_min
    return depths, boundaries


def merge_shallow_regions(labels, curv, adj, depththresh):
    labels = labels.copy()
    while True:
        depths, boundaries = compute_watershed_depths(curv, labels, adj)
        shallow = [lab for lab, d in depths.items() if d < depththresh]
        if len(shallow) == 0:
            break
        merged_any = False
        for lab in shallow:
            border_vs = boundaries.get(lab, np.array([], dtype=int))
            if border_vs.size == 0:
                continue
            b = int(border_vs[np.argmin(curv[border_vs])])
            neighbor_regions = set(labels[nb] for nb in adj[b] if labels[nb] != lab)
            if len(neighbor_regions) == 0:
                continue
            best_neighbor, best_curv = None, np.inf
            for nbr in neighbor_regions:
                shared = [nb for nb in adj[b] if labels[nb] == nbr]
                if len(shared) == 0:
                    continue
                c = curv[np.array(shared)].min()
                if c < best_curv:
                    best_curv, best_neighbor = c, nbr
            if best_neighbor is None:
                continue
            labels[labels == lab] = best_neighbor
            merged_any = True
        if not merged_any:
            break
    unique = np.unique(labels)
    mapping = {old: i for i, old in enumerate(unique)}
    for old, new in mapping.items():
        labels[labels == old] = new
    return labels


def watershed(mesh, depth_thresh=0.001, flat_tol=1e-8, progress=None, **_):
    """Curvature-watershed segmentation -> per-vertex labels."""
    def say(m):
        if progress:
            progress(m)

    mesh.compute_vertex_normals()
    say("Watershed: computing vertex curvature ...")
    curv = compute_vertex_curvature(mesh)
    adj = build_vertex_adjacency(mesh)

    say("Watershed: finding flat components ...")
    components, comp_id = find_flat_components(curv, adj, flat_tol=flat_tol)
    labels, next_label, comp_type = classify_and_label_flat_components(
        components, comp_id, curv, adj)

    say("Watershed: descending plateaus / remaining vertices ...")
    labels, next_label = descend_plateaus(
        components, comp_id, comp_type, curv, adj, labels, next_label)
    labels, next_label = descend_remaining_vertices(
        curv, adj, labels.copy(), next_label)

    say("Watershed: merging shallow regions ...")
    merged = merge_shallow_regions(labels, curv, adj, depth_thresh)
    return "vertex", merged.astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Surface-normal deviation region growing  (per-triangle labels)
# ──────────────────────────────────────────────────────────────────────────────

def segment_by_normal_deviation(mesh, max_angle_dev=45, progress=None):
    if progress:
        progress(f"Normal-deviation region growing (<= {max_angle_dev} deg) ...")
    mesh.compute_triangle_normals()
    tri_normals = np.asarray(mesh.triangle_normals)
    n_tris = len(np.asarray(mesh.triangles))

    tri_adj = build_triangle_adjacency(mesh)
    flatness_scores = np.zeros(n_tris, dtype=float)
    for i in range(n_tris):
        neighbors = tri_adj[i]
        if not neighbors:
            flatness_scores[i] = 1.0
            continue
        flatness_scores[i] = np.min(np.dot(tri_normals[neighbors], tri_normals[i]))

    sorted_indices = np.argsort(-flatness_scores)
    labels = -np.ones(n_tris, dtype=int)
    current_label = 0
    threshold = np.cos(np.deg2rad(max_angle_dev))
    for seed_idx in sorted_indices:
        if labels[seed_idx] != -1:
            continue
        if flatness_scores[seed_idx] < 0.2:
            labels[seed_idx] = -2          # noise
            continue
        labels[seed_idx] = current_label
        seed_normal = tri_normals[seed_idx]
        queue = [seed_idx]
        while queue:
            curr_tri = queue.pop(0)
            for nb in tri_adj[curr_tri]:
                if labels[nb] != -1:
                    continue
                if np.dot(tri_normals[nb], seed_normal) >= threshold:
                    labels[nb] = current_label
                    queue.append(nb)
        current_label += 1
    return labels


def prune_small_segments(mesh, labels, min_triangles=5):
    unique, counts = np.unique(labels, return_counts=True)
    small_labels = set(unique[counts < min_triangles])
    if not small_labels:
        return labels
    tri_adj = build_triangle_adjacency(mesh)
    new_labels = labels.copy()
    for i in range(len(labels)):
        if new_labels[i] in small_labels:
            neighbor_labels = [new_labels[n] for n in tri_adj[i] if new_labels[n] != -1]
            valid = [l for l in neighbor_labels if l not in small_labels]
            if valid:
                new_labels[i] = max(set(valid), key=valid.count)
    return new_labels


def normal_deviation(mesh, max_angle_dev=45, min_triangles=20, progress=None, **_):
    labels = segment_by_normal_deviation(mesh, max_angle_dev=max_angle_dev, progress=progress)
    labels = prune_small_segments(mesh, labels, min_triangles=min_triangles)
    return "triangle", labels.astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Bin-based PCA / boustrophedon decomposition  (per-vertex labels)
# ──────────────────────────────────────────────────────────────────────────────

def pca_boustrophedon(mesh, bin_size=0.02, min_triangle_count=5, progress=None, **_):
    def say(m):
        if progress:
            progress(m)

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centroid = np.mean(vertices, axis=0)
    cov = np.cov((vertices - centroid).T)
    _, eigvecs = np.linalg.eigh(cov)
    principal_axis = eigvecs[:, -1]

    tri_centroids = np.mean(vertices[triangles], axis=1)
    projected = np.dot(tri_centroids, principal_axis)
    min_val, max_val = np.min(projected), np.max(projected)
    range_val = max_val - min_val
    num_bins = int(range_val / bin_size) if bin_size > 0 else 0
    if num_bins < 5:
        num_bins = 5
        say(f"Bin size too large; using {num_bins} bins.")
    bins = np.linspace(min_val, max_val, num_bins + 1)

    say(f"PCA scan over {num_bins} slices for connectivity changes ...")
    critical_heights = [min_val]
    previous_num_components = -1
    for b in range(len(bins) - 1):
        lower, upper = bins[b], bins[b + 1]
        mask = (projected >= lower) & (projected <= upper)
        mask_indices = np.where(mask)[0]
        if len(mask_indices) == 0:
            current = 0
        else:
            sub = mesh.select_by_index(np.unique(triangles[mask_indices]))
            _, cluster_sizes, _ = sub.cluster_connected_triangles()
            current = len([s for s in cluster_sizes if s > min_triangle_count])
            if (previous_num_components != -1 and current != previous_num_components
                    and current > 0 and previous_num_components > 0):
                critical_heights.append(lower)
        previous_num_components = current

    critical_heights.append(max_val)
    say(f"Found {len(critical_heights) - 1} topological bands; labelling ...")
    final_vertex_labels = np.zeros(len(vertices))
    current_region_id = 0
    for i in range(len(critical_heights) - 1):
        lower, upper = critical_heights[i], critical_heights[i + 1]
        band_mask = (projected >= lower - 1e-6) & (projected <= upper + 1e-6)
        sub = mesh.select_by_index(np.unique(triangles[band_mask]))
        global_tri_indices = np.where(band_mask)[0]
        subset_unique_vertices = np.unique(triangles[global_tri_indices])

        tri_clusters, cluster_sizes, _ = sub.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        sub_triangles = np.asarray(sub.triangles)
        flat_local_verts = sub_triangles.flatten()
        flat_cluster_ids = np.repeat(tri_clusters, 3)
        flat_global_verts = subset_unique_vertices[flat_local_verts]
        final_vertex_labels[flat_global_verts] = current_region_id + flat_cluster_ids
        current_region_id += len(cluster_sizes) if len(cluster_sizes) > 0 else 0

    return "vertex", final_vertex_labels.astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# Method registry  (consumed by the view to build parameter controls)
# ──────────────────────────────────────────────────────────────────────────────

Param = namedtuple("Param", "name label kind minimum maximum step decimals default")

METHODS = {
    "Normal k-means": dict(
        fn=kmeans_normals, kind="triangle",
        params=[Param("k_clusters", "Clusters (k)", "int", 2, 40, 1, 0, 6)],
    ),
    "Watershed (curvature)": dict(
        fn=watershed, kind="vertex",
        params=[Param("depth_thresh", "Depth threshold", "float",
                      1e-4, 0.5, 5e-4, 4, 1e-3)],
    ),
    "Normal deviation": dict(
        fn=normal_deviation, kind="triangle",
        params=[Param("max_angle_dev", "Max angle dev (deg)", "int", 5, 90, 1, 0, 45),
                Param("min_triangles", "Min triangles/segment", "int", 1, 200, 1, 0, 20)],
    ),
    "PCA boustrophedon": dict(
        fn=pca_boustrophedon, kind="vertex",
        params=[Param("bin_size", "Bin size", "float", 0.002, 0.5, 0.002, 3, 0.02),
                Param("min_triangle_count", "Min triangles/cluster", "int", 1, 200, 1, 0, 5)],
    ),
}


def run(name, mesh, params, progress=None):
    """Dispatch to a registered method, returning ``(kind, labels)``."""
    spec = METHODS[name]
    return spec["fn"](mesh, progress=progress, **params)


# ──────────────────────────────────────────────────────────────────────────────
# Hierarchical segmentation
# ──────────────────────────────────────────────────────────────────────────────

def to_triangle_labels(mesh, kind, labels):
    """Per-triangle labels for any method.  Vertex labels are reduced to one label
    per triangle by majority vote of its three vertices (ties -> first vertex)."""
    labels = np.asarray(labels)
    if kind == "triangle":
        return labels
    vl = labels[np.asarray(mesh.triangles)]          # (n_tris, 3)
    a, b, c = vl[:, 0], vl[:, 1], vl[:, 2]
    return np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, a)))


def submesh_from_triangles(mesh, tri_idx):
    """Build a standalone mesh from a subset of triangle indices.  Submesh triangle
    ``j`` corresponds to parent triangle ``tri_idx[j]`` (order preserved)."""
    verts = np.asarray(mesh.vertices)
    sel = np.asarray(mesh.triangles)[tri_idx]
    uniq, inverse = np.unique(sel, return_inverse=True)
    sub = o3d.geometry.TriangleMesh()
    sub.vertices = o3d.utility.Vector3dVector(verts[uniq])
    sub.triangles = o3d.utility.Vector3iVector(inverse.reshape(-1, 3).astype(np.int32))
    sub.compute_vertex_normals()
    return sub


def run_hierarchy(mesh, stages, progress=None):
    """Run a sequence of segmentation stages hierarchically.

    ``stages`` is a list of ``(method_name, params)``.  Stage 1 segments the whole
    mesh.  Each later stage re-segments every parent segment independently, and the
    parent/child labels are combined into fresh consecutive labels.

    A single stage keeps its method's native ``kind`` (vertex or triangle) so simple
    runs display exactly as before.  Two or more stages return per-triangle labels
    (the granularity at which regions are extracted), which also render crisply.
    """
    name0, params0 = stages[0]
    kind0, labels0 = run(name0, o3d.geometry.TriangleMesh(mesh), params0, progress=progress)
    if len(stages) == 1:
        return kind0, labels0

    current = to_triangle_labels(mesh, kind0, labels0).copy()
    for si, (name, params) in enumerate(stages[1:], start=2):
        parents = [p for p in np.unique(current) if p >= 0]
        if progress:
            progress(f"Stage {si} ({name}): refining {len(parents)} parent segments ...")
        new = -np.ones(len(current), dtype=int)
        counter = 0
        for p in parents:
            tri_idx = np.where(current == p)[0]
            sub = submesh_from_triangles(mesh, tri_idx)
            if len(sub.triangles) < 2:
                new[tri_idx] = counter
                counter += 1
                continue
            try:
                kb, lb = run(name, sub, params)
                sub_tri = to_triangle_labels(sub, kb, lb)
            except Exception:
                sub_tri = np.zeros(len(tri_idx), dtype=int)
            for child in np.unique(sub_tri):
                new[tri_idx[sub_tri == child]] = counter
                counter += 1
        current = new
    return "triangle", current
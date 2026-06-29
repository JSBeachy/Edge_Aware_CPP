"""Compute geodesic distances on a triangle mesh with two methods.

  * MMP (exact)  -- pygeodesic.geodesic.PyGeodesicAlgorithmExact
  * Heat method  -- potpourri3d.MeshHeatMethodDistanceSolver

Both solve geodesic distance to every vertex from a source, which may be a
single vertex or a set of vertices (e.g. the mesh boundary loop). The MMP
result is exact (the ground truth); the heat method is a fast approximation.
The script loads a mesh, runs both from the same source, times them, and
reports how closely the heat method matches the exact distances.
"""

import argparse
import time

import numpy as np
import pyvista as pv
import trimesh
from pygeodesic import geodesic
import potpourri3d as pp3d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def load_mesh(path):
    """Load a mesh as (vertices Nx3 float64, faces Mx3 int32)."""
    mesh = trimesh.load(path, process=True, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return vertices, faces


def boundary_edges(faces):
    """Boundary edges of the mesh as an (E, 2) array of vertex-index pairs.

    Every triangle contributes three undirected edges; a boundary edge is one
    that appears in exactly one triangle.
    """
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    return uniq[counts == 1]


def boundary_vertices(faces):
    """Indices of vertices on the mesh boundary (edges used by only one face)."""
    return np.unique(boundary_edges(faces))


def boundary_path(vertices, faces, v_start, v_end):
    """Vertex indices of the shortest boundary arc between two boundary vertices.

    The boundary edges form a graph (Euclidean edge lengths as weights); the
    path is the shorter of the two arcs of the boundary loop connecting the two
    endpoints, returned in order from ``v_start`` to ``v_end`` (inclusive).
    """
    be = boundary_edges(faces)
    w = np.linalg.norm(vertices[be[:, 0]] - vertices[be[:, 1]], axis=1)
    n = len(vertices)
    # Undirected graph restricted to boundary edges (interior vertices isolated).
    rows = np.concatenate([be[:, 0], be[:, 1]])
    cols = np.concatenate([be[:, 1], be[:, 0]])
    data = np.concatenate([w, w])
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))

    dist, pred = dijkstra(graph, indices=v_start, return_predecessors=True)
    if not np.isfinite(dist[v_end]):
        raise ValueError("no boundary path connects the two picked points")
    path = [int(v_end)]
    while path[-1] != v_start:
        path.append(int(pred[path[-1]]))
    return path[::-1]


def pick_boundary_span(vertices, faces):
    """Interactively pick two surface points; return the boundary arc between them.

    Opens a window showing the mesh with its boundary highlighted. The user
    clicks two points; each is snapped to the nearest boundary vertex, and the
    window closes once two points are picked. Returns the ordered list of
    boundary vertex indices on the shortest boundary arc between them.
    """
    pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    mesh = pv.PolyData(vertices, pv_faces)
    bverts = boundary_vertices(faces)
    bpts = vertices[bverts]
    # KD-tree over boundary vertices to snap each click to the nearest one.
    from scipy.spatial import cKDTree

    tree = cKDTree(bpts)
    picks = []

    plotter = pv.Plotter(title="Pick two boundary points")
    plotter.add_mesh(mesh, color="lightgray", show_edges=False)
    plotter.add_points(
        bpts, color="red", render_points_as_spheres=True, point_size=8
    )
    plotter.add_text(
        "Click two points near the boundary (red).\n"
        "Window closes after the second pick.",
        font_size=10,
    )
    radius = 0.015 * float(np.ptp(vertices, axis=0).max())

    def on_pick(point, *args):
        _, idx = tree.query(np.asarray(point))
        vidx = int(bverts[idx])
        picks.append(vidx)
        plotter.add_mesh(
            pv.Sphere(radius=radius, center=vertices[vidx]), color="yellow"
        )
        if len(picks) >= 2:
            plotter.close()

    plotter.enable_surface_point_picking(
        callback=on_pick, show_point=True, show_message=False
    )
    plotter.show()

    if len(picks) < 2:
        raise ValueError("two boundary points were not picked")
    return boundary_path(vertices, faces, picks[0], picks[1])


def mmp_distances(vertices, faces, sources):
    """Exact geodesic distance from a set of source vertices via MMP."""
    algo = geodesic.PyGeodesicAlgorithmExact(vertices, faces)
    distances, _ = algo.geodesicDistances(np.asarray(sources, dtype=np.int32))
    return distances


def heat_distances(vertices, faces, sources, t_coef=1.0):
    """Approximate geodesic distance from a set of source vertices (heat method).

    ``t_coef`` scales the diffusion time (t = t_coef * mean_edge_length**2).
    Smaller values diffuse less, sharpening corners and the medial axis at the
    cost of more noise on irregular triangles.
    """
    solver = pp3d.MeshHeatMethodDistanceSolver(vertices, faces, t_coef=t_coef)
    return solver.compute_distance_multisource(list(map(int, sources)))


def band_edges(clim, n_bands=None, band_width=None):
    """Distance band boundaries for a panel given its color range ``clim``.

    Exactly one of ``n_bands`` (a band *count* spanning the range) or
    ``band_width`` (a fixed band *width* in mesh units) selects the banding;
    ``band_width`` wins if both are given. Returns ``None`` for a smooth
    gradient, otherwise the edge array (length = number of bands + 1).
    """
    if band_width:
        # Fixed-width bands starting at clim[0]; the last band extends to or
        # just past clim[1] so every distance falls inside a full-width band.
        n = max(1, int(np.ceil((clim[1] - clim[0]) / band_width)))
        return clim[0] + band_width * np.arange(n + 1)
    if n_bands:
        return np.linspace(clim[0], clim[1], n_bands + 1)
    return None


def visualize(
    vertices,
    faces,
    sources,
    d_mmp,
    d_heat,
    n_bands=None,
    band_width=None,
    error_bands=None,
    error_clip=100.0,
):
    """Show MMP, heat, and error distance fields in linked side-by-side views.

    Distance panels (MMP, heat): if ``n_bands`` (a count) or ``band_width`` (a
    fixed width in mesh units) is given, each is rendered as discrete distance
    bands (a quantized colormap) with black iso-contour lines at the band
    boundaries; ``band_width`` takes precedence. Otherwise a smooth gradient.

    Error panel: independent of the distance banding. By default it is a smooth
    full-resolution gradient with a finely labelled colorbar so the precise
    error level is readable everywhere. ``error_bands`` (a count) instead
    quantizes the error into that many bands with contour lines. ``error_clip``
    (a percentile, default 100 = the true max) caps the error color range so a
    few corner outliers don't wash out the low-error structure across the rest
    of the surface.
    """
    # PyVista PolyData wants faces as a flat [3, i, j, k, 3, ...] array.
    pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    mesh = pv.PolyData(vertices, pv_faces)

    err = np.abs(d_heat - d_mmp)
    # MMP and heat share one distance scale so equal colors mean equal distance
    # and their bands are directly comparable; the error panel has its own scale.
    dist_clim = (0.0, float(max(d_mmp.max(), d_heat.max())))
    dist_band = {"n_bands": n_bands, "band_width": band_width}
    # Error gets its own resolution and scale, decoupled from the distance bands.
    err_top = float(np.percentile(err, error_clip)) if error_clip < 100 else float(err.max())
    err_top = err_top if err_top > 0 else 1.0
    err_title = f"|Heat - MMP|  (mean {err.mean():.2f}, max {err.max():.2f})"
    panels = [
        ("MMP (exact)", d_mmp, "viridis", dist_clim, dist_band),
        ("Heat method", d_heat, "viridis", dist_clim, dist_band),
        (err_title, err, "inferno", (0.0, err_top), {"n_bands": error_bands}),
    ]
    radius = 0.01 * float(np.ptp(vertices, axis=0).max())

    plotter = pv.Plotter(shape=(1, 3), title="Geodesic distance")
    for col, (title, field, cmap, clim, band_kw) in enumerate(panels):
        plotter.subplot(0, col)
        plotter.add_text(title, font_size=10)

        panel_mesh = mesh.copy()
        panel_mesh["dist"] = field
        edges = band_edges(clim, **band_kw)
        if edges is not None:
            # Band boundaries -> quantized colormap + iso-contour lines. The
            # color range spans the (possibly extended) band edges so each
            # color slot is exactly one band wide.
            n_colors = len(edges) - 1
            band_clim = (float(edges[0]), float(edges[-1]))
            plotter.add_mesh(
                panel_mesh,
                scalars="dist",
                cmap=cmap,
                n_colors=n_colors,
                clim=band_clim,
                interpolate_before_map=True,
                scalar_bar_args={
                    "title": title,
                    "n_labels": min(len(edges), 11),
                    "fmt": "%.2f",
                },
            )
            contours = panel_mesh.contour(isosurfaces=edges[1:-1], scalars="dist")
            if contours.n_points:
                plotter.add_mesh(contours, color="black", line_width=2)
        else:
            # Smooth, full-resolution gradient with a finely labelled colorbar.
            plotter.add_mesh(
                panel_mesh,
                scalars="dist",
                cmap=cmap,
                clim=clim,
                n_colors=256,
                scalar_bar_args={"title": title, "n_labels": 10, "fmt": "%.2f"},
            )

        # Mark the source vertices in red (spheres for a small set, points
        # rendered as spheres for a large set such as a boundary loop).
        src_pts = vertices[np.asarray(sources, dtype=int)]
        if len(src_pts) <= 5:
            for pt in src_pts:
                plotter.add_mesh(pv.Sphere(radius=radius, center=pt), color="red")
        else:
            plotter.add_points(
                src_pts, color="red", render_points_as_spheres=True, point_size=8
            )
    plotter.link_views()
    plotter.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mesh",
        nargs="?",
        default="plane_segments/Airfoil_Surface_example.stl",
        help="Path to the mesh file (STL/OBJ/PLY/...).",
    )
    parser.add_argument(
        "-s",
        "--source",
        type=int,
        default=0,
        help="Source vertex index (default: 0). Ignored if --boundary is set.",
    )
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="Use the auto-detected mesh boundary loop as the source set.",
    )
    parser.add_argument(
        "--pick-span",
        action="store_true",
        help="Interactively pick two boundary points; the boundary arc between "
        "them becomes the source. Overrides --boundary and --source.",
    )
    parser.add_argument(
        "--bands",
        type=int,
        default=None,
        help="Number of discrete distance bands. Omit for a smooth gradient.",
    )
    parser.add_argument(
        "--band-width",
        type=float,
        default=None,
        help="Width of each discrete distance band in mesh units (overrides "
        "--bands). Omit for a smooth gradient.",
    )
    parser.add_argument(
        "--t-coef",
        type=float,
        default=1.0,
        help="Heat-method diffusion time scale (t = t_coef * mean_edge_len**2). "
        "Lower (e.g. 0.3) sharpens corners/medial axis; default 1.0.",
    )
    parser.add_argument(
        "--error-bands",
        type=int,
        default=None,
        help="Quantize the error panel into this many bands with contour lines. "
        "Omit for a smooth full-resolution error gradient (default).",
    )
    parser.add_argument(
        "--error-clip",
        type=float,
        default=100.0,
        help="Percentile (0-100) capping the error color range so corner "
        "outliers don't wash out low-error detail. Default 100 (true max); "
        "try 99 or 95 to reveal interior structure.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip the interactive visualization.",
    )
    args = parser.parse_args()

    vertices, faces = load_mesh(args.mesh)
    print(f"Loaded {args.mesh}: {len(vertices)} vertices, {len(faces)} faces")

    if args.pick_span:
        if len(boundary_vertices(faces)) == 0:
            parser.error("mesh has no boundary edges (closed surface)")
        sources = pick_boundary_span(vertices, faces)
        print(
            f"Source: picked boundary span ({len(sources)} vertices, "
            f"endpoints {sources[0]} -> {sources[-1]})\n"
        )
    elif args.boundary:
        sources = boundary_vertices(faces)
        if len(sources) == 0:
            parser.error("mesh has no boundary edges (closed surface)")
        print(f"Source: boundary loop ({len(sources)} vertices)\n")
    else:
        if not 0 <= args.source < len(vertices):
            parser.error(f"source {args.source} out of range [0, {len(vertices)})")
        sources = [args.source]
        print(f"Source vertex: {args.source}\n")

    t0 = time.perf_counter()
    d_mmp = mmp_distances(vertices, faces, sources)
    t_mmp = time.perf_counter() - t0
    print(f"MMP (exact)  : {t_mmp:8.4f} s   max dist = {d_mmp.max():.4f}")

    t0 = time.perf_counter()
    d_heat = heat_distances(vertices, faces, sources, t_coef=args.t_coef)
    t_heat = time.perf_counter() - t0
    print(f"Heat method  : {t_heat:8.4f} s   max dist = {d_heat.max():.4f}  (t_coef={args.t_coef})")

    # Compare the approximation against the exact ground truth.
    err = np.abs(d_heat - d_mmp)
    scale = d_mmp.max() if d_mmp.max() > 0 else 1.0
    print("\nHeat vs. MMP error:")
    print(f"  mean abs error : {err.mean():.6f}  ({100 * err.mean() / scale:.3f}% of max dist)")
    print(f"  max  abs error : {err.max():.6f}  ({100 * err.max() / scale:.3f}% of max dist)")

    if not args.no_show:
        visualize(
            vertices,
            faces,
            sources,
            d_mmp,
            d_heat,
            n_bands=args.bands,
            band_width=args.band_width,
            error_bands=args.error_bands,
            error_clip=args.error_clip,
        )


if __name__ == "__main__":
    main()

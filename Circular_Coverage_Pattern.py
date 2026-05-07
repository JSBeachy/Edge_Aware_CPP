import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.special import binom
from scipy.integrate import quad
from scipy.optimize import newton
import math

# ==========================================
# Methods 1 & 2: Math Concentric
# ==========================================
def generate_circular_path(r, p, method='concentric', theta_res=200):
    N = int(np.ceil(r / p))
    radii = [r - p/2 - i*p for i in range(N)]
    radii = [rad for rad in radii if rad > 0] 
    path_x, path_y = [], []
    
    if method == 'concentric':
        for i, rad in enumerate(radii):
            theta = np.linspace(0, 2*np.pi, theta_res)
            if i % 2 != 0: theta = theta[::-1]
            path_x.extend(rad * np.cos(theta))
            path_y.extend(rad * np.sin(theta))
    elif method == 'in_out':
        inward_radii, outward_radii = radii[::2], radii[1::2][::-1] 
        for i, rad in enumerate(inward_radii):
            theta = np.linspace(0, 2*np.pi, theta_res)
            if i % 2 != 0: theta = theta[::-1]
            path_x.extend(rad * np.cos(theta))
            path_y.extend(rad * np.sin(theta))
        for i, rad in enumerate(outward_radii):
            theta = np.linspace(0, 2*np.pi, theta_res)
            if i % 2 == 0: theta = theta[::-1] 
            path_x.extend(rad * np.cos(theta))
            path_y.extend(rad * np.sin(theta))
            
    return np.array(path_x), np.array(path_y)

# ==========================================
# Methods 3 & 4: Bézier Edge Interpolations
# ==========================================
class BezierPlanner2D:
    def __init__(self, radius, probe_width, mode='raster', Bezier_order=8, sample_points=25):
        self.radius = radius
        self.probe_width = probe_width
        self.mode = mode
        self.Bezier_order = Bezier_order
        self.Sample_num = sample_points
        self.tot_passes = math.ceil((2 * self.radius) / self.probe_width) if mode == 'raster' else math.ceil(self.radius / self.probe_width)
        self.setup_edges()

    def setup_edges(self):
        r_out = self.radius - (self.probe_width / 2.0)
        if self.mode == 'raster':
            t_left, t_right = np.linspace(np.pi/2, 3*np.pi/2, 50), np.linspace(np.pi/2, -np.pi/2, 50)
            e1, e2 = np.column_stack([r_out * np.cos(t_left), r_out * np.sin(t_left)]), np.column_stack([r_out * np.cos(t_right), r_out * np.sin(t_right)])
        elif self.mode == 'rings':
            theta = np.linspace(0, 2*np.pi, 100)
            r_in = max(r_out - (self.tot_passes - 1) * self.probe_width, self.probe_width / 2.0)
            e1, e2 = np.column_stack([r_out * np.cos(theta), r_out * np.sin(theta)]), np.column_stack([r_in * np.cos(theta), r_in * np.sin(theta)])
        self.edge1_CP, self.edge2_CP = self.fit_curve2d(e1), self.fit_curve2d(e2)

    def fit_curve2d(self, curve):
        n, n_opt = self.Bezier_order, self.Sample_num
        Bpatch = np.array([[(-1)**(j-i) * binom(n, j) * binom(j, i) for j in range(n+1)] for i in range(n+1)])
        Pix, Piy = cp.Variable(n+1), cp.Variable(n+1)
        proj = [i/n_opt for i in range(n_opt+1)]
        cost = 0
        cp_pts = np.array([curve[-1] if i == n_opt else curve[(i * len(curve)) // n_opt, :] for i in range(n_opt+1)])
        Kx, Ky = Bpatch.T @ Pix, Bpatch.T @ Piy
        for i in range(n_opt+1):
            V = np.array([proj[i]**k for k in range(n+1)])
            rsx, rsy = V @ Kx, V @ Ky
            cost += cp.square(cp.norm(cp.hstack([rsx - cp_pts[i][0], rsy - cp_pts[i][1]])))
        prob = cp.Problem(cp.Minimize(cost))
        prob.solve(solver=cp.SCS) 
        return np.column_stack([Pix.value, Piy.value])

    def bezier_curve2N(self, n, t, cps):
        return sum([binom(n, i) * (1 - t) ** (n - i) * t ** i * cps[i] for i in range(n + 1)], np.zeros(2))

    def bezier_derivative(self, n, t, cps):
        return sum([n * binom(n-1, i) * (1-t)**(n-1-i) * t**i * (cps[i+1] - cps[i]) for i in range(n)], np.zeros(2))

    def bezier_arc_length(self, n, t_start, t_end, cps):
        return quad(lambda t: np.linalg.norm(self.bezier_derivative(n, t, cps)), t_start, t_end)[0]

    def find_t_newton(self, n, cps, target_len, tol=1e-5):
        cum_t, t_min = [], 0
        while t_min <= 1:
            cum_t.append(t_min)
            if self.bezier_arc_length(n, t_min, 1.0, cps) < target_len: break
            f = lambda t: self.bezier_arc_length(n, t_min, t, cps) - target_len
            f_prime = lambda t: np.linalg.norm(self.bezier_derivative(n, t, cps))
            try: t_min = newton(f, min(1.0, t_min + 0.05), fprime=f_prime, tol=tol)
            except RuntimeError: t_min += 0.05
        cum_t.append(1.0)
        return cum_t

    def line_interpolator(self, interp_dist):
        n = self.Bezier_order
        cp_sets = [self.edge1_CP] if self.tot_passes == 1 else [self.edge1_CP * (1 - i/(self.tot_passes-1)) + self.edge2_CP * (i/(self.tot_passes-1)) for i in range(self.tot_passes)]
        return [np.vstack([self.bezier_curve2N(n, t, Pi) for t in self.find_t_newton(n, Pi, interp_dist)]) for Pi in cp_sets]

# ==========================================
# Methods 5 & 6: Fixed Contoured Rasters
# ==========================================
def generate_fixed_straight_raster(r, p, arc_res=20):
    r_out = r - p / 2.0
    N = int(np.ceil(np.pi * r_out / p)) + 1
    thetas = np.linspace(np.pi/2, -np.pi/2, N)
    path_x, path_y = [], []
    left_to_right = True 
    for i in range(N):
        x_edge, y_val = r_out * np.cos(thetas[i]), r_out * np.sin(thetas[i])
        xs = np.linspace(-x_edge, x_edge, 50) if left_to_right else np.linspace(x_edge, -x_edge, 50)
        path_x.extend(xs); path_y.extend(np.full_like(xs, y_val))
        if i < N - 1:
            t_start, t_end = thetas[i], thetas[i+1]
            t_conn = np.linspace(t_start, t_end, arc_res) if left_to_right else np.linspace(np.pi - t_start, np.pi - t_end, arc_res)
            path_x.extend(r_out * np.cos(t_conn)); path_y.extend(r_out * np.sin(t_conn))
        left_to_right = not left_to_right
    return np.array(path_x), np.array(path_y)

def generate_fixed_curved_raster(r, p, arc_res=20):
    r_out = r - p / 2.0
    N = int(np.ceil(np.pi * r_out / p)) + 1
    thetas, y_centers = np.linspace(np.pi/2, -np.pi/2, N), np.linspace(r_out, -r_out, N)
    path_x, path_y = [], []
    left_to_right = True 
    for i in range(N):
        y_edge, x_edge, y_center = r_out * np.sin(thetas[i]), r_out * np.cos(thetas[i]), y_centers[i]
        y_cp = 2 * y_center - y_edge 
        t = np.linspace(0, 1, 50)
        bx = (1-t)**2 * (-x_edge) + t**2 * (x_edge) if left_to_right else (1-t)**2 * (x_edge) + t**2 * (-x_edge)
        by = (1-t)**2 * y_edge + 2*(1-t)*t * y_cp + t**2 * y_edge
        path_x.extend(bx); path_y.extend(by)
        if i < N - 1:
            t_start, t_end = thetas[i], thetas[i+1]
            t_conn = np.linspace(t_start, t_end, arc_res) if left_to_right else np.linspace(np.pi - t_start, np.pi - t_end, arc_res)
            path_x.extend(r_out * np.cos(t_conn)); path_y.extend(r_out * np.sin(t_conn))
        left_to_right = not left_to_right
    return np.array(path_x), np.array(path_y)

# ==========================================
# Method 7: Optimized Profile & Hatch
# ==========================================
def generate_optimized_contour_and_hatch(r, p):
    r_contour, r_hatch = r - p / 2.0, r - 1.5 * p
    contour_x, contour_y, hatch_x, hatch_y = [], [], [], []
    
    # 1. Profile
    thetas = np.linspace(np.pi/2, -3*np.pi/2, 200)
    contour_x.extend(r_contour * np.cos(thetas))
    contour_y.extend(r_contour * np.sin(thetas))
    
    # 2. Hatch
    y_vals = np.arange(r_hatch, -r_hatch - 1e-9, -p)
    left_to_right = True 
    for y in y_vals:
        x_max = np.sqrt(max(0, r_hatch**2 - y**2))
        xs = np.linspace(-x_max, x_max, 50) if left_to_right else np.linspace(x_max, -x_max, 50)
        hatch_x.extend(xs); hatch_y.extend(np.full_like(xs, y))
        left_to_right = not left_to_right
        
    return np.array(contour_x), np.array(contour_y), np.array(hatch_x), np.array(hatch_y)

def generate_gap_exit_concentric(r, p, theta_res=200):
    """
    Creates concentric C-Rings with a gap width of exactly `p`.
    Indexes alternate sides of the gap. Ends by exiting straight out the gap.
    """
    N = int(np.ceil(r / p))
    radii = [r - p/2 - i*p for i in range(N)]
    radii = [rad for rad in radii if rad > 0] 
    
    path_x, path_y = [], []
    
    # Track direction: True = CCW (Top to Bottom), False = CW (Bottom to Top)
    ccw = True 
    
    for R in radii:
        # Calculate the angle that creates exactly a p/2 vertical offset
        if R > p/2:
            alpha = np.arcsin((p / 2.0) / R)
        else:
            # If the innermost circle is smaller than the gap, clamp it to a semi-circle
            alpha = np.pi / 2 
            
        if ccw:
            # Arc from Top down to Bottom (Counter-Clockwise)
            theta = np.linspace(alpha, 2*np.pi - alpha, theta_res)
        else:
            # Arc from Bottom up to Top (Clockwise)
            theta = np.linspace(2*np.pi - alpha, alpha, theta_res)
            
        path_x.extend(R * np.cos(theta))
        path_y.extend(R * np.sin(theta))
        
        ccw = not ccw
        
    # ==========================================
    # The Exit Maneuver
    # ==========================================
    # Get the X-coordinate where the last arc ended
    last_R = radii[-1]
    last_alpha = np.arcsin((p/2) / last_R) if last_R > p/2 else np.pi/2
    x_exit_start = last_R * np.cos(last_alpha)
    
    # 1. Step to the dead-center of the gap corridor (y=0)
    path_x.append(x_exit_start)
    path_y.append(0)
    
    # 2. Shoot straight out to the boundary
    path_x.append(r)
    path_y.append(0)
        
    return np.array(path_x), np.array(path_y)

# ==========================================
# Main Execution & 2x4 Plotting (8 Methods)
# ==========================================
if __name__ == "__main__":
    R = 100.0  
    P = 15.0   
    step_dist = 5.0
    
    def calc_len(x, y): return np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2))

    print("Generating pure geometric paths...")
    x1, y1 = generate_circular_path(R, P, 'concentric')
    x2, y2 = generate_circular_path(R, P, 'in_out')
    x5, y5 = generate_fixed_straight_raster(R, P)
    x6, y6 = generate_fixed_curved_raster(R, P)
    cx, cy, hx, hy = generate_optimized_contour_and_hatch(R, P)
    x7, y7 = np.concatenate([cx, hx]), np.concatenate([cy, hy])
    x8, y8 = generate_gap_exit_concentric(R, P)

    print("Generating Bézier optimizations... (Please wait)")
    planner_ras = BezierPlanner2D(R, P, mode='raster', sample_points=25)
    bx_ras, by_ras = [], []
    for i, path in enumerate(planner_ras.line_interpolator(step_dist)):
        if i % 2 != 0: path = path[::-1]
        bx_ras.extend(path[:,0]); by_ras.extend(path[:,1])
        
    planner_rng = BezierPlanner2D(R, P, mode='rings', sample_points=30)
    bx_rng, by_rng = [], []
    for i, path in enumerate(planner_rng.line_interpolator(step_dist)):
        if i % 2 != 0: path = path[::-1]
        bx_rng.extend(path[:,0]); by_rng.extend(path[:,1])

    # Plot Setup - 2x4 Grid
    datasets = [
        (x1, y1, f"1. Math Concentric\nLength: {calc_len(x1, y1):.1f} mm"),
        (x2, y2, f"2. Math In-Out\nLength: {calc_len(x2, y2):.1f} mm"),
        (bx_ras, by_ras, f"3. Bézier L/R Raster\nLength: {calc_len(bx_ras, by_ras):.1f} mm"),
        (bx_rng, by_rng, f"4. Bézier Outer/Inner\nLength: {calc_len(bx_rng, by_rng):.1f} mm"),
        (x5, y5, f"5. Fixed Straight Raster\nLength: {calc_len(x5, y5):.1f} mm"),
        (x6, y6, f"6. Fixed Curved Raster\nLength: {calc_len(x6, y6):.1f} mm"),
        (cx, cy, hx, hy, f"7. Profile & Hatch\nLength: {calc_len(x7, y7):.1f} mm"),
        (x8, y8, f"8. C-Ring Radial Exit\nLength: {calc_len(x8, y8):.1f} mm")
    ]

    fig, axes = plt.subplots(2, 4, figsize=(22, 11), facecolor='#1e1e1e')
    fig.patch.set_facecolor('#1e1e1e')
    axes = axes.flatten()

    for ax, data in zip(axes, datasets):
        ax.set_facecolor('#1e1e1e')
        ax.add_patch(plt.Circle((0, 0), R, color='#555555', fill=False, linestyle='--', lw=2, zorder=1))
        
        if len(data) == 5:
            # Special rendering for Method 7 (Profile & Hatch)
            c_x, c_y, h_x, h_y, title = data
            ax.plot([c_x[-1], h_x[0]], [c_y[-1], h_y[0]], color='gray', linestyle=':', lw=1.5, zorder=2)
            ax.plot(h_x, h_y, color='gray', linestyle=':', lw=1.5, zorder=2)
            ax.plot(c_x, c_y, color='#2980b9', lw=2, zorder=3, label='Profile')
            ax.plot(h_x, h_y, color='#27ae60', lw=2, zorder=3, label='Hatch')
            ax.plot(c_x[0], c_y[0], 'go', markersize=8, zorder=4)
            ax.plot(h_x[-1], h_y[-1], 'ro', markersize=8, zorder=4)
            ax.legend(loc='upper right', fontsize=8, facecolor='#1e1e1e', labelcolor='white')
            
        else:
            x, y, title = data
            ax.plot(x, y, color='gray', linestyle=':', lw=1.5, zorder=2)
            ax.plot(x, y, color='#a9c2eb', lw=2, zorder=3)
            ax.plot(x[0], y[0], 'go', markersize=8, zorder=4)
            ax.plot(x[-1], y[-1], 'ro', markersize=8, zorder=4)

        ax.set_title(title, color='white', fontsize=12, pad=12, fontweight='bold')
        ax.axis('equal')
        ax.set_xlim(-R*1.15, R*1.15)
        ax.set_ylim(-R*1.15, R*1.15)
        ax.axis('off')

    plt.tight_layout(pad=3.0)
    plt.show()

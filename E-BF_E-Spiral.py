import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.affinity import rotate
import matplotlib.pyplot as plt

def generate_algorithm_b_path(polygon, Lx, Ly, ov_x, ov_y):
    """
    Generates a 2D Coverage Path using Algorithm B.
    Correctly traces the border for the return path.
    """
    coords = list(polygon.exterior.coords)
    max_length = 0
    longest_edge_angle = 0
    
    # 1. Find the longest edge to determine optimal sweep direction
    for i in range(len(coords) - 1):
        p1, p2 = coords[i], coords[i+1]
        length = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length > max_length:
            max_length = length
            longest_edge_angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
            
    # Rotate polygon so the longest edge is completely horizontal
    rotated_poly = rotate(polygon, -longest_edge_angle, origin='centroid')
    minx, miny, maxx, maxy = rotated_poly.bounds
    
    d_fs = maxy - miny 
    
    # 2. Calculate number of stripes (n_s) and FORCE an even number
    n_s = int(np.ceil((d_fs - ov_x) / (Lx - ov_x)))
    if n_s % 2 != 0:
        n_s += 1  
        
    d_s = (d_fs - Lx) / max(1, (n_s - 1))
    
    path_points = []
    return_corridor = [] # We will store boundary points here for the trip home
    
    y_current = miny + (Lx / 2)
    direction = 1 # 1 = Left to Right
    
    # If we do an EVEN number of sweeps starting Left->Right, the final sweep
    # will be Right->Left. This means the drone finishes on the LEFT side.
    # Therefore, the return corridor MUST be reserved on the left boundary.
    
    # 3. Generate the Sweeps
    for i in range(n_s):
        # Create a horizontal line spanning wider than the polygon
        sweep_line = LineString([(minx - 100, y_current), (maxx + 100, y_current)])
        intersection = rotated_poly.intersection(sweep_line)
        
        if intersection.geom_type == 'LineString':
            int_coords = list(intersection.coords)
            # Ensure we strictly identify the left and right boundary intersections
            int_coords.sort(key=lambda p: p[0])
            p_left, p_right = int_coords[0], int_coords[-1]
            
            # Save the true boundary point (shifted slightly inward so the camera footprint 
            # doesn't clip outside the border) to build our perimeter return path later.
            return_corridor.append((p_left[0] + (Lx/2), p_left[1]))
            
            # Shorten the actual sweep on the left side by Lx to leave the corridor open
            p_start_sweep = (p_left[0] + Lx, p_left[1])
            p_end_sweep = p_right
                
            shortened_line = LineString([p_start_sweep, p_end_sweep])
            
            # Calculate waypoints along this specific stripe
            num_waypoints = int(np.ceil((shortened_line.length - ov_y) / (Ly - ov_y)))
            num_waypoints = max(2, num_waypoints)
            d_w = shortened_line.length / (num_waypoints - 1)
                
            stripe_points = []
            for j in range(num_waypoints):
                pt = shortened_line.interpolate(j * d_w)
                stripe_points.append((pt.x, pt.y))
            
            if direction == -1: # Reverse if sweeping Right->Left
                stripe_points.reverse()
                
            path_points.extend(stripe_points)
            
        y_current += d_s
        direction *= -1
        
    # 4. Phase 3: The Return Path along the Border
    # The drone is currently at the top-left. The return_corridor list was built
    # from bottom-to-top. We reverse it so the drone flies top-to-bottom.
    return_corridor.reverse()
    path_points.extend(return_corridor)

    # 5. Rotate everything back to the real-world coordinates
    final_path = []
    for pt in path_points:
        rotated_pt = rotate(Point(pt), longest_edge_angle, origin=polygon.centroid)
        final_path.append((rotated_pt.x, rotated_pt.y))
        
    return final_path



if __name__ == "__main__":
    #Example: An irregular pentagon (coordinates in meters)
    polygon_coords = [(0, 0), (120, 10), (140, 90), (60, 130), (-20, 80)]
    survey_area = Polygon(polygon_coords)

    # --- 2. Define Camera and Overlap Parameters ---
    # Lx: Camera footprint width (m)
    # Ly: Camera footprint height (m)
    # ov_x: Horizontal overlap (m)
    # ov_y: Vertical overlap (m)
    Lx = 20.0
    Ly = 15.0
    ov_x = 5.0
    ov_y = 5.0

    # Generate the Path
    path = generate_algorithm_b_path(survey_area, Lx, Ly, ov_x, ov_y)

    # Visualization
    # Extract X and Y coordinates for plotting
    poly_x, poly_y = survey_area.exterior.xy
    
    if path:
        path_x, path_y = zip(*path)
    else:
        path_x, path_y = [], []

    plt.figure(figsize=(10, 8))
    
    # Plot the survey area boundary
    plt.plot(poly_x, poly_y, color='#6699cc', alpha=0.7, linewidth=3, solid_capstyle='round', zorder=2, label='Survey Area')
    plt.fill(poly_x, poly_y, alpha=0.2, color='#6699cc')

    # Plot the generated path
    plt.plot(path_x, path_y, color='black', linewidth=1.5, linestyle='--', zorder=3, label='Coverage Path')
    
    # Scatter plot for waypoints
    plt.scatter(path_x, path_y, color='red', s=15, zorder=4, label='Waypoints')

    # Highlight start and end points
    if path:
        plt.scatter(path_x[0], path_y[0], color='green', s=100, marker='^', zorder=5, label='Start')
        plt.scatter(path_x[-1], path_y[-1], color='blue', s=100, marker='s', zorder=5, label='End')

    plt.title('Algorithm B: 2D Coverage Path Planning', fontsize=14)
    plt.xlabel('X (meters)', fontsize=12)
    plt.ylabel('Y (meters)', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.axis('equal') # Ensure the aspect ratio is 1:1 so angles aren't distorted
    
    plt.tight_layout()
    plt.show()

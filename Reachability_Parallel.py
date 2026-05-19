import pybullet as p
import pybullet_data
import open3d as o3d
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.spatial import cKDTree
import os
import multiprocessing
import tempfile
import roboticstoolbox as rtb
#from UR5Kinematics import UR5Kinematics

ROBOT_PROFILES = {
    "abb_irb120": {
        "urdf_path": r"abbIrb120.urdf",
        "elbow_singularity": -1.34,  # -76.9 degrees
        "wrist_singularity": 0.0,
        "shoulder_front_hint": 0.0,  # Reaching Forward (normal)
        "shoulder_back_hint": -2.0,  # Reaching Overhead
        "elbow_up_hint": -1.57,      # Elbow bent up 
        "elbow_down_hint": 0,        # Elbow bend down (normal)
        "wrist_up_hint": -1.57,      # Wrist fipped up
        "wrist_down_hint": 1.57      # Wrist flipped down (normal)
    },

    "ur5": {
        "urdf_path": r"ur5.urdf",
        "elbow_singularity": 0.0,    # Straight line
        "wrist_singularity": 0.0,
        "shoulder_front_hint": 0,   # Reaching Forward
        "shoulder_back_hint": 1.57, # Reaching Backwards
        "elbow_up_hint": -1.57,     # Elbow up
        "elbow_down_hint": 1.57,    # Elbow down
        "wrist_up_hint": -1.57,
        "wrist_down_hint": 1.57
    }
}

def _morton_sort_indices(points):
    """Return indices that sort 3D points along a Morton (Z-order) space-filling curve.

    Interleaves the bits of quantised x/y/z coordinates so that spatially
    adjacent points end up consecutive in the sort order — keeping warm IK
    seeds warm across the whole pass instead of resetting at every lex-sort
    row boundary.
    """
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


def worker_process(chunk_indices, chunk_points, chunk_normals, init_kwards, keys, wrist_only):
    init_kwards["connection_mode"] = p.DIRECT
    init_kwards["sample_points"] = False
    local_env = RobotReachability(**init_kwards)
    local_env.generate_all_seeds()
    num_points=len(chunk_points)
    # Pre-allocate lists to hold the results for each point
    point_successes = [[] for _ in range(num_points)]
    point_manips    = [[] for _ in range(num_points)]
    point_configs   = [[] for _ in range(num_points)]

    for key in keys: #loop through configurations
        master_seed = local_env.seeds[key]
        current_warm_seed = master_seed

        for i in range(num_points): #go point-by-point for a single configuration.
            pt = chunk_points[i]
            nm = chunk_normals[i]
            success, msg, manip, solved_joints = local_env.check_reachability(pt, nm, key, wrist_only, dynamic_seed=current_warm_seed)
            point_successes[i].append(success)
            point_manips[i].append(manip)
            point_configs[i].append(solved_joints)
            if success:
                current_warm_seed = solved_joints
            else:
                current_warm_seed = master_seed

    # Repackage the data so it matches tuple format expected by run_parallel_analysis
    results = []
    for i in range(num_points):
        results.append((chunk_indices[i], tuple(point_successes[i]), tuple(point_manips[i]), tuple(point_configs[i])))
    p.disconnect(local_env.client)
    return results

class RobotReachability:
    
    def __init__(self, num_points, mesh_path, mesh_position=[0,0.2,0], 
                 mesh_orientation=[0,0,0], base_position=[0,0,0], robot_name="abb_irb120",
                 connection_mode=p.GUI, sample_points=True, shared_mesh_path=None, ik_mode="numerical"):
        
        # Load robot profile
        if robot_name not in ROBOT_PROFILES:
            raise ValueError(f"Unsupported robot '{robot_name}'. Available profiles: {list(ROBOT_PROFILES.keys())}")
        self.profile = ROBOT_PROFILES[robot_name]  
        if sample_points: print("Loaded profile for", robot_name)   

        #save kwagrs for worker processes
        self.urdf_path=self.profile['urdf_path']
        self.mesh_path=mesh_path
        self.mesh_position=mesh_position
        self.mesh_orientation=mesh_orientation
        self.base_position=base_position
        self.robot_name=robot_name
        self.shared_mesh_path = shared_mesh_path
        self.ik_mode=ik_mode

        #self.ur5_kin=UR5Kinematics() if (ik_mode=="analytical" and robot_name=="ur5") else None

        self.num_processes=1
        self.signatures=[]
        self.manipulabilities=[]
        self.solved_configs=[]
        self.cell_ids=[]

        #Setup PyBullet
        self.client=p.connect(connection_mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0,0,-9.8)
        
        #Load Robot
        self.robot_id = p.loadURDF(self.urdf_path, basePosition=base_position, useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot_id)        
        self.ee_index= -1
        self.movable_joints = [] 
        #print(f"Total Joints Found: {self.num_joints}")
        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot_id, i)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            joint_type = info[2]
            # Identify End Effector by name (Usually 'link_6' or 'tool0')
            if connection_mode == p.GUI:
                print(f"ID {i}: Joint='{joint_name}' Link='{link_name}' Type={joint_type}")
            if "link_6" in link_name or "tool0" in link_name:
                self.ee_index = i
            # Store movable joints for IK control
            if joint_type != p.JOINT_FIXED:
                self.movable_joints.append(i)

        if self.ee_index == -1:
            print("WARNING: Could not find 'link_6'. Defaulting to last index.")
            self.ee_index = self.num_joints - 1
        self.rtb_robot = rtb.ERobot.URDF(os.path.abspath(self.urdf_path))
        if sample_points:
            #Mesh Processing
            self.mesh=o3d.io.read_triangle_mesh(mesh_path)
            if not self.mesh.has_triangles():
                raise ValueError("CRITICAL ERROR: Failed to load mesh. File path may be wrong.")
            self.mesh.remove_duplicated_vertices()
            self.mesh.remove_duplicated_triangles()
            self.mesh.remove_degenerate_triangles()
            self.mesh.compute_vertex_normals()
            
            self.mesh = self.mesh.subdivide_midpoint(number_of_iterations=2)
            print("Center:", self.mesh.get_center(), flush=True)
            self.mesh.scale(0.001, center=(0,0,0))
            center_offset = self.mesh.get_center()
            self.mesh.translate(-center_offset)
            #save file for each parallel processes to load
            self.shared_mesh_path = os.path.abspath("shared_temp_mesh.stl")
            o3d.io.write_triangle_mesh(self.shared_mesh_path, self.mesh)

            #Mesh Positioning and Sampling
            mesh_quat = p.getQuaternionFromEuler(mesh_orientation)
            rot_matrix_flat=p.getMatrixFromQuaternion(mesh_quat)
            R=np.array(rot_matrix_flat).reshape(3,3)
            self.mesh.rotate(R, center=(0, 0, 0))
            self.mesh.translate(mesh_position)

            self.pcd=self.mesh.sample_points_poisson_disk(number_of_points=num_points)
            self.points = np.asarray(self.pcd.points)
            self.normals= np.asarray(self.pcd.normals)
            print(f"Loaded mesh with with {len(self.points)} subsampled points")
            self.max_reach= self.calculate_max_reach()
            self.reachable_mask = self.filter_unreachable_by_distance(self.max_reach)

        else:
            self.mesh=None
            self.points=[]
            self.normals=[]
            self.max_reach=None
            self.reachable_mask=None

        #Load Mesh into PyBullet
        mesh_quat = p.getQuaternionFromEuler(mesh_orientation)
        visual_id = p.createVisualShape(shapeType = p.GEOM_MESH, fileName=self.shared_mesh_path, rgbaColor=[0.6, 0.6, 0.6, 1], meshScale=[1,1,1])
        collision_id = p.createCollisionShape(shapeType = p.GEOM_MESH, fileName = self.shared_mesh_path, meshScale=[1,1,1], flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
        
        self.mesh_body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=mesh_position,
            baseOrientation=mesh_quat
        )
    
    def generate_all_seeds(self):
        #Forms seed dictionary to give as general poses for each configuration. Not super generalized
        self.seeds={}
        prof=self.profile
        shoulder_opts=["front", "back"]
        elbow_opts= ['elbow_up', 'elbow_down']
        wrist_opts= ['wrist_up', "wrist_down"]
        for s in shoulder_opts:
            for e in elbow_opts:
                for w in wrist_opts:
                    name=f"{s}_{e}_{w}"
                    j1= prof["shoulder_front_hint"] if s =="front" else prof["shoulder_back_hint"]
                    j3= prof["elbow_up_hint"] if e == "elbow_up" else prof["elbow_down_hint"]
                    j5= prof["wrist_up_hint"] if w == "wrist_up" else prof["wrist_down_hint"]
                    j2 = 0.0 if s=="front" else -1.57
                    self.seeds[name]=[j1, j2, j3, 0, j5, 0]
        print(f"Generated {len(self.seeds)} seeds for {len(shoulder_opts)*len(elbow_opts)*len(wrist_opts)} regions.")

    def align_vector_to_normal(self,normal):
        #Calculate Quaternion to align robot z-axis to tool
        tool_axis=np.array([0,0,1])
        target_axis = normal
        rotation_axis=np.cross(tool_axis,target_axis)
        if np.linalg.norm(rotation_axis)<1e-6: #already aligned
            if np.dot(tool_axis, target_axis) > 0: 
                return [0, 0, 0, 1]
            return [0,0,0,1] 
                
        rotation_axis= rotation_axis/np.linalg.norm(rotation_axis)
        angle = np.arccos(np.dot(tool_axis, target_axis)) 
        q_xyz=rotation_axis*np.sin(angle/2)
        q_w=np.cos(angle/2)
        return list(q_xyz) + [q_w]   

    def calculate_max_reach(self):
        #Calculating maximum reach from URDF (summing joint distances) - could add saftey factor value
        current_joint_index = self.ee_index
        total_length=0.0
        while current_joint_index !=-1:
            joint_info = p.getJointInfo(self.robot_id, current_joint_index)
            parent_link_index=joint_info[16]
            offset_vec= joint_info[14]
            dist=np.linalg.norm(offset_vec)
            #print(f"Link {current_joint_index} is child of Link {parent_link_index}, and is offset by {dist}")
            total_length+=dist
            current_joint_index=parent_link_index  
        #print(f"Calculated Chain Length: {total_length:.3f}m")
        safety_factor = 1.5
        return(total_length*safety_factor)
    
    def filter_unreachable_by_distance(self, max_reach):
        dists=np.linalg.norm(self.points, axis=1)
        mask = dists < (max_reach + 0.1)
        print(f"Distance Culling: {len(self.points)-np.sum(mask)} points skipped due to being completely unreachable")
        return mask
    
    def check_manipulability(self, joint_positions): 
        #Calculate Yoshikawa manipulability Index, lower values indicate proximity to singularity
        jac_t, jac_r = p.calculateJacobian(
            self.robot_id, 
            self.ee_index, 
            localPosition=[0,0,0], 
            objPositions=joint_positions, 
            objVelocities=[0]*len(joint_positions), 
            objAccelerations=[0]*len(joint_positions)
        )
        jacobian = np.vstack((jac_t, jac_r))
        manipulability = np.sqrt(np.linalg.det(jacobian @ jacobian.T))
        return manipulability

    def check_collision(self):
        #Return true if colliding with self or environment
        contact_points=p.getContactPoints(bodyA=self.robot_id, bodyB=self.robot_id)
        for contact in contact_points:
            linkA, linkB = contact[3], contact[4]
            if abs(linkA-linkB) > 1 and contact[8] < -0.005: #Eliminates same-link overlap as false positive
                return True, "Self Collision"
        env_contacts = p.getContactPoints(bodyA=self.robot_id, bodyB=self.mesh_body_id)
        for contact in env_contacts:
            distance = contact[8]
            if distance < -0.005: 
                return True, "Part Collision"
        return False, "No Collision"
    
    def check_reachability(self, target_pos, target_normal, seed_name, wrist_only=False, dynamic_seed=None):
        prof=self.profile
        #Set up joint cage
        ll, ul, jr, rp=[], [], [], [] #lower/upper limit, joint ranges, rest poses
        is_front= "front" in seed_name
        is_elbow_up= "elbow_up" in seed_name
        is_wrist_up= "wrist_up" in seed_name
        
        #seed_conf=self.seeds[seed_name]
        seed_conf = dynamic_seed if dynamic_seed is not None else self.seeds[seed_name]
        target_azimuth = np.arctan2(target_pos[1], target_pos[0]) #Calculate the angle in the XY plane for shoulder hinting

        if wrist_only:
            new_seed_conf= [0]*len(self.movable_joints)
            new_seed_conf[4] = seed_conf[4] #Only set wrist joint,
            seed_conf=new_seed_conf

        singularity_buffer= 0.05
        for i, joint_id in enumerate(self.movable_joints):
            info=p.getJointInfo(self.robot_id, joint_id)
            lower, upper=info[8], info[9]
            current_rest= seed_conf[i]
            #Wrist Joint limits (Assumed J5, split usually at 0 deg- Our convention: wrist up means J5 < split)
            if joint_id==4:
                split = prof["wrist_singularity"]
                if is_wrist_up: 
                    upper = split - singularity_buffer
                else:
                    lower = split + singularity_buffer
            if not wrist_only: #Only assign check elbow/sholder joint limits for full seeds
                #Elbow Joint limits (Assumed J3, split varies - Our convention: wrist up means J5 < split)
                if joint_id==2:
                    split = prof["elbow_singularity"]
                    if is_elbow_up: 
                        upper = -singularity_buffer + split
                    else:
                        lower = singularity_buffer + split
                #Shoulder Joint rests (Assumed J1, rest depends on target azimuth)
                if joint_id==0:
                    if is_front:
                        current_rest=target_azimuth
                    else:
                        current_rest=(target_azimuth%(2*np.pi)-np.pi) #flip to opposite side of the circle

                    #For ABB, joint limit is actually +- 165 degrees, this ensure rest pose respects limits
                    if current_rest > upper:
                        current_rest= upper-0.1
                    if current_rest < lower:
                        current_rest= lower+0.1

            ll.append(lower)
            ul.append(upper)
            jr.append(upper - lower)
            rp.append(current_rest)

        for i, joint_id in enumerate(self.movable_joints):
             p.resetJointState(self.robot_id, joint_id, seed_conf[i])

        target_orient = self.align_vector_to_normal(-target_normal)

        joint_poses = self.solve_ik(target_pos, target_orient, ll, ul, jr, rp)
        if joint_poses is None:
            return False, f"IK Failed / Unreachable in {seed_name}", 0.0, None

        #all_joint_positions=[]
        for i, joint_id in enumerate(self.movable_joints):
            p.resetJointState(self.robot_id, joint_id, joint_poses[i])
            #all_joint_positions.append(joint_poses[i])
        
        #input(f"PAUSED: Inspecting seed '{seed_name}'. Press Enter in the terminal to continue...")    

        #quality=self.check_manipulability(all_joint_positions)
        actual_pos = p.getLinkState(self.robot_id, self.ee_index)[4]
        dist = np.linalg.norm(np.array(actual_pos) - np.array(target_pos))
        if dist > 0.01: 
            return False, f"Unreachable in {seed_name} ({dist:.3f}m)", 0.0, None
        is_collision, _ = self.check_collision()
        if is_collision:
            return False, "Collision", 0.0, None
        manipulability = self.check_manipulability(joint_poses)
        return True, "Success", manipulability, joint_poses

    def solve_ik(self, target_pos, target_orient, ll, ul, jr, rp):
        # PyBullet DLS IK with cage limits and rest-pose null-space regularization.
        # rest poses (rp) pull the solution toward the seed's configuration branch
        # in the null space, which is what produces consistent branch discrimination
        # across spatially adjacent points.  RTB's NR has no equivalent mechanism.
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, self.ee_index, target_pos, target_orient,
            lowerLimits=ll, upperLimits=ul,
            jointRanges=jr, restPoses=rp,
            maxNumIterations=250,
            residualThreshold=0.01,
        )
        return list(joint_poses)[:len(self.movable_joints)]

    def run_parallel_analysis(self, wrist_only=False, num_processes=None):
        if num_processes is None:
            num_processes= max(1, multiprocessing.cpu_count() - 1)
        self.num_processes = num_processes
        
        self.generate_all_seeds()
        keys=list(self.seeds.keys())
        if wrist_only:
            keys=keys[:2]
        print(f"Running parallel analysis with {num_processes} processes with orientations: {keys}")
        valid_indices=np.where(self.reachable_mask)[0]
        valid_points=self.points[valid_indices]
        valid_normals=self.normals[valid_indices]
        
        #Shuffle data
        #suffle_idx=np.random.permutation(len(valid_indices))
        #valid_indices=valid_indices[suffle_idx]
        #valid_points=valid_points[suffle_idx]
        #valid_normals=valid_normals[suffle_idx]

        sort_idx = _morton_sort_indices(valid_points)
        valid_indices = valid_indices[sort_idx]
        valid_points = valid_points[sort_idx]
        valid_normals = valid_normals[sort_idx]

        #Chunk Data
        chunks_idx = np.array_split(valid_indices, num_processes)
        chunks_points = np.array_split(valid_points, num_processes)
        chunks_normals = np.array_split(valid_normals, num_processes)

        init_kwargs={
            'num_points': 0,
            'mesh_path': self.mesh_path,
            'mesh_position': self.mesh_position,
            'mesh_orientation': self.mesh_orientation,
            'base_position': self.base_position,
            'robot_name': self.robot_name,
            'shared_mesh_path': self.shared_mesh_path,
            'ik_mode': self.ik_mode
        }
        
        tasks=[]
        for i in range(num_processes):
            if len(chunks_idx[i])>0:
                tasks.append((chunks_idx[i], chunks_points[i], chunks_normals[i], init_kwargs, keys, wrist_only))
        
        start_time=time.time()
        with multiprocessing.Pool(processes=num_processes) as pool:
            results= pool.starmap(worker_process, tasks)
            
        self.signatures      = [tuple([False]*len(keys))] * len(self.points)
        self.manipulabilities = [tuple([0.0]  *len(keys))] * len(self.points)
        self.solved_configs  = [tuple([None]  *len(keys))] * len(self.points)
        for worker_res in results:
            for original_idx, sig, man, configs in worker_res:
                self.signatures[original_idx]      = sig
                self.manipulabilities[original_idx] = man
                self.solved_configs[original_idx]  = configs

        print(f"Parallel analysis complete in {time.time()-start_time:.2f} seconds")

    def run_analysis(self, wrist_only=False):
        self.num_processes=1
        self.generate_all_seeds()
        self.signatures=[]
        self.manipulabilities=[]
        self.solved_configs=[]
        keys = list(self.seeds.keys())
        if wrist_only: #Only Keep 1 wrist up and 1 wrist down seed, and don't check elbow/sholder joint limits
            keys = keys[:2]
        start_time=time.time()
        for i in range(len(self.points)):
            if not self.reachable_mask[i]:
                self.signatures.append(tuple([False]*len(keys))) #mark all false as default for unreachable points
                self.manipulabilities.append(tuple([0.0]*len(keys)))
                self.solved_configs.append(tuple([None]*len(keys)))
                continue
            pt = self.points[i]
            nm = self.normals[i]
            res, res_man, res_cfg = [], [], []
            for key in keys:
                result, msg, man, solved_joints = self.check_reachability(pt, nm, key, wrist_only)
                res.append(result)
                res_man.append(man)
                res_cfg.append(solved_joints)
            self.signatures.append(tuple(res))
            self.manipulabilities.append(tuple(res_man))
            self.solved_configs.append(tuple(res_cfg))
        print(f"Analysis complete in {time.time()-start_time:.2f} seconds")

    def refine_boundaries(self, total_dense_points=10000, boundary_radius=0.04, wrist_only=False, num_processes=None):
        print("\n--- Starting Adaptive Boundary Refinement ---")
        if num_processes is None:
            num_processes = self.num_processes if hasattr(self, 'num_processes') else max(1, multiprocessing.cpu_count() - 1)
        #Find boundary points in sparse set        
        tree = cKDTree(self.points)
        boundary_indices = set()
        distances, indices = tree.query(self.points, k=6) #check 5 nearest neighbors (+self))
        for i, neighbors in enumerate(indices):
            my_sig = self.signatures[i] #get valid configs for neighboring points
            for n_idx in neighbors[1:]:
                if self.signatures[n_idx] != my_sig:
                    boundary_indices.add(i)
                    break
        if len(boundary_indices)==0:
            print("No boundary points found for refinement")
            return
        boundary_points = self.points[list(boundary_indices)]

        #Generate new dense points around boundaries
        dense_pcd = self.mesh.sample_points_poisson_disk(number_of_points=total_dense_points)
        dense_points = np.asarray(dense_pcd.points)
        dense_normals = np.asarray(dense_pcd.normals)
        boundary_tree = cKDTree(boundary_points)
        dists, _ = boundary_tree.query(dense_points)
        near_boundary_mask = dists < boundary_radius
        new_points = dense_points[near_boundary_mask]
        new_normals = dense_normals[near_boundary_mask] 
        print(f"Filtered {total_dense_points} dense points down to {len(new_points)} points near boundaries")
        if len(new_points)==0: return

        #Run IK on near-boundary points 
        keys = list(self.seeds.keys())
        if wrist_only: keys = keys[:2]
        valid_indices=np.arange(len(new_points))
        valid_new_points=new_points
        valid_new_normals=new_normals
        new_signatures       = [tuple([False]*len(keys))] * len(new_points)
        new_manipulabilities = [tuple([0.0]  *len(keys))] * len(new_points)
        new_configs          = [tuple([None]  *len(keys))] * len(new_points)
        start_time = time.time()
        if num_processes <=1:
            print(f"Running single-core evaluation on {len(new_points)} points")
            for i, original_idx in enumerate(valid_indices):
                pt = valid_new_points[i]
                nm = valid_new_normals[i]
                res, res_man, res_cfg = [], [], []
                for key in keys:
                    result, msg, man, solved_joints = self.check_reachability(pt, nm, key, wrist_only)
                    res.append(result)
                    res_man.append(man)
                    res_cfg.append(solved_joints)
                new_signatures[i]       = tuple(res)
                new_manipulabilities[i] = tuple(res_man)
                new_configs[i]          = tuple(res_cfg)
        else:
            print(f"Running parallel evaluation on {len(new_points)} points with {num_processes} processes")
            sort_idx = _morton_sort_indices(valid_new_points)
            valid_indices     = valid_indices[sort_idx]
            valid_new_points  = valid_new_points[sort_idx]
            valid_new_normals = valid_new_normals[sort_idx]
            chunks_idx = np.array_split(valid_indices, num_processes)
            chunks_points = np.array_split(valid_new_points, num_processes)
            chunks_normals = np.array_split(valid_new_normals, num_processes)

            init_kwargs={
                'num_points': 0,
                'mesh_path': self.mesh_path,
                'mesh_position': self.mesh_position,
                'mesh_orientation': self.mesh_orientation,
                'base_position': self.base_position,
                'robot_name': self.robot_name,
                'shared_mesh_path': self.shared_mesh_path,
                'ik_mode': self.ik_mode
            }

            tasks=[]
            for i in range(num_processes):
                if len(chunks_idx[i])>0:
                    tasks.append((chunks_idx[i], chunks_points[i], chunks_normals[i], init_kwargs, keys, wrist_only))

            with multiprocessing.Pool(processes=num_processes) as pool:
                results= pool.starmap(worker_process, tasks)

            for worker_res in results:
                for original_idx, sig, man, configs in worker_res:
                    new_signatures[original_idx]       = sig
                    new_manipulabilities[original_idx] = man
                    new_configs[original_idx]          = configs

        print(f"Boundary refinement complete in {time.time()-start_time:.2f} seconds")
        #Merge data
        self.points = np.vstack((self.points, new_points))
        self.normals = np.vstack((self.normals, new_normals))
        self.signatures.extend(new_signatures)
        self.manipulabilities.extend(new_manipulabilities)
        self.solved_configs.extend(new_configs)
        
        self.pcd = o3d.geometry.PointCloud()
        self.pcd.points = o3d.utility.Vector3dVector(self.points)
        self.pcd.normals = o3d.utility.Vector3dVector(self.normals)
        print(f"Refinment complete. Total resolution is now {len(self.points)} points")

    def visualize_signatures(self):
        #Colors points strictly by what they can do - wrist only.
        colors = []
        for sig in self.signatures:
            up, down = sig
            if up and down:
                colors.append([0, 1, 0]) # Green (Both)
            elif up and not down:
                colors.append([1, 1, 0]) # Yellow (Up Only)
            elif down and not up:
                colors.append([0, 0, 1]) # Blue (Down Only)
            else:
                colors.append([1, 0, 0]) # Red (Neither)
        self.pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        mesh_wire = o3d.geometry.LineSet.create_from_triangle_mesh(self.mesh)
        o3d.visualization.draw_geometries([self.pcd, mesh_wire, frame])  

    def segment_into_cells(self, radius=0.02):
        #print("Segmeneting surface into cells")
        tree= cKDTree(self.points)
        self.cell_ids = -1 * np.ones(len(self.points), dtype = int)
        current_cell_id=0
        for i in range(len(self.points)):
            if self.cell_ids[i] != -1: continue
            current_sig=self.signatures[i]
            queue=[i]
            self.cell_ids[i] = current_cell_id
            while len(queue)>0:
                idx=queue.pop(0)
                neighbors=tree.query_ball_point(self.points[idx], r=radius)
                for n_idx in neighbors:
                    if self.cell_ids[n_idx] == -1:
                        if self.signatures[n_idx] == current_sig:
                            self.cell_ids[n_idx]=current_cell_id
                            queue.append(n_idx)

            current_cell_id +=1
        print(f"Segmentation complete. Found {current_cell_id+1} unique cells")

    def resolve_overlapping_greedy_smooth(self, radius=0.5, smoothing_iterations=5):
        print(f"\n--- Resolving Multi-Config Cells (Greedy + Smooth) ---")
        start_time = time.time()

        # 1. Build Graph
        tree = cKDTree(self.points)
        # 2. Identify Anchors regions and multi-config regions
        self.labels = -1 * np.ones(len(self.points), dtype=int)
        locked = np.zeros(len(self.points), dtype=bool)

        anchor_count = 0
        overlap_count = 0
        for i in range(len(self.points)):
            sig = self.signatures[i]
            valid_configs = sum(sig)

            if valid_configs == 0:
                continue # Unreachable
            elif valid_configs == 1:
                # Anchor Point: Locked
                self.labels[i] = sig.index(True)
                locked[i] = True
                anchor_count += 1
            else:
                #Multi-region points: Greedy initialization (highest manipulability)
                valid_manips = [m if v else -1 for m, v in zip(self.manipulabilities[i], sig)]
                self.labels[i] = np.argmax(valid_manips)
                locked[i] = False
                overlap_count += 1
        
        print(f"  Found {anchor_count} Anchors (Locked) and {overlap_count} Overlaps (Unlocked).")

        # 3. Majority-Vote Smoothing (Only affects unlocked points)
        for iteration in range(smoothing_iterations):
            flips = 0
            new_labels = np.copy(self.labels)

            for i in range(len(self.points)):
                if locked[i] or self.labels[i] == -1:
                    continue # Cannot change locked or unreachable points

                # Find neighbors
                neighbors = tree.query_ball_point(self.points[i], r=radius)
                if len(neighbors) <= 1: continue

                # Tally neighbor labels
                label_counts = {}
                for n in neighbors:
                    lbl = self.labels[n]
                    if lbl != -1:
                        label_counts[lbl] = label_counts.get(lbl, 0) + 1

                if not label_counts: continue

                # Find most popular neighbor configuration
                best_label = max(label_counts, key=label_counts.get)

                # Flip if the crowd disagrees AND the point can physically achieve it
                if best_label != self.labels[i] and self.signatures[i][best_label]:
                    new_labels[i] = best_label
                    flips += 1

            self.labels = new_labels
            print(f"  Smoothing Iteration {iteration+1}: {flips} points flipped.")
            if flips == 0:
                break # Reached equilibrium

        self.cell_ids = self.labels
        print(f"Resolution complete in {time.time()-start_time:.2f}s.")
    
    def resolve_overlapping_regions(self, radius=0.05, alpha=1.0, beta=2.5, iterations=150000):
        print(f"\n--- Resolving Multi-Configuration Cells (alpha={alpha}, beta={beta}) ---")
        start_time = time.time()
        
        # 1. Build Graph
        tree = cKDTree(self.points)
        edges = tree.query_pairs(r=radius)
        
        neighbors = {i: [] for i in range(len(self.points))}
        for i, j in edges:
            neighbors[i].append(j)
            neighbors[j].append(i)

        # 2. Identify Anchors vs. Overlaps
        self.labels = -1 * np.ones(len(self.points), dtype=int)
        locked = np.zeros(len(self.points), dtype=bool)
        
        anchor_count = 0
        overlap_count = 0

        for i in range(len(self.points)):
            sig = self.signatures[i]
            valid_configs = sum(sig)

            if valid_configs == 0:
                continue # Unreachable
                
            elif valid_configs == 1:
                # Anchor Point: Lock it to its only valid configuration
                self.labels[i] = sig.index(True)
                locked[i] = True
                anchor_count += 1
                
            else:
                # Overlap Point: Initialize with best manipulability (Greedy)
                valid_manips = [m if v else -1 for m, v in zip(self.manipulabilities[i], sig)]
                self.labels[i] = np.argmax(valid_manips)
                locked[i] = False
                overlap_count += 1

        print(f"  Found {anchor_count} Anchor points (Locked) and {overlap_count} Overlap points (Unlocked).")

        # 3. Initialize Boundary List (Only UNLOCKED points can be processed)
        boundary_list = []
        for i in range(len(self.points)):
            if locked[i] or self.labels[i] == -1: 
                continue # Skip locked or unreachable points
            
            # If an unlocked point touches a point with a different label, it's a boundary
            for n in neighbors[i]:
                if self.labels[n] != -1 and self.labels[n] != self.labels[i]:
                    boundary_list.append(i)
                    break # Only need to add it once
                    
        # 4. The MRF Optimization Loop
        flips = 0
        for _ in range(iterations):
            if not boundary_list:
                break # Reached perfect equilibrium
                
            # Pick a random unlocked boundary point
            idx = boundary_list[np.random.choice(len(boundary_list))]
            old_label = self.labels[idx]
            
            # What labels are surrounding this point?
            neighbor_labels = [self.labels[n] for n in neighbors[idx] if self.labels[n] != -1]
            if not neighbor_labels: continue
            
            # Propose a flip
            new_label = np.random.choice(neighbor_labels)
            if new_label == old_label: continue
            
            # Ensure the point can physically achieve the proposed label
            if not self.signatures[idx][new_label]: continue
                
            # Delta Energy Calculation
            delta_data = self.manipulabilities[idx][old_label] - self.manipulabilities[idx][new_label]
            
            matches_old = sum(1 for n in neighbors[idx] if self.labels[n] == old_label)
            matches_new = sum(1 for n in neighbors[idx] if self.labels[n] == new_label)
            delta_smooth = matches_old - matches_new 
            
            delta_E = (alpha * delta_data) + (beta * delta_smooth)
            
            # Accept flip
            if delta_E < 0:
                self.labels[idx] = new_label
                flips += 1
                
                # Add affected UNLOCKED neighbors to the boundary check list
                for n in neighbors[idx]:
                    if not locked[n] and self.labels[n] != -1:
                        boundary_list.append(n)
        
        # Override cell IDs with our resolved configuration labels
        self.cell_ids = self.labels
        
        print(f"Resolution complete in {time.time()-start_time:.2f}s.")
        print(f"Performed {flips} flips to merge overlapping cells into anchor regions.")

    def map_cells_to_mesh(self, distance_threshold=0.05):
        mesh_vertices = np.asarray(self.mesh.vertices)
        valid_mask= self.cell_ids != -1
        valid_points = self.points[valid_mask] #Only consider points that were assigned to a reachable cell
        valid_cell_ids= self.cell_ids[valid_mask]
        self.vertex_cell_ids = -1 *np.ones(len(mesh_vertices), dtype=int) #All vertices start as unassigned
        if len(valid_points)==0: 
            print("No valid points to map to mesh")
            return
        #Build KDTree with reachable points
        tree = cKDTree(valid_points)
        distances, nearest_indices = tree.query(mesh_vertices) #return nearest point for each vertex

        valid_mapping_mask = distances < distance_threshold #Only assign if vertex is close enough to a valid point
        self.vertex_cell_ids[valid_mapping_mask] = valid_cell_ids[nearest_indices[valid_mapping_mask]]
        mapped_count = np.sum(valid_mapping_mask)
        print(f"Mapped {mapped_count} out of {len(mesh_vertices)} vertices to {len(np.unique(valid_cell_ids))} unique cells.")

    def visualize_result(self):
        num_cells=self.cell_ids.max() +1
        cell_colors_map = np.random.uniform(0,1, (num_cells,3))
        final_colors=[]
        for i in range((len(self.points))):
            if self.signatures[i] == (False,False):
                final_colors.append([1,0,0])
            else:
                c_id=self.cell_ids[i]
                final_colors.append(cell_colors_map[c_id])
        self.pcd.colors=o3d.utility.Vector3dVector(np.array(final_colors))
        mesh_wire=o3d.geometry.LineSet.create_from_triangle_mesh(self.mesh)
        o3d.visualization.draw_geometries([self.pcd, mesh_wire])

    def visualize_with_plotly(self, filename="reachability_map.html"):
        import plotly.graph_objects as go
        import plotly.colors as pc
        fig=go.Figure()
        keys=list(self.seeds.keys())
        v=np.asarray(self.mesh.vertices)
        t=np.asarray(self.mesh.triangles)
        fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=t[:,0], j=t[:,1], k=t[:,2], color='lightgrey', opacity=0.5))
        #colors = ['#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#00FFFF', '#FF00FF', '#FFA500', '#800080']
        unique_cells = np.unique(self.cell_ids)
        keys= list(self.seeds.keys())
        if len(unique_cells)>1:
            palette=pc.sample_colorscale("Turbo", len(unique_cells))
        else:
            palette=['rgb(17, 157, 255)']

        for i, cell_id in enumerate(unique_cells):
            if cell_id == -1:
                continue
            indices = np.where(self.cell_ids == cell_id)[0]
            pts = self.points[indices]
            sig= self.signatures[indices[0]]
            valid_configs=[keys[k] for k, is_valid in enumerate(sig) if is_valid]
            # Format the hover text
            # We use <br> to break lines in the hover box
            hover_text = f"<b>Cell ID: {cell_id}</b><br>Points: {len(pts)}<br><br><b>Valid Configs:</b><br>" + "<br>".join(valid_configs)
            
            fig.add_trace(go.Scatter3d(
                x=pts[:,0], 
                y=pts[:,1], 
                z=pts[:,2],
                mode='markers',
                marker=dict(
                    size=4, 
                    color=palette[i], # Assign unique color
                    line=dict(width=0)
                ),
                name=f"Cell {cell_id}",
                text=[hover_text] * len(pts), # Apply text to all points
                hoverinfo='text' # Only show our custom text
            ))
            
        fig.update_layout(
            title=f"Reachability Segmentation ({len(unique_cells)} Unique Regions)",
            scene=dict(aspectmode='data'),
            legend_title_text='Segments'
        )
        
        fig.write_html(filename)

    def visualize_manipulability_plotly(self, filename="manipulability_map.html"):
            import plotly.graph_objects as go

            fig = go.Figure()
            keys = list(self.seeds.keys())
            
            # Add the base mesh as background
            v = np.asarray(self.mesh.vertices)
            t = np.asarray(self.mesh.triangles)
            fig.add_trace(go.Mesh3d(
                x=v[:,0], y=v[:,1], z=v[:,2], 
                i=t[:,0], j=t[:,1], k=t[:,2], 
                color='lightgrey', opacity=0.3, name='Part', hoverinfo='skip'
            ))

            buttons = []
            
            #Add a point cloud trace for every configuration
            for i, key in enumerate(keys):
                # Extract scores and reachability specifically for this config
                manip_scores = [man[i] for man in self.manipulabilities]
                reachable_mask = [sig[i] for sig in self.signatures]
                
                # Filter to only show points that the robot can actually reach in this config
                pts = self.points[reachable_mask]
                scores = np.array(manip_scores)[reachable_mask]
                
                visible = (i == 0) # Make only the first configuration visible on load
                
                fig.add_trace(go.Scatter3d(
                    x=pts[:,0], y=pts[:,1], z=pts[:,2],
                    mode='markers',
                    marker=dict(
                        size=4,
                        color=scores,
                        colorscale='Viridis', # Color gradient for manipulability
                        colorbar=dict(title="Yoshikawa Index", x=-0.1),
                        showscale=True
                    ),
                    name=key,
                    visible=visible,
                    text=[f"Config: {key}<br>Manipulability: {s:.4f}" for s in scores],
                    hoverinfo='text'
                ))
                
                #Define the dropdown
                # Trace 0 is the Mesh (always True). Traces 1 to N are the point clouds.
                visibility = [True] + [False] * len(keys)
                visibility[i + 1] = True 
                
                buttons.append(dict(
                    label=key,
                    method="update",
                    args=[{"visible": visibility},
                        {"title": f"Manipulability for Configuration: {key}"}]
                ))

            #Attach the dropdown menu to the layout
            fig.update_layout(
                updatemenus=[dict(
                    active=0,
                    buttons=buttons,
                    x=1.0, y=1.0, # Position of the dropdown
                    xanchor="left", yanchor="top"
                )],
                title=f"Manipulability for Configuration: {keys[0]}",
                scene=dict(aspectmode='data')
            )
            
            fig.write_html(filename)
            print(f"Saved manipulability UI to {filename}")

    def visualize_solid_mesh(self):
            print("Visualizing solid mapped mesh...")
            num_cells = np.max(self.cell_ids) + 1
            np.random.seed(42) 
            cell_colors_map = np.random.uniform(0.1, 0.9, (num_cells, 3))
            vertex_colors = np.zeros((len(self.vertex_cell_ids), 3))
            for i, v_id in enumerate(self.vertex_cell_ids):
                if v_id == -1:
                    vertex_colors[i] = [1, 0, 0] # Red for unreachable
                else:
                    vertex_colors[i] = cell_colors_map[v_id]
            self.mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)           
            o3d.visualization.draw_geometries([self.mesh], mesh_show_back_face=True)

    def visualize_with_pyvista(self):
        import pyvista as pv
        import pybullet as pb

        if not hasattr(self, 'cell_ids') or len(self.cell_ids) == 0:
            raise RuntimeError("Run segment_into_cells() before visualize_with_pyvista().")
        if not hasattr(self, 'solved_configs') or len(self.solved_configs) == 0:
            raise RuntimeError("solved_configs empty — re-run run_parallel_analysis().")
        if not hasattr(self, 'seeds') or not self.seeds:
            self.generate_all_seeds()

        keys = list(self.seeds.keys())

        # Reconnect PyBullet DIRECT client if it was disconnected (e.g. after cleanup)
        if not pb.isConnected(self.client):
            self.client = pb.connect(pb.DIRECT)
            pb.setAdditionalSearchPath(pybullet_data.getDataPath())
            self.robot_id = pb.loadURDF(self.urdf_path, basePosition=self.base_position,
                                        useFixedBase=True, physicsClientId=self.client)
            self.movable_joints = [
                i for i in range(pb.getNumJoints(self.robot_id, physicsClientId=self.client))
                if pb.getJointInfo(self.robot_id, i, physicsClientId=self.client)[2] != pb.JOINT_FIXED
            ]

        # --- Surface mesh: Open3D → PyVista ---
        verts = np.asarray(self.mesh.vertices, dtype=np.float32)
        tris  = np.asarray(self.mesh.triangles, dtype=np.int32)
        faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int32), tris]).ravel()
        surface_pv = pv.PolyData(verts, faces)

        num_cells = int(np.max(self.cell_ids)) + 1
        rng = np.random.default_rng(42)
        palette = rng.uniform(0.2, 0.9, (num_cells + 1, 3))
        vertex_colors = np.array(
            [[0.8, 0.1, 0.1] if cid == -1 else palette[cid] for cid in self.vertex_cell_ids],
            dtype=np.float32
        )
        surface_pv.point_data["cell_color"] = vertex_colors

        # --- Robot link STL meshes (ABB IRB120) ---
        mesh_dir = os.path.join(os.path.dirname(os.path.abspath(self.urdf_path)),
                                "meshes", "irb120_3_58", "visual")
        link_files = ["base_link.stl"] + [f"link_{i}.stl" for i in range(1, 7)]
        link_meshes = [pv.read(os.path.join(mesh_dir, f)) for f in link_files]

        # --- Plotter ---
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

        # --- FK helper ---
        def _apply_config(q):
            for i, jid in enumerate(self.movable_joints):
                pb.resetJointState(self.robot_id, jid, q[i], physicsClientId=self.client)
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = np.array(self.base_position)
            link_actors[0].user_matrix = T
            for link_idx in range(6):
                state = pb.getLinkState(self.robot_id, link_idx,
                                        computeForwardKinematics=True,
                                        physicsClientId=self.client)
                pos = np.array(state[4])
                R = np.array(pb.getMatrixFromQuaternion(state[5])).reshape(3, 3)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3]  = pos
                link_actors[link_idx + 1].user_matrix = T
            pl.render()

        # Start robot at zero config
        _apply_config([0.0] * len(self.movable_joints))

        # --- Interaction state ---
        _st = {'pt_idx': None, 'valid': [], 'cycle': 0}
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
                f"Left/Right arrows to cycle"
            )

        def on_pick(point):
            _, idx = tree.query(point)
            _st['pt_idx'] = idx
            sig = self.signatures[idx]
            _st['valid'] = [keys[k] for k, v in enumerate(sig) if v]
            _st['cycle'] = 0
            if not _st['valid']:
                _update_text(f"Point {idx}: no valid configurations (unreachable or collision)")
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

    def cleanup(self):
        try:
            if self.shared_mesh_path and os.path.exists(self.shared_mesh_path):
                os.remove(self.shared_mesh_path)
        except OSError:
            pass
        if p.isConnected(self.client):
            p.disconnect(self.client)

if __name__ == "__main__":
    s=time.time()
    multiprocessing.freeze_support()
    mesh_file = r"plane_segments\Airfoil_Surface_example.stl"
    # Placement: 0.5m forward, 0.2m up. Rotated upright.
    part_pos = [0.5, 0, 0.3] 
    part_euler = [0, 1.57, 3.14] 
    num_points= 5000 #5000
    chosen_solver="numerical"
    rob="abb_irb120" # or "ur5"
    segmenter = RobotReachability(num_points, mesh_file, mesh_position=part_pos, mesh_orientation=part_euler, robot_name=rob, ik_mode=chosen_solver)
    # Reachability Check
    wrist_only=False
    #segmenter.run_analysis(wrist_only)
    segmenter.run_parallel_analysis(wrist_only=False)
    #if wrist_only:
    #    segmenter.visualize_signatures()
    
    segmenter.refine_boundaries(total_dense_points=15000, boundary_radius=0.05, wrist_only=wrist_only)

    # Cell Formation (Radius = 5cm neighbor search)
    segmenter.segment_into_cells(radius=0.05)
    segmenter.map_cells_to_mesh(distance_threshold=0.05)
    #segmenter.visualize_result()
    # --- Test A: The Simple Smooth ---
    #segmenter.resolve_overlapping_greedy_smooth(radius=0.05, smoothing_iterations=5)
    # --- Test B: The Energy Optimization ---
    #segmenter.resolve_overlapping_regions(radius=0.05, alpha=1.0, beta=2.5)
    #segmenter.map_cells_to_mesh(distance_threshold=0.05)
    print(f"Total execution time: {time.time()-s:.2f} seconds")

    # 3. View Results
    segmenter.visualize_with_pyvista()
    segmenter.visualize_result()
    segmenter.visualize_with_plotly("my_robot_cells.html")
    segmenter.visualize_manipulability_plotly("manipulability_map.html")
    segmenter.visualize_solid_mesh()
    
    segmenter.cleanup()


import pybullet as p
import pybullet_data
import time
import math
import numpy as np

from car_utils import spawn_car, drive_car


class ObjectFollowerEnv:
    def __init__(self, render_mode="human"):
        self.render_mode = render_mode
        self.client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)

        # Car and target IDs
        self.car = None
        self.target_sphere = None

        # Camera options
        self.cam_width = 320
        self.cam_height = 240
        self.fov = 60
        self.aspect = self.cam_width / self.cam_height
        self.near = 0.1
        self.far = 100.0
        self.projection_matrix = p.computeProjectionMatrixFOV(self.fov, self.aspect, self.near, self.far)

        # Laser config
        # Laser config - full 360° scan to detect ball in any direction
        self.num_laser_rays = 72  # every 5 degrees around the car
        self.laser_max_range = 100.0  # matches user's setting

    def reset(self):
        p.resetSimulation(self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)

        # Load plane
        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.client)

        # Walls (100x100)
        wall_half_extents = [50, 0.5, 2]
        wall_col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half_extents)
        wall_vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=wall_half_extents, rgbaColor=[0.5, 0.5, 0.5, 1])
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_id, baseVisualShapeIndex=wall_vis_id, basePosition=[0, 50, 2])
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_id, baseVisualShapeIndex=wall_vis_id, basePosition=[0, -50, 2])

        wall_half_extents_ew = [0.5, 50, 2]
        wall_col_id_ew = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half_extents_ew)
        wall_vis_id_ew = p.createVisualShape(p.GEOM_BOX, halfExtents=wall_half_extents_ew, rgbaColor=[0.5, 0.5, 0.5, 1])
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_id_ew, baseVisualShapeIndex=wall_vis_id_ew, basePosition=[50, 0, 2])
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_id_ew, baseVisualShapeIndex=wall_vis_id_ew, basePosition=[-50, 0, 2])

        # Spawn the car
        self.car = spawn_car(self.client, [0, 0, 0.1], [0, 0, 0], [1, 0, 0, 1])

        # Spawn the target sphere at a RANDOM position in the arena
        sphere_radius = 0.4
        sphere_col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=sphere_radius)
        sphere_vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=sphere_radius, rgbaColor=[0, 1, 0, 1])
        # Spawn at a random angle and distance (5-40m) from the car (which starts at origin)
        spawn_angle = np.random.uniform(0, 2 * np.pi)
        spawn_dist = np.random.uniform(5.0, 40.0)
        spawn_x = np.clip(spawn_dist * np.cos(spawn_angle), -48, 48)
        spawn_y = np.clip(spawn_dist * np.sin(spawn_angle), -48, 48)
        self.target_sphere = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=sphere_col_id,
            baseVisualShapeIndex=sphere_vis_id,
            basePosition=[spawn_x, spawn_y, 0.5]
        )

        # Make ball frictionless so it glides freely across the ground
        p.changeDynamics(self.target_sphere, -1,
                         lateralFriction=0.0,
                         spinningFriction=0.0,
                         rollingFriction=0.0,
                         linearDamping=0.0,
                         angularDamping=0.0,
                         physicsClientId=self.client)

        # Random ball movement state
        self.target_waypoint = [np.random.uniform(-48, 48), np.random.uniform(-48, 48)]
        self.last_change_time = time.time()
        self.current_speed = np.random.uniform(2.0, 4.0)
        self.random_turn_timer = 0.0

    def move_target_randomly(self):
        current_time = time.time()

        pos, _ = p.getBasePositionAndOrientation(self.target_sphere, physicsClientId=self.client)
        bx, by = pos[0], pos[1]

        dist = math.hypot(self.target_waypoint[0] - bx, self.target_waypoint[1] - by)

        should_change = False

        # Reached waypoint
        if dist < 2.5:
            should_change = True

        # Time-based change
        if current_time - self.last_change_time > np.random.uniform(6.0, 15.0):
            should_change = True

        # Random sudden direction change (10% chance every 2 seconds)
        if current_time - self.random_turn_timer > 2.0:
            self.random_turn_timer = current_time
            if np.random.random() < 0.1:
                should_change = True

        # Bounce away from walls – but still use wide range
        if abs(bx) > 46 or abs(by) > 46:
            self.target_waypoint = [np.random.uniform(-40, 40), np.random.uniform(-40, 40)]
            self.last_change_time = current_time
            self.current_speed = np.random.uniform(2.0, 4.0)
            should_change = False

        if should_change:
            r = np.random.random()
            if r < 0.4:
                # Full arena random point (covers the whole 100x100)
                self.target_waypoint = [np.random.uniform(-48, 48), np.random.uniform(-48, 48)]
            elif r < 0.7:
                # Opposite quadrant – forces ball to travel far across the arena
                self.target_waypoint = [
                    -np.sign(bx + 0.01) * np.random.uniform(15, 48),
                    -np.sign(by + 0.01) * np.random.uniform(15, 48)
                ]
            elif r < 0.85:
                # Edge/corner waypoint – pushes ball to arena edges
                edge = np.random.choice(['N', 'S', 'E', 'W', 'NE', 'NW', 'SE', 'SW'])
                edge_map = {
                    'N': (np.random.uniform(-40, 40), np.random.uniform(35, 48)),
                    'S': (np.random.uniform(-40, 40), np.random.uniform(-48, -35)),
                    'E': (np.random.uniform(35, 48), np.random.uniform(-40, 40)),
                    'W': (np.random.uniform(-48, -35), np.random.uniform(-40, 40)),
                    'NE': (np.random.uniform(30, 48), np.random.uniform(30, 48)),
                    'NW': (np.random.uniform(-48, -30), np.random.uniform(30, 48)),
                    'SE': (np.random.uniform(30, 48), np.random.uniform(-48, -30)),
                    'SW': (np.random.uniform(-48, -30), np.random.uniform(-48, -30)),
                }
                self.target_waypoint = list(edge_map[edge])
            else:
                # Nearby zigzag offset
                self.target_waypoint = [
                    bx + np.random.uniform(-20, 20),
                    by + np.random.uniform(-20, 20)
                ]
                self.target_waypoint[0] = np.clip(self.target_waypoint[0], -48, 48)
                self.target_waypoint[1] = np.clip(self.target_waypoint[1], -48, 48)

            self.last_change_time = current_time
            self.current_speed = np.random.uniform(1.5, 5.0)

        # Move towards waypoint
        dx = self.target_waypoint[0] - bx
        dy = self.target_waypoint[1] - by
        angle = math.atan2(dy, dx)

        target_vel_x = self.current_speed * math.cos(angle)
        target_vel_y = self.current_speed * math.sin(angle)

        p.resetBaseVelocity(self.target_sphere, [target_vel_x, target_vel_y, 0], [0, 0, 0], physicsClientId=self.client)

    def get_camera_image(self):
        """Get the FPV camera from the car's perspective."""
        car_pos, car_quat = p.getBasePositionAndOrientation(self.car, physicsClientId=self.client)
        car_mat = p.getMatrixFromQuaternion(car_quat)

        # Forward vector
        forward = [car_mat[0], car_mat[3], car_mat[6]]
        # Up vector
        up = [car_mat[2], car_mat[5], car_mat[8]]

        # Camera position: slightly above car center
        cam_pos = [
            car_pos[0] + forward[0] * 0.5,
            car_pos[1] + forward[1] * 0.5,
            car_pos[2] + 0.8
        ]

        target_pos = [
            cam_pos[0] + forward[0] * 10,
            cam_pos[1] + forward[1] * 10,
            cam_pos[2] + forward[2] * 10
        ]

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=cam_pos,
            cameraTargetPosition=target_pos,
            cameraUpVector=up
        )

        images = p.getCameraImage(
            self.cam_width, self.cam_height,
            view_matrix, self.projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client
        )

        rgb_opengl = np.reshape(images[2], (self.cam_height, self.cam_width, 4))
        rgb = np.array(rgb_opengl[:, :, :3], dtype=np.uint8)

        depth_buffer_opengl = np.reshape(images[3], [self.cam_height, self.cam_width])
        depth = self.far * self.near / (self.far - (self.far - self.near) * depth_buffer_opengl)

        return rgb, depth

    def get_laser_distance_to_target(self):
        """
        Cast rays in a FULL 360° circle around the car.
        Returns the distance to the target sphere if hit, or -1 if not hit.
        Also returns the angle offset from the car's forward direction
        (negative = ball is to the right, positive = ball is to the left).
        """
        car_pos, car_quat = p.getBasePositionAndOrientation(self.car, physicsClientId=self.client)
        car_mat = p.getMatrixFromQuaternion(car_quat)

        # Forward vector (XY plane)
        forward = [car_mat[0], car_mat[3], car_mat[6]]
        car_yaw = math.atan2(forward[1], forward[0])

        ray_from_z = car_pos[2] + 0.3  # slightly above ground

        # Full 360° sweep
        best_dist = -1
        best_angle_offset = 0.0

        for i in range(self.num_laser_rays):
            # Spread rays evenly across full circle
            ray_angle = car_yaw + (2 * math.pi * i / self.num_laser_rays)

            ray_from = [car_pos[0], car_pos[1], ray_from_z]
            ray_to = [
                car_pos[0] + self.laser_max_range * math.cos(ray_angle),
                car_pos[1] + self.laser_max_range * math.sin(ray_angle),
                ray_from_z
            ]

            result = p.rayTest(ray_from, ray_to, physicsClientId=self.client)

            if result[0][0] == self.target_sphere:
                hit_fraction = result[0][2]
                dist = hit_fraction * self.laser_max_range
                # Angle offset relative to car's forward, normalized to [-pi, pi]
                angle_offset = ray_angle - car_yaw
                angle_offset = (angle_offset + math.pi) % (2 * math.pi) - math.pi

                # Keep the closest hit
                if best_dist < 0 or dist < best_dist:
                    best_dist = dist
                    best_angle_offset = angle_offset

        return best_dist, best_angle_offset

    def get_true_distance(self):
        """Ground truth distance between car and target."""
        car_pos, _ = p.getBasePositionAndOrientation(self.car, physicsClientId=self.client)
        target_pos, _ = p.getBasePositionAndOrientation(self.target_sphere, physicsClientId=self.client)
        return math.hypot(car_pos[0] - target_pos[0], car_pos[1] - target_pos[1])

    def get_angle_to_target(self):
        """Get the angle from the car's forward direction to the target. Positive = target is to the left."""
        car_pos, car_quat = p.getBasePositionAndOrientation(self.car, physicsClientId=self.client)
        target_pos, _ = p.getBasePositionAndOrientation(self.target_sphere, physicsClientId=self.client)
        car_mat = p.getMatrixFromQuaternion(car_quat)

        forward = [car_mat[0], car_mat[3]]
        car_yaw = math.atan2(forward[1], forward[0])

        dx = target_pos[0] - car_pos[0]
        dy = target_pos[1] - car_pos[1]
        angle_to_target = math.atan2(dy, dx)

        # Relative angle (-pi to pi)
        rel_angle = angle_to_target - car_yaw
        # Normalize to [-pi, pi]
        rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi

        return rel_angle

    def step(self, action):
        """Action is [steering, throttle]. Returns true_dist."""
        drive_car(self.client, self.car, action)
        self.move_target_randomly()

        # Step physics multiple times for faster, more responsive simulation
        for _ in range(4):
            p.stepSimulation(self.client)

        return self.get_true_distance()

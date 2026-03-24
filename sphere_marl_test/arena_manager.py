import pybullet as p
import numpy as np
import os

class ArenaManager:
    def __init__(self, client, texture_path):
        self.client = client
        self.texture_path = texture_path
        self.obstacles = []
        self.walls = []

    # ADDED num_obstacles parameter here!
    def build_world(self, num_obstacles=0):
        plane = p.loadURDF("plane.urdf", physicsClientId=self.client)
        if os.path.exists(self.texture_path):
            tex_id = p.loadTexture(self.texture_path, physicsClientId=self.client)
            p.changeVisualShape(plane, -1, textureUniqueId=tex_id, physicsClientId=self.client)
        
        # 10x10 Walls
        wall_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[5, 0.1, 0.5])
        side_wall = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 5, 0.5])
        
        self.walls.append(p.createMultiBody(0, wall_shape, basePosition=[0, 5, 0.5]))
        self.walls.append(p.createMultiBody(0, wall_shape, basePosition=[0, -5, 0.5]))
        self.walls.append(p.createMultiBody(0, side_wall, basePosition=[5, 0, 0.5]))
        self.walls.append(p.createMultiBody(0, side_wall, basePosition=[-5, 0, 0.5]))

        # Obstacles (Dynamic Count)
        self.obstacles = []
        while len(self.obstacles) < num_obstacles:
            pos = [np.random.uniform(-3.5, 3.5), np.random.uniform(-3.5, 3.5), 0.4]
            if np.linalg.norm(pos[:2]) < 1.5: continue # Keep center clear
            oid = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.4]), basePosition=pos)
            self.obstacles.append(oid)
            
        return plane
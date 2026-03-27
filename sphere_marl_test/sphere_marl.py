import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import math
import time
from .marl_reward import MarlRewardManager
from .car_utils import spawn_agent, move_agent

class SphereMarlEnv(gym.Env):
    """
    Multi-Agent RL sphere chase environment.
    Two sphere agents (Ram=chaser, Hari=runner) in a 10x10 walled arena.
    Each agent has 36-ray LIDAR for spatial awareness.

    Observation (42-dim): [my_x, my_y, my_vx, my_vy, enemy_x, enemy_y] + [36 lidar]
    Action (2-dim): [force_x, force_y]
    """

    NUM_LIDAR_RAYS = 36
    LIDAR_RANGE = 10.0
    OBS_DIM = 6 + NUM_LIDAR_RAYS

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.client = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.OBS_DIM,), dtype=np.float32
        )

        self.reward_mgr = MarlRewardManager()
        self.tex_path = os.path.join(os.path.dirname(__file__), "../assets/texture.jpg")

        self.ram_wins = 0
        self.hari_wins = 0
        self.learning_agent = "ram"
        self.opponent_model = None

    def _get_random_spawn(self):
        return [np.random.uniform(-3.5, 3.5), np.random.uniform(-3.5, 3.5), 0.5]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.client is None:
            self.client = p.connect(p.GUI if self.render_mode == 'human' else p.DIRECT)

        p.resetSimulation(self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1 / 240.0, physicsClientId=self.client)

        # Build basic arena
        plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client)
        if os.path.exists(self.tex_path):
            tex = p.loadTexture(self.tex_path, physicsClientId=self.client)
            p.changeVisualShape(plane_id, -1, textureUniqueId=tex, physicsClientId=self.client)

        # 10x10 Walled arena
        wall_height = 1.0
        wall_thickness = 0.5
        arena_size = 10.0
        half_extents_x = [arena_size/2, wall_thickness/2, wall_height/2]
        half_extents_y = [wall_thickness/2, arena_size/2, wall_height/2]
        c1 = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents_x, physicsClientId=self.client)
        v1 = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents_x, rgbaColor=[0.5, 0.5, 0.5, 1], physicsClientId=self.client)
        c2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents_y, physicsClientId=self.client)
        v2 = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents_y, rgbaColor=[0.5, 0.5, 0.5, 1], physicsClientId=self.client)

        self.walls = []
        positions = [
            ([0, arena_size/2, wall_height/2], c1, v1),
            ([0, -arena_size/2, wall_height/2], c1, v1),
            ([arena_size/2, 0, wall_height/2], c2, v2),
            ([-arena_size/2, 0, wall_height/2], c2, v2)
        ]
        for pos, c_idx, v_idx in positions:
            w_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=c_idx, baseVisualShapeIndex=v_idx, basePosition=pos, physicsClientId=self.client)
            self.walls.append(w_id)

        self.reward_mgr.reset()

        r_pos = self._get_random_spawn()
        h_pos = self._get_random_spawn()
        while math.hypot(r_pos[0] - h_pos[0], r_pos[1] - h_pos[1]) < 3.0:
            h_pos = self._get_random_spawn()

        self.ram = spawn_agent(self.client, r_pos, [1, 0, 0, 1])   # Red
        self.hari = spawn_agent(self.client, h_pos, [0, 0, 1, 1])  # Blue

        self.ram_score = 0
        self.hari_score = 0

        # GUI overlay
        if self.render_mode == 'human':
            self.timer_text_id = p.addUserDebugText("Time Left: 30.0s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, physicsClientId=self.client)
            self.ram_text_id = p.addUserDebugText("Ram Score: 0.00", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, physicsClientId=self.client)
            self.hari_text_id = p.addUserDebugText("Hari Score: 0.00", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, physicsClientId=self.client)
            self.win_text_id = p.addUserDebugText(f"Wins - Ram: {self.ram_wins} | Hari: {self.hari_wins}", [-1, 0, 4], textColorRGB=[1, 1, 0], textSize=2, physicsClientId=self.client)

        return self._get_obs(self.learning_agent), {}

    def step(self, action):
        if self.learning_agent == "ram":
            ram_action = action
            if self.opponent_model is not None:
                hari_action, _ = self.opponent_model.predict(self._get_obs("hari"), deterministic=False)
            else:
                hari_action = np.array([0.0, 0.0], dtype=np.float32)
        else:
            hari_action = action
            if self.opponent_model is not None:
                ram_action, _ = self.opponent_model.predict(self._get_obs("ram"), deterministic=False)
            else:
                ram_action = np.array([0.0, 0.0], dtype=np.float32)

        move_agent(self.client, self.ram, ram_action)
        move_agent(self.client, self.hari, hari_action)
        p.stepSimulation(self.client)

        if self.render_mode == 'human':
            if not hasattr(self, '_last_step_time'):
                self._last_step_time = time.time()
            elapsed = time.time() - self._last_step_time
            sleep_time = (1 / 240.0) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self._last_step_time = time.time()

        ram_hit = any(c[2] in self.walls for c in p.getContactPoints(bodyA=self.ram, physicsClientId=self.client))
        hari_hit = any(c[2] in self.walls for c in p.getContactPoints(bodyA=self.hari, physicsClientId=self.client))

        ram_pos = p.getBasePositionAndOrientation(self.ram, physicsClientId=self.client)[0]
        hari_pos = p.getBasePositionAndOrientation(self.hari, physicsClientId=self.client)[0]
        ram_vel = p.getBaseVelocity(self.ram, physicsClientId=self.client)[0]
        hari_vel = p.getBaseVelocity(self.hari, physicsClientId=self.client)[0]

        ram_reward, hari_reward, is_done, msg = self.reward_mgr.calculate(
            ram_pos, hari_pos, ram_vel, hari_vel, 1 / 240.0, ram_hit, hari_hit
        )

        self.ram_score += ram_reward
        self.hari_score += hari_reward

        if self.render_mode == 'human':
            p.addUserDebugText(f"Time Left: {self.reward_mgr.time_left:.1f}s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, replaceItemUniqueId=self.timer_text_id, physicsClientId=self.client)
            p.addUserDebugText(f"Ram Score: {self.ram_score:.2f}", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, replaceItemUniqueId=self.ram_text_id, physicsClientId=self.client)
            p.addUserDebugText(f"Hari Score: {self.hari_score:.2f}", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, replaceItemUniqueId=self.hari_text_id, physicsClientId=self.client)

        if is_done:
            if msg == "CATCH":
                self.ram_wins += 1
                winner = "RAM"
            else:
                self.hari_wins += 1
                winner = "HARI"
            print(f"\n[Episode Over] {winner} WON | Rewards -> Ram: {self.ram_score:.2f}, Hari: {self.hari_score:.2f} | Total Wins -> Ram: {self.ram_wins}, Hari: {self.hari_wins}")

        if self.learning_agent == "ram":
            return self._get_obs("ram"), ram_reward, is_done, False, {}
        else:
            return self._get_obs("hari"), hari_reward, is_done, False, {}

    def _get_lidar(self, agent_id):
        pos, _ = p.getBasePositionAndOrientation(agent_id, physicsClientId=self.client)
        ray_from = []
        ray_to = []

        for i in range(self.NUM_LIDAR_RAYS):
            angle = (2.0 * math.pi * i) / self.NUM_LIDAR_RAYS
            ray_from.append([pos[0], pos[1], pos[2]])
            ray_to.append([
                pos[0] + self.LIDAR_RANGE * math.cos(angle),
                pos[1] + self.LIDAR_RANGE * math.sin(angle),
                pos[2]
            ])

        results = p.rayTestBatch(ray_from, ray_to, physicsClientId=self.client)
        distances = [res[2] for res in results]
        return np.array(distances, dtype=np.float32)

    def _get_obs(self, perspective):
        my_agent = self.ram if perspective == "ram" else self.hari
        enemy_agent = self.hari if perspective == "ram" else self.ram

        m_pos, _ = p.getBasePositionAndOrientation(my_agent, physicsClientId=self.client)
        m_vel, _ = p.getBaseVelocity(my_agent, physicsClientId=self.client)
        e_pos, _ = p.getBasePositionAndOrientation(enemy_agent, physicsClientId=self.client)

        lidar = self._get_lidar(my_agent)

        return np.concatenate([
            [m_pos[0], m_pos[1], m_vel[0], m_vel[1], e_pos[0], e_pos[1]],
            lidar
        ]).astype(np.float32)
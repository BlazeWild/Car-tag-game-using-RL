import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import math
from .arena_manager import ArenaManager
from .reward_logic import RewardManager
from .car_utils import spawn_car, drive_car

class ChaseEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.client = None
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-100, high=100, shape=(8,), dtype=np.float32)
        
        self.reward_mgr = RewardManager()
        self.tex_path = os.path.join(os.path.dirname(__file__), "../assets/texture.jpg")
        self.score_id = None

    def _get_random_spawn(self):
        # Returns a random X, Y, and a random facing angle (Yaw)
        x = np.random.uniform(-4, 4)
        y = np.random.uniform(-4, 4)
        yaw = np.random.uniform(0, 2 * np.pi)
        return [x, y, 0.1], [0, 0, yaw]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.client is None:
            self.client = p.connect(p.GUI if self.render_mode == 'human' else p.DIRECT)
        
        p.resetSimulation(self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        
        self.arena = ArenaManager(self.client, self.tex_path)
        self.plane = self.arena.build_world()
        self.reward_mgr.reset()
        self.score_id = None

        # Fixed Roles, Random Spawns
        self.chaser_name, self.runner_name = "Ram", "Hari"
        
        # Ensure they don't spawn on top of each other
        c_pos, c_ori = self._get_random_spawn()
        r_pos, r_ori = self._get_random_spawn()
        while math.hypot(c_pos[0]-r_pos[0], c_pos[1]-r_pos[1]) < 3.0:
            r_pos, r_ori = self._get_random_spawn()

        self.chaser = spawn_car(self.client, c_pos, c_ori, [1, 0, 0, 1])  # Ram is Solid RED
        self.runner = spawn_car(self.client, r_pos, r_ori, [0, 0, 1, 1])  # Hari is Solid BLUE

        if self.render_mode == 'human':
            p.addUserDebugText(f"RAM [CHASER]", [0, 0, 0.4], textColorRGB=[1, 0, 0], parentObjectUniqueId=self.chaser, physicsClientId=self.client)
            p.addUserDebugText(f"HARI [RUNNER]", [0, 0, 0.4], textColorRGB=[0, 0, 1], parentObjectUniqueId=self.runner, physicsClientId=self.client)

        return self._get_obs(), {}

    def step(self, action):
        # AI Drives Ram
        drive_car(self.client, self.chaser, action)
        
        # Script Drives Hari (Evading)
        obs = self._get_obs()
        dx, dy = obs[6] - obs[0], obs[7] - obs[1]
        runner_action = [0.2 if dx < 0 else -0.2, 0.8] # Hari drives fast to escape
        drive_car(self.client, self.runner, runner_action)

        p.stepSimulation(self.client)
        
        # Collision Detection Logic
        contacts = p.getContactPoints(bodyA=self.chaser)
        hit_wall = any(c[2] in self.arena.walls for c in contacts)
        hit_box = any(c[2] in self.arena.obstacles for c in contacts)

        # Get Reward
        reward, done, msg = self.reward_mgr.calculate(obs[0:2], obs[6:8], 1/240.0, hit_wall, hit_box)
        
        if self.render_mode == 'human':
            self._update_hud(msg if done else "")

        return obs, reward, done, False, {}

    def _update_hud(self, extra_msg=""):
        time_left = self.reward_mgr.time_left
        hud_text = f"Time Left: {time_left:.1f}s\nChaser: RAM (Red)\nRunner: HARI (Blue)\n{extra_msg}"
        if self.score_id is None:
            self.score_id = p.addUserDebugText(hud_text, [-4, 4, 2.5], textColorRGB=[1, 1, 0], textSize=1.5, physicsClientId=self.client)
        else:
            self.score_id = p.addUserDebugText(hud_text, [-4, 4, 2.5], textColorRGB=[1, 1, 0], textSize=1.5, replaceItemUniqueId=self.score_id, physicsClientId=self.client)

    def _get_obs(self):
        c_pos, c_quat = p.getBasePositionAndOrientation(self.chaser)
        c_vel, _ = p.getBaseVelocity(self.chaser)
        r_pos, _ = p.getBasePositionAndOrientation(self.runner)
        _, _, yaw = p.getEulerFromQuaternion(c_quat)
        
        return np.array([
            c_pos[0], c_pos[1], c_vel[0], c_vel[1], 
            np.cos(yaw), np.sin(yaw), r_pos[0], r_pos[1]
        ], dtype=np.float32)
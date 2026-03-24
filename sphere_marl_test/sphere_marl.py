import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import math
import time

from .arena_manager import ArenaManager
from .marl_reward import MarlRewardManager
# IMPORT THE NEW UTILS
from .car_utils import spawn_agent, move_agent 

class SphereMarlEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.client = None
        
        # Actions: [Force_X, Force_Y]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # Obs: [Self_X, Self_Y, Self_VX, Self_VY, Enemy_X, Enemy_Y] (Dropped to 6!)
        self.observation_space = spaces.Box(low=-100, high=100, shape=(24,), dtype=np.float32)
        
        self.reward_mgr = MarlRewardManager()
        self.tex_path = os.path.join(os.path.dirname(__file__), "../assets/texture.jpg")
        
        self.ram_wins = 0
        self.hari_wins = 0
        self.learning_agent = "ram" 
        self.opponent_model = None

    def _get_random_spawn(self):
        return [np.random.uniform(-4, 4), np.random.uniform(-4, 4), 0.5] # Spawns slightly higher so spheres drop in

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.client is None:
            self.client = p.connect(p.GUI if self.render_mode == 'human' else p.DIRECT)
        
        p.resetSimulation(self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        
        self.arena = ArenaManager(self.client, self.tex_path)
        self.plane = self.arena.build_world(num_obstacles=0)
        self.reward_mgr.reset()

        # Spawn Ram (Red Sphere) and Hari (Blue Sphere)
        r_pos = self._get_random_spawn()
        h_pos = self._get_random_spawn()
        while math.hypot(r_pos[0]-h_pos[0], r_pos[1]-h_pos[1]) < 3.0:
            h_pos = self._get_random_spawn()

        self.ram = spawn_agent(self.client, r_pos, [1, 0, 0, 1])
        self.hari = spawn_agent(self.client, h_pos, [0, 0, 1, 1])

        self.ram_score = 0
        self.hari_score = 0
        
        # UI
        self.timer_text_id = p.addUserDebugText("Time Left: 60.0s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, physicsClientId=self.client)
        self.ram_text_id = p.addUserDebugText("Ram Score: 0.00", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, physicsClientId=self.client)
        self.hari_text_id = p.addUserDebugText("Hari Score: 0.00", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, physicsClientId=self.client)
        self.win_text_id = p.addUserDebugText(f"Wins - Ram: {self.ram_wins} | Hari: {self.hari_wins}", [-1, 0, 4], textColorRGB=[1, 1, 0], textSize=2, physicsClientId=self.client)

        return self._get_obs(self.learning_agent), {}

    def step(self, action):
        if self.learning_agent == "ram":
            ram_action = action
            hari_action, _ = self.opponent_model.predict(self._get_obs("hari"), deterministic=False) if self.opponent_model else ([0, 0.0], None)
        else:
            hari_action = action
            ram_action, _ = self.opponent_model.predict(self._get_obs("ram"), deterministic=False) if self.opponent_model else ([0, 0.0], None)

        # Move the Spheres
        move_agent(self.client, self.ram, ram_action)
        move_agent(self.client, self.hari, hari_action)
        p.stepSimulation(self.client)
        
        if self.render_mode == 'human':
            if not hasattr(self, '_last_step_time'): self._last_step_time = time.time()
            elapsed = time.time() - self._last_step_time
            sleep_time = (1/240.0) - elapsed
            if sleep_time > 0: time.sleep(sleep_time)
            self._last_step_time = time.time()

        ram_hit = any(c[2] in self.arena.walls + self.arena.obstacles for c in p.getContactPoints(bodyA=self.ram))
        hari_hit = any(c[2] in self.arena.walls + self.arena.obstacles for c in p.getContactPoints(bodyA=self.hari))

        ram_pos = p.getBasePositionAndOrientation(self.ram)[0]
        hari_pos = p.getBasePositionAndOrientation(self.hari)[0]
        ram_reward, hari_reward, is_done, msg = self.reward_mgr.calculate(ram_pos, hari_pos, 1/240.0, ram_hit, hari_hit)

        self.ram_score += ram_reward
        self.hari_score += hari_reward
        
        time_left = getattr(self.reward_mgr, 'time_left', 0.0)
        p.addUserDebugText(f"Time Left: {time_left:.1f}s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, replaceItemUniqueId=self.timer_text_id, physicsClientId=self.client)
        p.addUserDebugText(f"Ram Score: {self.ram_score:.2f}", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, replaceItemUniqueId=self.ram_text_id, physicsClientId=self.client)
        p.addUserDebugText(f"Hari Score: {self.hari_score:.2f}", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, replaceItemUniqueId=self.hari_text_id, physicsClientId=self.client)

        if is_done:
            if msg == "CATCH":
                self.ram_wins += 1
                winner = "RAM (Chaser)"
            else:
                self.hari_wins += 1
                winner = "HARI (Runner)"
            print(f"\n[Episode Over] {winner} WON | Total Wins -> Ram: {self.ram_wins}, Hari: {self.hari_wins}")

        if self.learning_agent == "ram":
            return self._get_obs("ram"), ram_reward, is_done, False, {}
        else:
            return self._get_obs("hari"), hari_reward, is_done, False, {}

    def _get_lidar(self, agent_id):
        pos, _ = p.getBasePositionAndOrientation(agent_id)
        num_rays = 18
        ray_length = 10.0 # How far the sphere can "see"
        ray_from = []
        ray_to = []
        
        for i in range(num_rays):
            angle = (2.0 * math.pi * i) / num_rays
            ray_from.append([pos[0], pos[1], pos[2]])
            ray_to.append([
                pos[0] + ray_length * math.cos(angle),
                pos[1] + ray_length * math.sin(angle),
                pos[2]
            ])
            
        results = p.rayTestBatch(ray_from, ray_to, physicsClientId=self.client)
        
        # Convert results to hit distances (0.0 to 1.0)
        # 1.0 means nothing hit, 0.0 means touching a wall/box
        distances = [res[2] for res in results] 
        return np.array(distances, dtype=np.float32)

    def _get_obs(self, perspective):
        my_agent = self.ram if perspective == "ram" else self.hari
        enemy_agent = self.hari if perspective == "ram" else self.ram

        m_pos, _ = p.getBasePositionAndOrientation(my_agent)
        m_vel, _ = p.getBaseVelocity(my_agent)
        e_pos, _ = p.getBasePositionAndOrientation(enemy_agent)
        
        # Get the 8 LIDAR readings
        lidar_data = self._get_lidar(my_agent)
        
        # Combine everything: 6 basic + 8 LIDAR = 14 inputs
        return np.concatenate([
            [m_pos[0], m_pos[1], m_vel[0], m_vel[1], e_pos[0], e_pos[1]],
            lidar_data
        ]).astype(np.float32)
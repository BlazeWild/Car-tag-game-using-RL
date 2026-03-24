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
from .car_utils import spawn_car, drive_car

class ChaseMarlEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.client = None
        
        # Action/Obs spaces for whoever is currently learning
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-100, high=100, shape=(8,), dtype=np.float32)
        
        self.reward_mgr = MarlRewardManager()
        self.tex_path = os.path.join(os.path.dirname(__file__), "../assets/texture.jpg")
        
        # Win Counters
        self.ram_wins = 0
        self.hari_wins = 0
        
        # MARL Control Variables
        self.learning_agent = "ram" # Switched dynamically in train_marl.py
        self.opponent_model = None  # Holds the SB3 model of the opponent

    def _get_random_spawn(self):
        return [np.random.uniform(-4, 4), np.random.uniform(-4, 4), 0.1], [0, 0, np.random.uniform(0, 2*math.pi)]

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

        # Spawn Ram (Red) and Hari (Blue) apart from each other
        r_pos, r_ori = self._get_random_spawn()
        h_pos, h_ori = self._get_random_spawn()
        while math.hypot(r_pos[0]-h_pos[0], r_pos[1]-h_pos[1]) < 3.0:
            h_pos, h_ori = self._get_random_spawn()

        self.ram = spawn_car(self.client, r_pos, r_ori, [1, 0, 0, 1])
        self.hari = spawn_car(self.client, h_pos, h_ori, [0, 0, 1, 1])

        self.ram_score = 0
        self.hari_score = 0
        
        # Initial UI Texts
        self.timer_text_id = p.addUserDebugText("Time Left: 60.0s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, physicsClientId=self.client)
        self.ram_text_id = p.addUserDebugText("Ram (Chaser) Score: 0.00", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, physicsClientId=self.client)
        self.hari_text_id = p.addUserDebugText("Hari (Runner) Score: 0.00", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, physicsClientId=self.client)
        self.win_text_id = p.addUserDebugText(f"Wins - Ram: {self.ram_wins} | Hari: {self.hari_wins}", [-1, 0, 4], textColorRGB=[1, 1, 0], textSize=2, physicsClientId=self.client)

        return self._get_obs(self.learning_agent), {}

    def step(self, action):
        # 1. Determine who is who
        if self.learning_agent == "ram":
            ram_action = action
            # Query Hari's model for his move, or sit still if he has no brain yet
            hari_action, _ = self.opponent_model.predict(self._get_obs("hari"), deterministic=False) if self.opponent_model else ([0, 0.0], None)
        else:
            hari_action = action
            # Query Ram's model for his move
            ram_action, _ = self.opponent_model.predict(self._get_obs("ram"), deterministic=False) if self.opponent_model else ([0, 0.0], None)

        # 2. Drive Both Cars
        drive_car(self.client, self.ram, ram_action)
        drive_car(self.client, self.hari, hari_action)
        p.stepSimulation(self.client)
        
        # Sync the simulation to true 1:1 real-time if human render mode is on
        if self.render_mode == 'human':
            if not hasattr(self, '_last_step_time'):
                self._last_step_time = time.time()
            
            # Calculate how much time passed during the AI/Pybullet computations
            elapsed = time.time() - self._last_step_time
            sleep_time = (1/240.0) - elapsed
            
            # Only sleep if the computation was faster than real-time
            if sleep_time > 0:
                time.sleep(sleep_time)
                
            self._last_step_time = time.time()

        # 3. Collision Check
        ram_hit = any(c[2] in self.arena.walls + self.arena.obstacles for c in p.getContactPoints(bodyA=self.ram))
        hari_hit = any(c[2] in self.arena.walls + self.arena.obstacles for c in p.getContactPoints(bodyA=self.hari))

        # 4. Get MARL Rewards
        ram_pos = p.getBasePositionAndOrientation(self.ram)[0]
        hari_pos = p.getBasePositionAndOrientation(self.hari)[0]
        ram_reward, hari_reward, is_done, msg = self.reward_mgr.calculate(ram_pos, hari_pos, 1/240.0, ram_hit, hari_hit)

        self.ram_score += ram_reward
        self.hari_score += hari_reward
        
        # Update UI text on screen
        time_left = getattr(self.reward_mgr, 'time_left', 0.0)
        p.addUserDebugText(f"Time Left: {time_left:.1f}s", [-1, 0, 7], textColorRGB=[1, 1, 1], textSize=2, replaceItemUniqueId=self.timer_text_id, physicsClientId=self.client)
        p.addUserDebugText(f"Ram (Chaser) Score: {self.ram_score:.2f}", [-1, 0, 6], textColorRGB=[1, 0, 0], textSize=2, replaceItemUniqueId=self.ram_text_id, physicsClientId=self.client)
        p.addUserDebugText(f"Hari (Runner) Score: {self.hari_score:.2f}", [-1, 0, 5], textColorRGB=[0, 0, 1], textSize=2, replaceItemUniqueId=self.hari_text_id, physicsClientId=self.client)

        if is_done:
            # Update wins
            if msg == "CATCH":
                self.ram_wins += 1
                winner = "RAM (Chaser)"
            else:
                self.hari_wins += 1
                winner = "HARI (Runner)"

            # Print to terminal directly so it acts as logs with the tqdm bar
            print(f"\n[Episode Over] {winner} WON | Rewards -> Ram: {self.ram_score:.2f}, Hari: {self.hari_score:.2f} | Total Wins -> Ram: {self.ram_wins}, Hari: {self.hari_wins}")

        # 5. Return the perspective of the LEARNING agent
        if self.learning_agent == "ram":
            return self._get_obs("ram"), ram_reward, is_done, False, {}
        else:
            return self._get_obs("hari"), hari_reward, is_done, False, {}

    def _get_obs(self, perspective):
        my_car = self.ram if perspective == "ram" else self.hari
        enemy_car = self.hari if perspective == "ram" else self.ram

        m_pos, m_quat = p.getBasePositionAndOrientation(my_car)
        m_vel, _ = p.getBaseVelocity(my_car)
        e_pos, _ = p.getBasePositionAndOrientation(enemy_car)
        _, _, yaw = p.getEulerFromQuaternion(m_quat)
        
        return np.array([m_pos[0], m_pos[1], m_vel[0], m_vel[1], np.cos(yaw), np.sin(yaw), e_pos[0], e_pos[1]], dtype=np.float32)
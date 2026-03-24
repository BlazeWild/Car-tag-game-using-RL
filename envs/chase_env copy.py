import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time

class ChaseEnv(gym.Env):
    def __init__(self, render_mode = None):
        super(ChaseEnv, self).__init__()
        self.render_mode = render_mode
        self.client = None

        #action space : steering, gas/brake
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2, ), dtype=np.float32)
        #obs space: [carX, carY, carVelX, carVelY]
        self.observation_space = spaces.Box(low=-100, high=100, shape=(4, ), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # open pybullet clien 
        if self.client is None:
            if self.render_mode == 'human':
                self.client = p.connect(p.GUI)
            else:
                self.client = p.connect(p.DIRECT)

        # clear world and setup physics
        p.resetSimulation(self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)

        # spawn ground and the car
        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.car = p.loadURDF("racecar/racecar.urdf", basePosition=[0, 0, 0.1], physicsClientId=self.client)
        
        # return dummy observations to satisfy the API
        obs = np.array([0, 0, 0, 0], dtype=np.float32)
        return obs, {}
    
    def step(self, action):
        # we aren't hooking up the motors yet. just advance the physics engine
        p.stepSimulation(physicsClientId=self.client)

        if self.render_mode == 'human':
            time.sleep(1./240.) # slow down the simulation to real time

        # return dummy data to satisfy the gym
        obs = np.array([0, 0, 0, 0], dtype=np.float32)
        return obs, 0.0, False, False, {}
    
    def close(self):
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None
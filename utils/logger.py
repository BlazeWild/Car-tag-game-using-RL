# logger.py
from stable_baselines3.common.callbacks import BaseCallback
from tqdm.auto import tqdm

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from tqdm.auto import tqdm

class TqdmCallback(BaseCallback):
    def __init__(self, total_timesteps):
        super().__init__()
        self.pbar = None
        self.total_timesteps = total_timesteps
        self.last_step = 0

    def _on_training_start(self):
        # Create the progress bar when training begins
        self.pbar = tqdm(total=self.total_timesteps, desc="RL Training")

    def _on_step(self) -> bool:
        # Update progress bar by 1 step
        self.pbar.update(self.num_timesteps - self.last_step)
        self.last_step = self.num_timesteps
        
        # Every 1000 steps, update the description with the reward if available
        if self.num_timesteps % 1000 == 0:
            rewards = self.model.ep_info_buffer
            if rewards:
                mean_reward = np.mean([r['r'] for r in rewards])
                self.pbar.set_postfix({"Mean Reward": f"{mean_reward:.2f}"})
        
        return True

    def _on_training_end(self):
        if self.pbar:
            self.pbar.close()
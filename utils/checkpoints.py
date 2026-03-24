import os
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

def get_checkpoint_callback(save_path="./models/", name_prefix="rl_model", save_freq=10000):
    """
    Saves the model every save_freq steps.
    """
    os.makedirs(save_path, exist_ok=True)
    
    # We use a standard checkpoint callback, but in train.py 
    # we manually save as 'latest_checkpoint.zip' for auto-resuming.
    return CheckpointCallback(
        save_freq=save_freq,
        save_path=save_path,
        name_prefix=name_prefix,
        save_replay_buffer=False,
    )
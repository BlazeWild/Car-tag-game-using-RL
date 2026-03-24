# train.py
import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
import envs  # Registers your 'ChaseEnv-v0'
from utils.checkpoints import get_checkpoint_callback
from utils.logger import TqdmCallback

# --- CONFIGURATION ---
ENV_ID = 'ChaseEnv-v0'
MODEL_DIR = "models"
LOG_DIR = "logs"
LATEST_MODEL_PATH = f"{MODEL_DIR}/latest_checkpoint.zip"
TOTAL_STEPS = 500_000  # Increased for better learning
SAVE_FREQ = 100_000

# 1. Prepare Folders
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# 2. Setup Environment
# Use render_mode=None for much faster training, change to "human" only for debugging
env = gym.make(ENV_ID, render_mode="human")# None for headless, "human" for GUI
# env = gym.make(ENV_ID, render_mode=None)# None for headless, "human" for GUI

# 3. Smart Loading Logic (Auto-Resume)
if os.path.exists(LATEST_MODEL_PATH):
    print(f"--- Found existing model at {LATEST_MODEL_PATH}. RESUMING TRAINING ---")
    try:
        # env=env is critical here to re-link the loaded brain to the physics engine
        model = PPO.load(LATEST_MODEL_PATH, env=env, tensorboard_log=LOG_DIR)
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("--- STARTING NEW TRAINING INSTEAD ---")
        model = PPO("MlpPolicy", env, verbose=0, tensorboard_log=LOG_DIR)
else:
    print("--- No model found. STARTING NEW TRAINING ---")
    model = PPO("MlpPolicy", env, verbose=0, tensorboard_log=LOG_DIR)

# 4. Setup Callbacks (Checkpoints + Progress Bar)
checkpoint_cb = get_checkpoint_callback(save_path=MODEL_DIR, save_freq=SAVE_FREQ)
tqdm_cb = TqdmCallback(TOTAL_STEPS)
callbacks = CallbackList([checkpoint_cb, tqdm_cb])

# 5. The Training Loop
try:
    print(f"Training for {TOTAL_STEPS} steps. Press Ctrl+C to stop and save.")
    # reset_num_timesteps=False is the key to resuming the graph in TensorBoard
    model.learn(
        total_timesteps=TOTAL_STEPS, 
        callback=callbacks, 
        reset_num_timesteps=False
    )
except KeyboardInterrupt:
    print("\n--- INTERRUPTED BY USER. SAVING PROGRESS... ---")
finally:
    # This block runs even if there is an error or interruption
    model.save(LATEST_MODEL_PATH)
    print(f"Latest model saved to {LATEST_MODEL_PATH}")
    env.close()

print("Process finished.")
import os
import gymnasium as gym
import sphere_marl_test
from stable_baselines3 import PPO
from sphere_marl_test.sphere_marl import SphereMarlEnv

# sphere_marl_test/__init__.py registers 'SphereMarlEnv-v0'
ENV_ID = 'SphereMarlEnv-v0'
MODEL_DIR = "models"
LOG_DIR = "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def load_or_create(model_name, env):
    path = f"{MODEL_DIR}/{model_name}.zip"
    if os.path.exists(path):
        print(f"Loading existing brain: {model_name}")
        return PPO.load(path, env=env)
    print(f"Creating new brain: {model_name}")
    return PPO("MlpPolicy", env, verbose=0, tensorboard_log=LOG_DIR)

def train_marl():
    # Use headless for training! Change to "human" only to watch.
    # env = gym.make(ENV_ID, render_mode=None) 
    env = gym.make(ENV_ID, render_mode="human")
    # Load Both Brains
    model_ram = load_or_create("ram_master", env)
    model_hari = load_or_create("hari_master", env)

    # The Arms Race Loop
    rounds = 10 
    steps_per_round = 40_000 # Train each for 20k steps before swapping

    for i in range(1, rounds + 1):
        print(f"\n=== MARL ROUND {i}/{rounds} ===")
        
        # --- PHASE 1: TRAIN RAM ---
        print(">> Training RAM (Chaser) against frozen Hari...")
        env.unwrapped.learning_agent = "ram"
        env.unwrapped.opponent_model = model_hari # Hari fights back using his current brain!
        
        model_ram.set_env(env)
        model_ram.learn(total_timesteps=steps_per_round, reset_num_timesteps=False, tb_log_name="Ram_Chaser", progress_bar=True)
        model_ram.save(f"{MODEL_DIR}/ram_master")

        # --- PHASE 2: TRAIN HARI ---
        print(">> Training HARI (Runner) against frozen Ram...")
        env.unwrapped.learning_agent = "hari"
        env.unwrapped.opponent_model = model_ram # Ram hunts using his newly updated brain!
        
        model_hari.set_env(env)
        model_hari.learn(total_timesteps=steps_per_round, reset_num_timesteps=False, tb_log_name="Hari_Runner", progress_bar=True)
        model_hari.save(f"{MODEL_DIR}/hari_master")

    env.close()
    print("MARL Training Complete!")

if __name__ == "__main__":
    train_marl()
import gymnasium as gym
from stable_baselines3 import PPO
import envs
import time
import os

# --- CONFIGURATION ---
MODEL_PATH = "models/latest_checkpoint.zip"
ENV_ID = 'ChaseEnv-v0'

def run_test():
    # 1. Check if the model actually exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: No model found at {MODEL_PATH}. Train the AI first!")
        return

    print(f"Loading model: {MODEL_PATH}")
    
    # 2. Create environment with HUMAN rendering for the GUI
    # We use a 60-second limit as defined in your RewardManager
    env = gym.make(ENV_ID, render_mode="human")
    
    # 3. Load the trained brain and link it to the environment
    model = PPO.load(MODEL_PATH, env=env)

    print("--- GAME START ---")
    print("Press Ctrl+C in the terminal to exit.")

    try:
        while True:
            obs, info = env.reset()
            done = False
            
            while not done:
                # The AI looks at the 'Radar' (obs) and predicts the best steering/gas
                # deterministic=True makes the AI drive 'perfectly' (no random exploration)
                action, _states = model.predict(obs, deterministic=True)
                
                obs, reward, terminated, truncated, info = env.step(action)
                
                done = terminated or truncated
                
                # Small sleep if you want to make the movement smoother/slower for viewing
                # time.sleep(1/120) 

            print("Round Over! Restarting...")
            time.sleep(1.0) # Pause so you can see who won before the reset

    except KeyboardInterrupt:
        print("\nTest stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    run_test()
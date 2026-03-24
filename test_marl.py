import os
import time
import gymnasium as gym
from stable_baselines3 import PPO
import envs  # This registers your environment

def watch_showdown():
    print("--- WELCOME TO THE MARL SHOWDOWN ---")
    
    # 1. Load the Environment in GUI mode
    env = gym.make('ChaseMarlEnv-v0', render_mode="human")
    
    # 2. Check for the Master Brains
    ram_path = "models/ram_master.zip"
    hari_path = "models/hari_master.zip"
    
    if not os.path.exists(ram_path) or not os.path.exists(hari_path):
        print(f"ERROR: Missing models! Make sure {ram_path} and {hari_path} exist.")
        return

    print("Loading Master Brains...")
    model_ram = PPO.load(ram_path)
    model_hari = PPO.load(hari_path)
    
    # 3. Setup the MARL Testing Logic
    # We tell the environment to accept Ram's actions from our loop below,
    # and we plug Hari's brain directly into the environment's opponent slot.
    env.unwrapped.learning_agent = "ram"
    env.unwrapped.opponent_model = model_hari

    print("FIGHT! (Press Ctrl+C in terminal to stop)")

    # 4. The Infinite Game Loop
    obs, _ = env.reset()
    try:
        while True:
            # We ask Ram's brain for the best move
            # deterministic=True forces the AI to use its absolute best logic, no random guessing
            action, _ = model_ram.predict(obs, deterministic=True)
            
            # The environment executes Ram's move AND asks Hari's brain for his move automatically
            obs, reward, done, truncated, _ = env.step(action)
            
            # Sleep slightly to make it viewable (otherwise your RTX 4090 will make it a blur)
            time.sleep(1/120.0) 
            
            if done:
                time.sleep(1.5) # Pause to let you read the WINNER text on the HUD
                obs, _ = env.reset()
                
    except KeyboardInterrupt:
        print("\nShowdown stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    watch_showdown()
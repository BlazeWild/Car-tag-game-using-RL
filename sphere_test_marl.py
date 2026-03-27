import os
import time
import gymnasium as gym
from stable_baselines3 import PPO
import sphere_marl_test

def watch_showdown():
    print("--- SPHERE MARL SHOWDOWN ---")
    env = gym.make('SphereMarlEnv-v0', render_mode="human")

    ram_path = "sphere_marl_test/models/ram_master.zip"
    hari_path = "sphere_marl_test/models/hari_master.zip"

    if not os.path.exists(ram_path) or not os.path.exists(hari_path):
        print(f"ERROR: Missing models! Make sure {ram_path} and {hari_path} exist.")
        return

    print("Loading Master Brains...")
    model_ram = PPO.load(ram_path)
    model_hari = PPO.load(hari_path)

    env.unwrapped.learning_agent = "ram"
    env.unwrapped.opponent_model = model_hari

    print("FIGHT! (Press Ctrl+C in terminal to stop)")

    obs, _ = env.reset()
    try:
        while True:
            action, _ = model_ram.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)

            if done:
                time.sleep(1.5)
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\nShowdown stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    watch_showdown()

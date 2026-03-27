"""Quick sanity test: verify environment resets/steps without errors."""
import gymnasium as gym
import numpy as np
import envs  # Registers ChaseMarlEnv-v0

ENV_ID = 'ChaseMarlEnv-v0'

print("Initializing Environment (headless)...")
env = gym.make(ENV_ID, render_mode=None)

obs, info = env.reset()
print(f"Observation shape: {obs.shape}  (expected: (42,))")
print(f"Action space shape: {env.action_space.shape}  (expected: (3,))")
print(f"First obs: ego=[{obs[0]:.2f}, {obs[1]:.2f}] vel=[{obs[2]:.2f}, {obs[3]:.2f}] yaw=[cos={obs[4]:.2f}, sin={obs[5]:.2f}]")
print(f"LIDAR (first 6 of 36): {obs[6:12]}")

print("\nRunning 500 random steps...")
total_reward = 0
for step in range(500):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    total_reward += reward

    if step % 100 == 0:
        lidar_min = obs[6:].min()
        lidar_mean = obs[6:].mean()
        print(f"  Step {step:4d} | Reward: {reward:+.3f} | LIDAR min: {lidar_min:.2f} mean: {lidar_mean:.2f}")

    if done:
        print(f"  Episode ended at step {step}. Resetting...")
        obs, info = env.reset()

print(f"\nTotal reward over 500 steps: {total_reward:.2f}")
env.close()
print("Environment sanity test PASSED!")
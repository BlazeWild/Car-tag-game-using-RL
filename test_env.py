import gymnasium as gym
import envs

print("Initializing Environment...")
env = gym.make('ChaseEnv-v0', render_mode="human")
obs, info = env.reset()

print("World spawned! Running physics infinitely. Press Ctrl+C in terminal to quit.")
try:
    while True:
        action = env.action_space.sample() 
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Print the observation array rounded to 2 decimal places for readability
        print(f"X: {obs[0]:.2f} | Y: {obs[1]:.2f} | VelX: {obs[2]:.2f} | VelY: {obs[3]:.2f}")
        
except KeyboardInterrupt:
    print("Stopping simulation...")

env.close()
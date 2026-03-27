import os
import gymnasium as gym
import sphere_marl_test
from stable_baselines3 import PPO

ENV_ID = 'SphereMarlEnv-v0'
MODEL_DIR = "sphere_marl_test/models"
LOG_DIR = "sphere_marl_test/logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def load_or_create(model_name, env):
    path = f"{MODEL_DIR}/{model_name}.zip"
    if os.path.exists(path):
        print(f"  Loading existing brain: {model_name}")
        return PPO.load(path, env=env, tensorboard_log=LOG_DIR)
    print(f"  Creating new brain: {model_name}")
    return PPO(
        "MlpPolicy",
        env,
        verbose=0,
        tensorboard_log=LOG_DIR,
        learning_rate=3e-4,
        n_steps=4096,
        batch_size=256,
        n_epochs=10,
        gamma=0.995,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
    )

def train_marl():
    # Headless for speed (~600 it/s). Change to "human" to watch it train slowly.
    env = gym.make(ENV_ID, render_mode=None)

    model_ram = load_or_create("ram_master", env)
    model_hari = load_or_create("hari_master", env)

    curriculum = [
        (3, 100_000),   # Phase 1: basics
        (7, 150_000),   # Phase 2: refine
        (10, 200_000),  # Phase 3: polish
    ]

    total_rounds = 10
    current_round = 1

    for phase_end, steps in curriculum:
        while current_round <= phase_end:
            phase_num = 1 if phase_end == 3 else (2 if phase_end == 7 else 3)
            print(f"\n{'='*60}")
            print(f"  MARL ROUND {current_round}/{total_rounds} | Phase {phase_num} | {steps:,} steps/agent")
            print(f"{'='*60}")

            print(f"\n>> Training RAM (Chaser) against frozen Hari...")
            env.unwrapped.learning_agent = "ram"
            env.unwrapped.opponent_model = model_hari

            model_ram.set_env(env)
            model_ram.learn(total_timesteps=steps, reset_num_timesteps=False, tb_log_name="Ram_Chaser", progress_bar=True)
            model_ram.save(f"{MODEL_DIR}/ram_master")
            print(f"  Ram brain saved. Wins -> Ram: {env.unwrapped.ram_wins}, Hari: {env.unwrapped.hari_wins}")

            print(f"\n>> Training HARI (Runner) against frozen Ram...")
            env.unwrapped.learning_agent = "hari"
            env.unwrapped.opponent_model = model_ram

            model_hari.set_env(env)
            model_hari.learn(total_timesteps=steps, reset_num_timesteps=False, tb_log_name="Hari_Runner", progress_bar=True)
            model_hari.save(f"{MODEL_DIR}/hari_master")
            print(f"  Hari brain saved. Wins -> Ram: {env.unwrapped.ram_wins}, Hari: {env.unwrapped.hari_wins}")

            current_round += 1

    env.close()

if __name__ == "__main__":
    train_marl()
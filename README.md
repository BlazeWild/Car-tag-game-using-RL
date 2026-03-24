# Car Tag Game using Multi-Agent Reinforcement Learning (MARL)

This repository contains a multi-agent reinforcement learning environment for a car-tag game, implemented using PyBullet for physics and PettingZoo/PyTorch for training.

## Project Structure

- `sphere_train_marl.py`: Main training script for the MARL environment.
- `train_marl.py`: Alternative training script.
- `test_env.py`: Script to test the environment.
- `sphere_marl_test/`: Sub-module with environment logic (arena manager, reward functions, etc.).
- `envs/`: Custom environment definitions.
- `utils/`: Utility functions for car physics and logging.
- `requirements.txt`: Project dependencies.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run training:
   ```bash
   python sphere_train_marl.py
   ```

3. Run testing:
   ```bash
   python test_env.py
   ```

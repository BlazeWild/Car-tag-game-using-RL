import math

class RewardManager:
    def __init__(self):
        self.max_time = 60.0
        self.time_left = self.max_time

    def reset(self):
        self.time_left = self.max_time

    def calculate(self, chaser_pos, runner_pos, dt, hit_wall, hit_box):
        self.time_left -= dt
        dist = math.hypot(chaser_pos[0] - runner_pos[0], chaser_pos[1] - runner_pos[1])
        
        terminated = False
        reward = -dist * 0.05 # Base penalty to encourage speed

        if dist < 1.0: # Catch!
            reward += 150.0
            terminated = True
            result = "CATCH"
        elif self.time_left <= 0: # Timeout
            reward -= 100.0
            terminated = True
            result = "ESCAPE"
        else:
            result = "CONTINUE"

        # THE SECRET TO REVERSING: Continuous pain without ending the game
        if hit_wall or hit_box:
            reward -= 2.0  # Hurts every frame it stays stuck against a wall

        return reward, terminated, result
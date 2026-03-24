import math

class MarlRewardManager:
    def __init__(self):
        self.max_time = 60.0
        self.time_left = self.max_time

    def reset(self):
        self.time_left = self.max_time

    def calculate(self, ram_pos, hari_pos, dt, ram_hit, hari_hit):
        self.time_left -= dt
        dist = math.hypot(ram_pos[0] - hari_pos[0], ram_pos[1] - hari_pos[1])
        
        is_done = False
        
        # Base Reward: Small breadcrumbs so they still care about distance
        ram_reward = -dist * 0.02
        hari_reward = dist * 0.02

        if dist < 1.0: # Ram Catches Hari
            ram_reward += 2000.0   # MASSIVE spike so Ram knows this is the ultimate goal
            hari_reward -= 2000.0  # Massive penalty for getting caught
            is_done = True
            msg = "CATCH"
        elif self.time_left <= 0: # Hari Survives
            ram_reward -= 1000.0   # Big failure for Ram
            hari_reward += 2000.0  # Ultimate goal for Hari
            is_done = True
            msg = "ESCAPE"
        else:
            msg = "CONTINUE"

        # Nerfed Wall Penalty: -0.1 per frame instead of -2.0
        # Now, 1 second of grinding is only -24 points, not -480 points.
        if ram_hit: ram_reward -= 0.1
        if hari_hit: hari_reward -= 0.1

        return ram_reward, hari_reward, is_done, msg
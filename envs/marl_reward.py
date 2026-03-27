import math
import numpy as np


class MarlRewardManager:
    def __init__(self):
        self.max_time = 30.0
        self.time_left = self.max_time
        self.prev_dist = None

    def reset(self):
        self.time_left = self.max_time
        self.prev_dist = None

    def calculate(self, ram_pos, hari_pos, ram_vel, hari_vel, dt, ram_hit, hari_hit):
        """
        Reward design tuned for cars (non-holonomic = harder to catch than spheres):
        - Bigger catch radius (1.5 for cars vs 0.85 for spheres)
        - Strong terminal catch reward (+100) to make catching worth pursuing
        - Heavy timeout punishment for Ram (-100) to force pursuit
        - Strong per-step distance shaping for Ram
        - Wall penalty strong enough to learn avoidance
        """
        self.time_left -= dt
        dist = math.hypot(ram_pos[0] - hari_pos[0], ram_pos[1] - hari_pos[1])

        # --- Per-step distance shaping ---
        ram_reward = -dist * 0.15     # Ram strongly wants to be closer
        hari_reward = dist * 0.05     # Hari mildly wants to be farther

        # --- Closing speed bonus ---
        if self.prev_dist is not None:
            delta_dist = self.prev_dist - dist  # Positive = Ram closing in
            if delta_dist > 0:
                ram_reward += 3.0     # Big bonus for actively pursuing
                hari_reward -= 0.5
            elif delta_dist < -0.001:
                hari_reward += 1.0    # Hari escaping
                ram_reward -= 0.5     # Ram failing to pursue
        self.prev_dist = dist

        # --- Speed bonus ---
        ram_speed = math.hypot(ram_vel[0], ram_vel[1])
        hari_speed = math.hypot(hari_vel[0], hari_vel[1])
        ram_reward += 0.05 * ram_speed
        hari_reward += 0.05 * hari_speed

        # --- Alive bonus for runner ---
        hari_reward += 0.02

        # --- Terminal conditions ---
        is_done = False
        msg = "CONTINUE"

        if dist < 1.5:  # CATCH — bigger radius because cars are bigger than spheres
            ram_reward += 100.0
            hari_reward -= 100.0
            is_done = True
            msg = "CATCH"
        elif self.time_left <= 0:  # TIMEOUT — Hari survives
            ram_reward -= 100.0   # Heavy punishment so Ram MUST learn to catch
            hari_reward += 100.0
            is_done = True
            msg = "ESCAPE"

        # --- Wall collision penalty ---
        if ram_hit:
            ram_reward -= 2.0
        if hari_hit:
            hari_reward -= 2.0

        return ram_reward, hari_reward, is_done, msg
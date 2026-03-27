import time


class PIDController:
    def __init__(self, kp, ki, kd, setpoint=0.0, output_limits=(None, None)):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.output_limits = output_limits

        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def reset(self):
        """Reset internal state (useful when target is lost)."""
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def compute(self, measurement):
        current_time = time.time()
        dt = current_time - self.last_time
        if dt <= 0.0:
            dt = 1e-16

        error = self.setpoint - measurement

        self.integral += error * dt
        # Anti-windup: clamp integral
        if self.output_limits[0] is not None and self.output_limits[1] is not None:
            self.integral = max(self.output_limits[0] / max(self.kp, 0.01),
                                min(self.output_limits[1] / max(self.kp, 0.01), self.integral))

        derivative = (error - self.prev_error) / dt

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        # Apply output limits
        min_out, max_out = self.output_limits
        if min_out is not None and output < min_out:
            output = min_out
        elif max_out is not None and output > max_out:
            output = max_out

        self.prev_error = error
        self.last_time = current_time

        return output

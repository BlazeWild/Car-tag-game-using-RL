import cv2
import time
import math
import numpy as np

from environment import ObjectFollowerEnv
from controller import PIDController
from vision_module import VisionModule


def main():
    print("Initializing Environment...")
    env = ObjectFollowerEnv(render_mode="human")
    env.reset()

    print("Initializing Vision Module...")
    vision = VisionModule(use_yolo=False)

    print("Initializing PID Controllers...")

    # ─── Steering PID ───
    # Uses camera detection: tries to keep the ball at x_center = 0.5 (center of frame).
    # If ball is to the RIGHT (x_c > 0.5), error = 0.5 - x_c = negative → steer right (negative).
    # Kp positive works correctly for this sign convention.
    steering_pid = PIDController(kp=4.0, ki=0.1, kd=1.0, setpoint=0.5, output_limits=(-1.0, 1.0))

    # ─── Distance PID ───
    # Uses LASER distance. Setpoint = 8.0 (target distance in meters, midpoint of 6-10 range).
    # Negate output: too far → drive forward, too close → reverse.
    distance_pid = PIDController(kp=0.5, ki=0.02, kd=0.2, setpoint=8.0, output_limits=(-1.0, 1.0))

    # ─── Angle PID (backup steering from laser when vision loses track) ───
    # Uses the angle_to_target from environment. Setpoint = 0 (straight ahead).
    angle_pid = PIDController(kp=1.5, ki=0.0, kd=0.3, setpoint=0.0, output_limits=(-0.7, 0.7))

    cv2.namedWindow("FPV View", cv2.WINDOW_NORMAL)

    action = [0.0, 0.0]
    frames_lost = 0  # count how many frames we've lost the target

    print("Starting Main Loop...")
    print("Controls: Press 'q' to quit")
    print("Car will follow the green ball, maintaining 6-10m distance")

    try:
        while True:
            # 1. Step the environment
            true_dist = env.step(action)

            # 2. Camera observation
            rgb, depth = env.get_camera_image()

            # 3. Laser distance sensing
            laser_dist, laser_angle_offset = env.get_laser_distance_to_target()
            angle_to_target = env.get_angle_to_target()

            # 4. Vision detection
            bbox, bgr_image = vision.detect(rgb)

            # ─── Decide steering and throttle ───
            steer = 0.0
            throttle = 0.0

            if bbox is not None:
                x_c, y_c, w, h = bbox
                frames_lost = 0

                # Draw bounding box
                img_h, img_w, _ = bgr_image.shape
                start_point = (int((x_c - w / 2) * img_w), int((y_c - h / 2) * img_h))
                end_point = (int((x_c + w / 2) * img_w), int((y_c + h / 2) * img_h))
                cv2.rectangle(bgr_image, start_point, end_point, (0, 0, 255), 2)
                cv2.circle(bgr_image, (int(x_c * img_w), int(y_c * img_h)), 5, (255, 0, 0), -1)

                # ── STEERING: use camera detection to center the ball ──
                steer = steering_pid.compute(x_c)

                # ── THROTTLE: use laser distance to maintain 6-10m range ──
                if laser_dist > 0:
                    throttle = -distance_pid.compute(laser_dist)
                else:
                    estimated_dist = 3.0 / max(h, 0.01)
                    estimated_dist = min(estimated_dist, 40.0)
                    throttle = -distance_pid.compute(estimated_dist)

                # Status text
                dist_str = f"Laser: {laser_dist:.1f}m" if laser_dist > 0 else f"True: {true_dist:.1f}m"
                cv2.putText(bgr_image, f"TRACKING | {dist_str}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            elif laser_dist > 0:
                # ── LASER FEEDBACK: Camera doesn't see it, but Laser does ──
                frames_lost = 0
                # Turn hard towards the laser hit
                steer = 1.0 if laser_angle_offset > 0 else -1.0
                
                # Calculate desired throttle to maintain distance
                throttle = -distance_pid.compute(laser_dist)
                
                # If we are not facing the ball, ensure we only drive FORWARD to turn around.
                # Driving backwards when the ball is behind would mean chasing it with the rear.
                if abs(laser_angle_offset) > math.radians(30):
                    if throttle < 0.3:
                        throttle = 0.3  # Minimum forward speed to allow steering to swing the front around
                
                cv2.putText(bgr_image, f"LASER RE-ORIENT | Dist: {laser_dist:.1f}m", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            else:
                # Vision and Laser both lost the target
                frames_lost += 1

                if frames_lost < 30:
                    # Point towards last known ground truth position (from env)
                    steer = 1.0 if angle_to_target > 0 else -1.0
                    throttle = 0.5 # Needs throttle to actually turn!
                    cv2.putText(bgr_image, "SEARCHING - POINTING", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                else:
                    # Fast spin to find it
                    steer = 1.0 if angle_to_target > 0 else -1.0
                    throttle = 0.6 # Drive in a circle to find it
                    cv2.putText(bgr_image, "LOST - FAST SPINNING", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    steering_pid.reset()
                    distance_pid.reset()

            # Clamp action
            steer = np.clip(steer, -1.0, 1.0)
            throttle = np.clip(throttle, -1.0, 1.0)

            action = [float(steer), float(throttle)]

            # Draw distance info bar at bottom
            cv2.putText(bgr_image, f"True dist: {true_dist:.1f}m | Target: 6-10m", (10, bgr_image.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Display
            cv2.imshow("FPV View", bgr_image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

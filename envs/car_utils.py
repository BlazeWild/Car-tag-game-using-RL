import pybullet as p 
import numpy as np 

def spawn_car(client_id, position, orientation_euler, color_rgba):
    # Convert angle to quaternion for PyBullet
    quat = p.getQuaternionFromEuler(orientation_euler)
    car_id = p.loadURDF("racecar/racecar.urdf", basePosition=position, baseOrientation=quat, physicsClientId=client_id)
    
    # Unlock front wheels
    for wheel in [5, 7]:
        p.setJointMotorControl2(car_id, wheel, p.VELOCITY_CONTROL, targetVelocity=0, force=0, physicsClientId=client_id)
    
    # Paint the ENTIRE car (base link is -1, plus all other joints)
    num_joints = p.getNumJoints(car_id, physicsClientId=client_id)
    for j in range(-1, num_joints):
        p.changeVisualShape(car_id, j, rgbaColor=color_rgba, physicsClientId=client_id)
        
    return car_id

def drive_car(client_id, car_id, action):
    # action[0]: steering (-1 to 1), action[1]: throttle (-1 to 1)
    steering_angle = action[0] * (30 * np.pi / 180)
    
    # SPEED BOOST (Reduced by 50%): Forward max is 25, Reverse max is 20
    speed_mult = 20.0 if action[1] >= 0 else 15.0
    velocity = action[1] * speed_mult 
    
    # MASSIVE FORCE INCREASE: So the car can physically push backward away from walls
    motor_force = 10.0 
    
    for steer_joint in [4, 6]:
        p.setJointMotorControl2(car_id, steer_joint, p.POSITION_CONTROL, 
                                targetPosition=steering_angle, force=20.0, physicsClientId=client_id)
    
    for drive_joint in [2, 3]:
        p.setJointMotorControl2(car_id, drive_joint, p.VELOCITY_CONTROL, 
                                targetVelocity=velocity, force=motor_force, physicsClientId=client_id)
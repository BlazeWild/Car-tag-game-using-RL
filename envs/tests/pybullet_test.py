import pybullet as p 
import pybullet_data 
import time 

# connect physics engine gui 
physicsClient = p.connect(p.GUI)

# add pybullet path 
p.setAdditionalSearchPath(pybullet_data.getDataPath()) 

# apply gravity
p.setGravity(0, 0, -9.81) 

# load flat ground plane and the racecar
planeId = p.loadURDF("plane.urdf")
startPos = [0, 0, 0.1] #slightly above the ground to avoid collision at the start
startOrientation = p.getQuaternionFromEuler([0, 0, 0])
carId = p.loadURDF("racecar/racecar.urdf", startPos, startOrientation)

# step the simulation forward to see the cardrop 
while True:
    p.stepSimulation()
    time.sleep(1./240.)

# disconnect from the physics engine
# p.disconnect()
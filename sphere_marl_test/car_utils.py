import pybullet as p 

def spawn_agent(client_id, position, color_rgba):
    radius = 0.4 # About the size of the old car
    
    col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color_rgba)
    
    # Mass is 1.0 kg so our forces can push it easily
    sphere_id = p.createMultiBody(baseMass=1.0, 
                                  baseCollisionShapeIndex=col_id, 
                                  baseVisualShapeIndex=vis_id, 
                                  basePosition=position, 
                                  physicsClientId=client_id)
    
    # ADD FRICTION & DAMPING: This acts like brakes when the AI stops pushing
    p.changeDynamics(sphere_id, -1, 
                     linearDamping=3.0,  # Air resistance / braking
                     angularDamping=3.0, 
                     lateralFriction=1.0, # Ground friction
                     physicsClientId=client_id)
        
    return sphere_id

def move_agent(client_id, agent_id, action):
    # action[0] = Force X (Left/Right)
    # action[1] = Force Y (Up/Down)
    max_force = 100.0 # High force for fast, snappy movement
    
    fx = action[0] * max_force
    fy = action[1] * max_force
    
    # Apply the force directly to the center of the sphere
    p.applyExternalForce(objectUniqueId=agent_id, 
                         linkIndex=-1, 
                         forceObj=[fx, fy, 0], 
                         posObj=[0, 0, 0], 
                         flags=p.WORLD_FRAME,
                         physicsClientId=client_id)
SYSTEM_PROMPT = "You write correct, concise Python robotics policies."

CONTRACT = """Write a Python function solve(ctx) and return only code. The scene already exists, and the runtime records video and evaluates the result.
Coordinates are world XYZ in metres, with Z pointing up. Infer targets from the instruction and scene observations. Do not read task files, reference code or evaluator data, and do not teleport objects.
ctx.observe() returns a list of dictionaries, without target labels or matches. Each entity has keys 'body_id' (int), 'position' (world XYZ list), and 'shapes' (list of dictionaries). Each shape has keys 'type' ('box', 'cylinder', or 'other') and 'color' (RGBA list). Use entity['position'], entity['shapes'], shape['type'], and shape['color']; dictionary entries are not object attributes. An entity may have multiple shapes or no shapes.
ctx.bodies maps object names to body IDs. ctx.sim.client is the PyBullet physicsClientId; pass it to world-specific PyBullet calls. ctx.sim.time_step is the physics timestep in seconds. ctx.step(n) advances physics and records video. Keep all loops bounded.
"""

REPAIR_PROMPT = "Correct the policy using this execution feedback. Return the entire Python file.\n"

NEW_OBJECTIVES = {
    'push': 'Pick up the dark paddle already on the table, use contact with it to push the red block onto the green marker without lifting or grasping the block, then put the paddle back at its starting position and release it.',
    'pull': 'Grasp the orange block and pull it along the table towards the robot onto the green marker. Keep the block on the table and release it afterwards.',
    'packing': 'Pick up all the colored blocks and pack all of them completely inside the open brown box. Release them and withdraw the gripper.',
    'assembly': 'Build a bridge: place the two blue pillars upright on the two green markers, then place the orange beam horizontally across their tops so it rests on both pillars. Release all parts and withdraw the gripper.',
    'open_drawer': 'Grasp the dark handle of the wooden drawer, pull the drawer open along its sliding axis, then release the handle and withdraw the gripper. Leave the drawer open with part of the tray still inside the cabinet.',
}

NEW_INTERFACE = '''ctx.robot is the Panda controller. move_to(xyz, ctx.recorder, steps=90) moves the gripper; actuate_gripper(opening, ctx.recorder, steps=45) sets each finger opening in metres (0 to 0.04). attach(body_id) returns a fixed grasp constraint; detach(constraint_id) releases it. attach_link(body_id, link_index) is the equivalent for an articulated link. Grasp assistance is allowed only after the gripper has reached the object or handle. ctx.robot.body is the robot body ID and ctx.robot.ee_link is its gripper target link index.
You may query PyBullet visual shapes, AABBs, poses, link states and joint information with physicsClientId=ctx.sim.client. Shape dimensions from getVisualShapeData use full box dimensions and local frames, not world coordinates. Use these observations to infer geometry and destinations. Do not create task objects, reset poses or joints, change scene geometry/dynamics, or motor-drive the drawer; manipulate the existing scene through robot motion. Release all grasp constraints before returning.
'''

GUIDANCE_HEADER = "\n## Agent notes\n"


def task_prompt(spec):
    override = spec.get("prompt_objective")
    if spec["kind"] == "new_manipulation":
        starts = ' '.join(f"The {name} starts at {tuple(pos)}." for name, pos in spec['starts'].items())
        return CONTRACT + NEW_INTERFACE + starts + '\nThe robot base starts at (0, 0, 0).\n\n' + (override or NEW_OBJECTIVES[spec.get('family', spec['task_name'])]) + '\n'
    if spec["kind"] == "manipulation":
        objective = override or ("Move each colored cube to the target marker of the same color, and release all cubes."
                     if len(spec["objects"]) > 1 else "Pick up the cube, place it at the target marker in the scene, and release it.")
        interface = "ctx.robot is the arm controller. Its move_to(xyz, ctx.recorder) method moves the gripper, actuate_gripper(opening, ctx.recorder) controls its opening, attach(body_id) returns a grasp constraint ID, and detach(constraint_id) releases it.\n"
    else:
        objective = override or "Drive the mobile robot past the cyan path markers to the green target region while avoiding all obstacle collisions."
        interface = "ctx.robot is the mobile robot's body ID. Control its velocity with pybullet.resetBaseVelocity and pass ctx.sim.client as physicsClientId.\n"
    starts = " ".join(f"The {o['name']} cube starts with its centre at {tuple(o['start'])}." for o in spec["objects"])
    return CONTRACT + interface + starts + f" The robot starts at {tuple(spec['robot']['start'])}.\n\n" + objective + "\n"


def build_prompt(spec, guidance=""):
    prompt = task_prompt(spec)
    guidance = (guidance or "").strip()
    return prompt + GUIDANCE_HEADER + guidance + "\n" if guidance else prompt


def build_repair_prompt(feedback):
    return REPAIR_PROMPT + feedback[-6000:]

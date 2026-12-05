import pybullet as p


def setup_push(sim, s):
    b = s["block"]
    body = sim.add_box(b["start"], (b["half"],) * 3, b["color"], mass=b["mass"])
    p.changeDynamics(body, -1, lateralFriction=b["friction"], physicsClientId=sim.client)
    g = s["goal"]
    sim.add_goal_marker((g[0], g[1], 0.004), s["marker_color"], radius=s["marker_radius"])
    pd = s["paddle"]
    paddle = sim.add_box(pd["start"], pd["half"], pd["color"], mass=pd["mass"])
    return {'block': body, 'paddle': paddle}


def setup_pull(sim, s):
    b = s["block"]
    body = sim.add_box(b["start"], (b["half"],) * 3, b["color"], mass=b["mass"])
    g = s["goal"]
    sim.add_goal_marker((g[0], g[1], 0.004), s["marker_color"], radius=s["marker_radius"])
    return {'block': body}


def setup_packing(sim, s):
    cx, cy = s["box_center"]
    ix, iy = s["box_inner_half"]
    t, hz = s["wall_thickness"], s["wall_half_height"]
    color = s["box_color"]
    sim.add_box((cx, cy, 0.01), (ix + t / 2, iy, 0.01), color)
    for x in (cx - ix - t, cx + ix + t):
        sim.add_box((x, cy, hz), (t, iy + t, hz), color)
    for y in (cy - iy - t, cy + iy + t):
        sim.add_box((cx, y, hz), (ix, t, hz), color)
    return {b["name"]: sim.add_box(b["start"], (b["half"],) * 3, b["color"], mass=b["mass"]) for b in s["blocks"]}


def setup_assembly(sim, s):
    pl = s["pillar"]
    if len(pl["starts"]) != 2 or len(s["markers"]) != 2:
        raise ValueError('Assembly requires exactly two pillars and two target markers')
    pillars = [sim.add_box(start, pl["half"], pl["color"], mass=pl["mass"]) for start in pl["starts"]]
    bm = s["beam"]
    beam = sim.add_box(bm["start"], bm["half"], bm["color"], mass=bm["mass"])
    for x, y in s["markers"]:
        sim.add_goal_marker((x, y, 0.004), s["marker_color"], radius=s["marker_radius"])
    return dict(pillar_1=pillars[0], pillar_2=pillars[1], beam=beam)


def setup_open_drawer(sim, s):
    cx, cy, cz = s["center"]
    side = s["side"]
    shell = s["shell_color"]
    for x in (cx - 0.125, cx + 0.125):
        sim.add_box((x, cy, 0.1), (0.012, 0.17, 0.1), shell)
    sim.add_box((cx, cy + 0.17 * side, 0.1), (0.137, 0.012, 0.1), shell)
    sim.add_box((cx, cy, 0.015), (0.125, 0.17, 0.015), shell)
    half = [(0.108, 0.145, 0.009), (0.108, 0.009, 0.05), (0.108, 0.009, 0.05), (0.008, 0.145, 0.05), (0.008, 0.145, 0.05), (0.045, 0.014, 0.013)]
    offsets = [(0, 0, 0), (0, -0.145 * side, 0.045), (0, 0.145 * side, 0.045), (-0.1, 0, 0.045), (0.1, 0, 0.045), (0, -0.17 * side, 0.06)]
    collision = p.createCollisionShapeArray(shapeTypes=[p.GEOM_BOX] * 6, halfExtents=half, collisionFramePositions=offsets, physicsClientId=sim.client)
    visual = p.createVisualShapeArray(shapeTypes=[p.GEOM_BOX] * 6, halfExtents=half, visualFramePositions=offsets,
                                      rgbaColors=[s["tray_color"]] * 5 + [s["handle_color"]], physicsClientId=sim.client)
    drawer = p.createMultiBody(baseMass=0, basePosition=(cx, cy, cz), linkMasses=[0.4], linkCollisionShapeIndices=[collision], linkVisualShapeIndices=[visual], linkPositions=[(0, 0, 0)], linkOrientations=[(0, 0, 0, 1)], linkInertialFramePositions=[(0, 0, 0)], linkInertialFrameOrientations=[(0, 0, 0, 1)], linkParentIndices=[0], linkJointTypes=[p.JOINT_PRISMATIC], linkJointAxis=[(0, -side, 0)], physicsClientId=sim.client)
    p.setJointMotorControl2(drawer, 0, p.VELOCITY_CONTROL, force=0, physicsClientId=sim.client)
    return {'drawer': drawer}

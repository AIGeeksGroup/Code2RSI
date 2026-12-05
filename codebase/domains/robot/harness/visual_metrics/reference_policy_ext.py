"""Offline oracle references, adapted from harness/tests/test_solvable.py.

Uses scene parameters to specify the answer, and the public robot controls to
execute it. This is a reference demonstration, not a blind benchmark submission.
No teleports, scene changes, external services, or direct drawer motor control.
"""
import math
import pybullet as p
from task_catalog import scene_params

CLEAR = 0.34


def pos(ctx, body):
    return p.getBasePositionAndOrientation(body, physicsClientId=ctx.sim.client)[0]


def hand(ctx):
    return p.getLinkState(ctx.robot.body, ctx.robot.ee_link, physicsClientId=ctx.sim.client)[4]


def grasp(ctx, body, target=None, link=-1, yaw=0):
    target = target or pos(ctx, body)
    ctx.robot.actuate_gripper(0.04, ctx.recorder, steps=30)
    ctx.robot.orientation = p.getQuaternionFromEuler((math.pi, 0, yaw))
    ctx.robot.move_to((target[0], target[1], CLEAR), ctx.recorder, steps=90)
    ctx.robot.move_to(target, ctx.recorder, steps=100)
    ctx.robot.actuate_gripper(0.0, ctx.recorder, steps=60)
    contacts = []
    for finger in ctx.robot.finger_joints:
        points = p.getContactPoints(ctx.robot.body, body, linkIndexA=finger,
                                    linkIndexB=link, physicsClientId=ctx.sim.client)
        contacts.append([{'distance': point[8], 'force': point[9]} for point in points
                         if point[8] <= 0.0001 and point[9] > 0])
    event = dict(body=body, link=link, hand=list(hand(ctx)),
                 finger_contacts=contacts, video_frame=ctx.recorder.frame_count,
                 bilateral_contact=all(contacts))
    if not hasattr(ctx, 'grasp_checks'):
        ctx.grasp_checks = []
    ctx.grasp_checks.append(event)
    import imageio.v2 as imageio
    from simulation import Camera
    sim = ctx.robot.sim
    previous = sim.camera
    sim.camera = Camera(target=target, distance=0.42, yaw=45, pitch=-25)
    imageio.imwrite(ctx.recorder.path.parent / f'grasp_{len(ctx.grasp_checks):02d}.jpg', sim.render())
    sim.camera = previous
    if not event['bilateral_contact']:
        raise RuntimeError(f'Grasp rejected: both fingers must touch body {body}: {contacts}')
    return ctx.robot.attach(body) if link == -1 else ctx.robot.attach_link(body, link)


def carry(ctx, body, goal, release_height=None):
    start = pos(ctx, body)
    lo, hi = p.getAABB(body, physicsClientId=ctx.sim.client)
    yaw = math.pi / 2 if hi[1] - lo[1] > 0.08 else 0
    constraint = grasp(ctx, body, yaw=yaw)
    h, cur = hand(ctx), pos(ctx, body)
    offset = tuple(h[i] - cur[i] for i in range(3))
    target = tuple(goal[i] + offset[i] for i in range(3))
    ctx.robot.move_to((h[0], h[1], CLEAR), ctx.recorder, steps=65)
    ctx.robot.move_to((target[0], target[1], CLEAR), ctx.recorder, steps=85)
    ctx.robot.move_to((target[0], target[1], release_height + offset[2] if release_height else target[2]), ctx.recorder, steps=75)
    ctx.robot.detach(constraint)
    ctx.robot.actuate_gripper(0.04, ctx.recorder, steps=25)
    ctx.robot.move_to((target[0], target[1], CLEAR), ctx.recorder, steps=60)


def solve_manipulation(spec):
    def solve(ctx):
        for obj in spec["objects"]:
            carry(ctx, ctx.bodies[obj["name"]], (obj["goal"][0], obj["goal"][1], obj["half_extents"][2]))
    return solve


def solve_navigation(spec):
    def solve(ctx):
        route = spec["route"][1:]
        if len(spec["obstacles"]) == 3:
            route = route[:4] + [[0.18, 1.10], [1.06, 1.10], [1.06, 0.32], [0.56, 0.32], spec["goal"]]
        for wx, wy in route:
            for _ in range(500):
                x, y, _ = pos(ctx, ctx.robot)
                dx, dy = wx - x, wy - y
                d = math.hypot(dx, dy)
                if d < 0.012:
                    break
                speed = min(0.8, 8 * d)
                p.resetBaseVelocity(ctx.robot, [speed * dx / d, speed * dy / d, 0], [0, 0, 0], physicsClientId=ctx.sim.client)
                ctx.step(1)
        p.resetBaseVelocity(ctx.robot, [0, 0, 0], [0, 0, 0], physicsClientId=ctx.sim.client)
    return solve


def solve_pull(spec):
    s = scene_params(spec)

    def solve(ctx):
        body = ctx.bodies["block"]
        start = pos(ctx, body)
        constraint = grasp(ctx, body)
        h, cur = hand(ctx), pos(ctx, body)
        offset = tuple(h[i] - cur[i] for i in range(3))
        goal = s["goal"]
        ctx.robot.move_to((goal[0] + offset[0], goal[1] + offset[1],
                           s["block"]["half"] + offset[2]), ctx.recorder, steps=240)
        ctx.robot.detach(constraint)
        ctx.robot.actuate_gripper(0.04, ctx.recorder, steps=25)
        ctx.robot.move_to((goal[0], goal[1], CLEAR), ctx.recorder, steps=60)
    return solve


def solve_packing(spec):
    s = scene_params(spec)
    (cx, cy), (ix, iy) = s["box_center"], s["box_inner_half"]
    n = len(s["blocks"])

    def solve(ctx):
        for i, b in enumerate(s["blocks"]):
            y = cy + (i - (n - 1) / 2) * min(0.08, 2 * iy / n)
            carry(ctx, ctx.bodies[b["name"]], (cx, y, b["half"]), release_height=2 * s["wall_half_height"] + 0.03)
    return solve


def solve_assembly(spec):
    s = scene_params(spec)
    pz, bz = s["pillar"]["half"][2], 2 * s["pillar"]["half"][2] + s["beam"]["half"][2]
    markers = sorted(s["markers"], key=lambda m: m[1])

    def solve(ctx):
        for key, (mx, my) in zip(("pillar_1", "pillar_2"), markers):
            carry(ctx, ctx.bodies[key], (mx, my, pz))
        carry(ctx, ctx.bodies["beam"], (markers[0][0], (markers[0][1] + markers[1][1]) / 2, bz + 0.004))
    return solve


def solve_open_drawer(spec):
    s = scene_params(spec)
    cx, cy, _ = s["center"]
    side = s["side"]
    pull = -side

    def solve(ctx):
        drawer = ctx.bodies["drawer"]
        link = p.getLinkState(drawer, 0, physicsClientId=ctx.sim.client)[4]
        hx, hy, hz = link[0], link[1] - 0.17 * side, link[2] + 0.06
        constraint = grasp(ctx, drawer, (hx, hy, hz), link=0)
        h = hand(ctx)
        lo, hi = s["opening_range"]
        ctx.robot.move_to((h[0], h[1] + (lo + hi) / 2 * pull, h[2]), ctx.recorder, steps=160)
        ctx.robot.actuate_gripper(0.0, ctx.recorder, steps=60)
        ctx.robot.detach(constraint)
        ctx.robot.actuate_gripper(0.04, ctx.recorder, steps=25)
        h = hand(ctx)
        ctx.robot.move_to((h[0], h[1], CLEAR), ctx.recorder, steps=60)
    return solve


def solve_push(spec):
    s = scene_params(spec)
    bx, by, bz = s["block"]["start"]
    gx, gy, _ = s["goal"]
    half, pt = s["block"]["half"], s["paddle"]["half"][1]
    direction = 1 if gy > by else -1

    def solve(ctx):
        paddle = ctx.bodies["paddle"]
        start = pos(ctx, paddle)
        constraint = grasp(ctx, paddle)
        h, cur = hand(ctx), pos(ctx, paddle)
        off = tuple(h[i] - cur[i] for i in range(3))
        lift = 0.16
        behind = by - direction * (half + pt + 0.03)
        ctx.robot.move_to((h[0], h[1], lift + off[2]), ctx.recorder, steps=50)
        ctx.robot.move_to((bx + off[0], behind + off[1], lift + off[2]), ctx.recorder, steps=80)
        ctx.robot.move_to((bx + off[0], behind + off[1], start[2] + 0.004 + off[2]), ctx.recorder, steps=60)
        end = gy - direction * (half + pt) + direction * 0.01
        ctx.robot.move_to((bx + off[0], end + off[1], start[2] + 0.004 + off[2]), ctx.recorder, steps=160)
        ctx.robot.move_to((bx + off[0], end + off[1], lift + off[2]), ctx.recorder, steps=50)
        ctx.robot.move_to((start[0] + off[0], start[1] + off[1], lift + off[2]), ctx.recorder, steps=80)
        ctx.robot.move_to((start[0] + off[0], start[1] + off[1], start[2] + 0.004 + off[2]), ctx.recorder, steps=60)
        ctx.robot.detach(constraint)
        ctx.robot.actuate_gripper(0.04, ctx.recorder, steps=25)
        h = hand(ctx)
        ctx.robot.move_to((h[0], h[1], CLEAR), ctx.recorder, steps=60)
    return solve


SOLVERS = dict(pick_and_place=solve_manipulation, manipulation_rearrangement=solve_manipulation, navigation=solve_navigation,
               pull=solve_pull, packing=solve_packing, assembly=solve_assembly, open_drawer=solve_open_drawer, push=solve_push)

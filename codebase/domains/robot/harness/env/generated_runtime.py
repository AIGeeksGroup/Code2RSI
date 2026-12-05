from __future__ import annotations

import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import pybullet as p
from run_pybullet import Camera, PandaController, PyBulletSimulation, VideoRecorder
from task_catalog import family, scene_params
from task_support import distance_xy, parser_for, save_result
import scenes


class TrackedSimulation(PyBulletSimulation):
    def __init__(self, spec, **kwargs):
        self.spec = spec
        self.active = False
        self.steps = self.collision_frames = 0
        self.waypoint = 1
        self.obstacles = []
        self.mobile = None
        super().__init__(**kwargs)

    def step(self, count=1):
        for _ in range(count):
            if self.active and self.steps >= self.spec["max_steps"]:
                raise RuntimeError("Simulation step budget exhausted")
            super().step()
            if not self.active:
                continue
            self.steps += 1
            if self.mobile is not None:
                pos, ori = p.getBasePositionAndOrientation(self.mobile, physicsClientId=self.client)
                route = self.spec["route"]
                if self.waypoint < len(route) and distance_xy(pos, route[self.waypoint]) < self.spec["success"]["waypoint_radius"]:
                    self.waypoint += 1
                if any(p.getContactPoints(self.mobile, body, physicsClientId=self.client) for body in self.obstacles):
                    self.collision_frames += 1
                yaw = p.getEulerFromQuaternion(ori)[2]
                p.resetBasePositionAndOrientation(self.heading_marker,
                    [pos[0]+0.075*math.cos(yaw), pos[1]+0.075*math.sin(yaw), pos[2]+0.05],
                    p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=self.client)


class LinkPanda(PandaController):

    def attach_link(self, body, link):
        hand = p.getLinkState(self.body, self.ee_link, physicsClientId=self.sim.client)
        child = p.getLinkState(body, link, physicsClientId=self.sim.client)
        inverse = p.invertTransform(hand[4], hand[5])
        relative = p.multiplyTransforms(*inverse, child[4], child[5])
        return p.createConstraint(self.body, self.ee_link, body, link, p.JOINT_FIXED,
            (0, 0, 0), relative[0], (0, 0, 0), parentFrameOrientation=relative[1],
            physicsClientId=self.sim.client)


def setup(sim, spec):
    bodies = {}
    if spec["kind"] == "new_manipulation":
        p.loadURDF('table/table.urdf', basePosition=(0.5, 0, -0.65), useFixedBase=True, physicsClientId=sim.client)
        robot = LinkPanda(sim)
        bodies = getattr(scenes, 'setup_'+family(spec))(sim, scene_params(spec))
        sim.step(60)
        return robot, bodies
    if spec["kind"] == "manipulation":
        p.loadURDF(spec["table"]["urdf"], basePosition=spec["table"]["start"], useFixedBase=True, physicsClientId=sim.client)
        for obj in spec["objects"]:
            sim.add_goal_marker(obj["goal"], [*obj["color"][:3], 0.42], radius=spec["goal_radius"])
            body = sim.add_box(obj["start"], obj["half_extents"], obj["color"], mass=obj["mass"])
            p.changeDynamics(body, -1, lateralFriction=obj["lateral_friction"], physicsClientId=sim.client)
            bodies[obj["name"]] = body
        robot = PandaController(sim, base_position=spec["robot"]["start"])
    else:
        for obj in spec["obstacles"]:
            sim.obstacles.append(sim.add_box(obj["start"], obj["half_extents"], [0.28, 0.31, 0.38, 1], mass=0))
        for point in spec["route"][1:-1]:
            sim.add_goal_marker([*point, 0.004], [0.15, 0.75, 0.95, 0.22], radius=0.035)
        sim.add_goal_marker([*spec["goal"], 0.006], [0.15, 0.90, 0.25, 0.60], radius=0.16)
        r = spec["robot"]
        collision = p.createCollisionShape(p.GEOM_CYLINDER, radius=r["radius"], height=r["height"], physicsClientId=sim.client)
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=r["radius"], length=r["height"], rgbaColor=[0.95, 0.46, 0.08, 1], physicsClientId=sim.client)
        robot = p.createMultiBody(baseMass=r["mass"], baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual, basePosition=r["start"], physicsClientId=sim.client)
        p.changeDynamics(robot, -1, lateralFriction=1.1, spinningFriction=0.02, angularDamping=0.85, linearDamping=0.15, physicsClientId=sim.client)
        sim.mobile = robot
        sim.heading_marker = sim.add_box([r["start"][0]+0.075, r["start"][1], 0.095], [0.035, 0.018, 0.012], [1, 0.9, 0.12, 1])
        p.setCollisionFilterGroupMask(sim.heading_marker, -1, 0, 0, physicsClientId=sim.client)
    return robot, bodies


def measure_new(sim, spec, bodies):
    s = scene_params(spec)

    def pos(name):
        return p.getBasePositionAndOrientation(bodies[name], physicsClientId=sim.client)[0]
    name = family(spec)
    if name in ('push', 'pull'):
        goal, rest_z = s["goal"], s["block"]["half"]
        final = pos('block')
        error = distance_xy(final, goal)
        result = dict(success=error < s["goal_tol"] and abs(final[2]-rest_z) < 0.02, final=final, goal_error_xy=error)
        if name == 'push':
            paddle = pos('paddle')
            returned = distance_xy(paddle, s["paddle"]["start"]) < s["paddle_tol"] and paddle[2] < s["paddle_max_z"]
            result.update(paddle_final=paddle, paddle_returned=returned)
            result['success'] &= returned
    elif name == 'packing':
        (cx, cy), (ix, iy), (z0, z1) = s["box_center"], s["box_inner_half"], s["inside_z"]
        placements = []
        for key, body in bodies.items():
            lower, upper = p.getAABB(body, physicsClientId=sim.client)
            inside = lower[0] > cx - ix and upper[0] < cx + ix and lower[1] > cy - iy and upper[1] < cy + iy and lower[2] > z0 and upper[2] < z1
            placements.append(dict(object=key, final=pos(key), inside=inside))
        result = dict(success=all(x['inside'] for x in placements), placements=placements)
    elif name == 'assembly':
        pillar_z, beam_z = s["pillar"]["half"][2], 2 * s["pillar"]["half"][2] + s["beam"]["half"][2]
        finals = [pos(key) for key in ('pillar_1', 'pillar_2')]
        top = pos('beam')
        contacts = [bool(p.getContactPoints(bodies['beam'], bodies[key], physicsClientId=sim.client)) for key in ('pillar_1', 'pillar_2')]
        finals.sort(key=lambda point: point[1])
        markers = sorted(s["markers"], key=lambda m: m[1])
        placed = all(distance_xy(point, marker) < s["pillar_xy_tol"] and abs(point[2]-pillar_z) < s["pillar_z_tol"] for point, marker in zip(finals, markers))
        result = dict(success=placed and all(contacts) and abs(top[2]-beam_z) < s["beam_z_tol"],
                      pillar_final=finals, beam_final=top, beam_contacts_both_pillars=contacts)
    else:
        lo, hi = s["opening_range"]
        opening = p.getJointState(bodies['drawer'], 0, physicsClientId=sim.client)[0]
        result = dict(success=lo < opening < hi, drawer_opening_m=opening)
    remaining = p.getNumConstraints(physicsClientId=sim.client)
    result['remaining_grasp_constraints'] = remaining
    result['success'] = bool(result['success'] and remaining == 0)
    return result


def measure(sim, spec, bodies):
    if spec["kind"] == "new_manipulation":
        return measure_new(sim, spec, bodies)
    if spec["kind"] == "manipulation":
        placements = []
        for obj in spec["objects"]:
            pos, _ = p.getBasePositionAndOrientation(bodies[obj["name"]], physicsClientId=sim.client)
            error = distance_xy(pos, obj["goal"])
            placements.append(dict(object=obj["name"], final=list(pos), goal=obj["goal"], goal_error_xy=error,
                                   placed=error < spec["success"]["max_xy_error"] and pos[2] < spec["success"]["max_z"]))
        remaining_grasps = p.getNumConstraints(physicsClientId=sim.client)
        return dict(success=all(x["placed"] for x in placements) and remaining_grasps == 0,
                    placements=placements, remaining_grasp_constraints=remaining_grasps)
    pos, _ = p.getBasePositionAndOrientation(sim.mobile, physicsClientId=sim.client)
    error = distance_xy(pos, spec["goal"])
    return dict(success=sim.waypoint == len(spec["route"]) and error < spec["success"]["max_xy_error"] and sim.collision_frames == 0,
                robot_final=list(pos), goal_error_xy=error, waypoints_reached=sim.waypoint,
                waypoints_total=len(spec["route"]), collision_frames=sim.collision_frames)


def run_generated(script, solve):
    script = Path(script).resolve()
    spec = json.loads(script.with_name("task.json").read_text(encoding="utf-8"))
    parser = parser_for(spec["task_name"])
    parser.set_defaults(output_dir=script.parent)
    args = parser.parse_args()
    video = args.output_dir / f'{spec["task_name"]}.mp4'
    with TrackedSimulation(spec, gui=args.gui, camera=Camera(**spec["camera"]), width=args.width, height=args.height) as sim, VideoRecorder(video, fps=args.fps) as recorder:
        robot, bodies = setup(sim, spec)
        recorder.hold(sim.render(), 15)
        sim.active = True

        def step(count=1):
            for _ in range(count):
                sim.step()
                if sim.steps % max(1, round(1 / sim.time_step / args.fps)) == 0:
                    recorder.add(sim.render())

        def observe():
            entities = []
            for index in range(p.getNumBodies(physicsClientId=sim.client)):
                body = p.getBodyUniqueId(index, physicsClientId=sim.client)
                position, _ = p.getBasePositionAndOrientation(body, physicsClientId=sim.client)
                visuals = p.getVisualShapeData(body, physicsClientId=sim.client)
                entities.append(dict(body_id=body, position=list(position),
                    shapes=[dict(type={p.GEOM_BOX: "box", p.GEOM_CYLINDER: "cylinder"}.get(v[2], "other"),
                                 color=list(v[7])) for v in visuals]))
            return entities

        public_robot = robot
        if isinstance(robot, PandaController):
            methods = ('move_to', 'actuate_gripper', 'attach', 'detach', 'attach_link')
            public_robot = SimpleNamespace(body=robot.body, ee_link=robot.ee_link,
                **{name: getattr(robot, name) for name in methods if hasattr(robot, name)})
        ctx = SimpleNamespace(sim=SimpleNamespace(client=sim.client, time_step=sim.time_step),
                              recorder=recorder, robot=public_robot, bodies=dict(bodies), step=step, observe=observe)
        error = None
        try:
            solve(ctx)
        except Exception:
            error = traceback.format_exc()
        sim.spec = dict(spec, max_steps=sim.steps+140)
        if sim.mobile is not None:
            p.resetBaseVelocity(sim.mobile, [0, 0, 0], [0, 0, 0], physicsClientId=sim.client)
        step(120)
        recorder.hold(sim.render(), 30)
        result = measure(sim, spec, bodies)
        result.update(task=spec["task_name"], video=video.name, frames=recorder.frame_count,
                      simulation_steps=sim.steps, error=error)
        if error:
            result["success"] = False
    save_result(args.output_dir, result)
    print(json.dumps(result), flush=True)
    return 0 if result["success"] else 1

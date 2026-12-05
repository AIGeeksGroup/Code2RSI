from copy import deepcopy

COLORS = [[0.92, 0.15, 0.12, 1], [0.12, 0.78, 0.25, 1], [0.12, 0.35, 0.95, 1]]
ROUTE = [[-1.05, -0.72], [-0.66, -0.55], [-0.58, 0.20], [-0.38, 0.70],
         [0.18, 0.78], [0.43, 0.32], [1.02, 0.18]]


def cube(name, start, goal, half, mass, color):
    return dict(name=name, shape="box", start=start, goal=goal,
                half_extents=[half]*3, mass=mass, color=color, lateral_friction=0.9)


TASKS = {
    "pick_and_place": dict(
        objective="Pick up the cube with the Panda gripper and place it on the target, then release it.",
        kind="manipulation", object_count=1, obstacle_count=0, robot_count=1,
        objects=[cube("cube", [0.48, -0.24, 0.035], [0.58, 0.26, 0.008], 0.035, 0.10, [0.92, 0.18, 0.12, 1])],
        camera=dict(target=[0.50, 0, 0.24], distance=1.45, yaw=42, pitch=-32),
        success=dict(max_xy_error=0.09, max_z=0.10), goal_radius=0.105),
    "manipulation_rearrangement": dict(
        objective="Move each coloured cube to its matching target and release all three cubes.",
        kind="manipulation", object_count=3, obstacle_count=0, robot_count=1,
        objects=[cube(name, start, goal, 0.03, 0.08, color) for name, start, goal, color in zip(
            ["red", "green", "blue"], [[0.43, -0.25, 0.03], [0.56, 0, 0.03], [0.43, 0.25, 0.03]],
            [[0.70, 0.25, 0.008], [0.70, 0, 0.008], [0.70, -0.25, 0.008]], COLORS)],
        camera=dict(target=[0.51, 0, 0.22], distance=1.55, yaw=43, pitch=-34),
        success=dict(max_xy_error=0.085, max_z=0.10), goal_radius=0.075),
    "navigation": dict(
        objective="Drive the mobile base through the ordered waypoints to the goal without touching any obstacle.",
        kind="navigation", object_count=0, obstacle_count=3, robot_count=1, objects=[],
        robot=dict(type="cylinder", start=[-1.05, -0.72, 0.045], yaw=0, radius=0.10, height=0.08, mass=3.0),
        obstacles=[dict(name=f"obstacle_{i+1}", start=pos, half_extents=half, mass=0) for i, (pos, half) in enumerate([
            ([-0.18, -0.45, 0.18], [0.22, 0.42, 0.18]),
            ([0.22, 0.26, 0.18], [0.22, 0.35, 0.18]),
            ([0.72, 0.72, 0.18], [0.18, 0.22, 0.18])])],
        route=ROUTE, goal=[1.02, 0.18],
        camera=dict(target=[0, 0, 0], distance=3.25, yaw=0, pitch=-88, fov=50),
        success=dict(max_xy_error=0.16, waypoint_radius=0.11, max_collision_frames=0), max_steps=3000),
}
for name, spec in TASKS.items():
    spec.update(task_name=name, schema_version=1, units="metres; world XYZ; Z up; positions are body centres",
                source=f"tasks/{name}.py", ground="plane.urdf at origin")
    if spec["kind"] == "manipulation":
        spec.update(robot=dict(type="Franka Panda", start=[0, 0, 0], fixed_base=True,
                               home_joints=[0, -0.45, 0, -2.30, 0, 1.90, 0.78], finger_opening=0.04),
                    table=dict(urdf="table/table.urdf", start=[0.5, 0, -0.65]), max_steps=6000,
                    notes="Goal Z is the visual marker height, not the desired cube centre height. Fixed-constraint grasp assistance is allowed, as in the reference tasks.")

STARTS = {
    'push': {'block': (0.52, -0.14, 0.035), 'paddle': (0.52, -0.24, 0.038)},
    'pull': {'block': (0.66, 0.08, 0.035)},
    'packing': {'red': (0.38, -0.24, 0.025), 'green': (0.38, 0, 0.025), 'blue': (0.38, 0.24, 0.025)},
    'assembly': {'pillar_1': (0.42, -0.23, 0.06), 'pillar_2': (0.42, 0.23, 0.06), 'beam': (0.4, 0, 0.025)},
    'open_drawer': {'drawer': (0.54, 0.16, 0.045)},
}
NEW_TASKS = {name: dict(task_name=name, kind='new_manipulation', schema_version=1,
    starts=starts, max_steps=6000, source=f'tasks/new/{name}.py',
    camera=dict(target=[0.50, 0, 0.18], distance=1.48, yaw=48, pitch=-40),
    notes='Scene geometry and measurements match the new baselines. Grasp constraints must be released.')
    for name, starts in STARTS.items()}
TASKS.update(NEW_TASKS)

GREEN_MARKER = (0.2, 0.8, 0.35, 0.5)
DEFAULT_SCENES = {
    'push': dict(
        block=dict(start=(0.52, -0.14, 0.035), half=0.035, color=(0.92, 0.24, 0.12, 1), mass=0.12, friction=0.5),
        goal=(0.52, 0.20, 0.035), goal_tol=0.065, marker_color=GREEN_MARKER, marker_radius=0.075,
        paddle=dict(start=(0.52, -0.24, 0.038), half=(0.07, 0.012, 0.038), color=(0.25, 0.3, 0.38, 1), mass=0.08),
        paddle_tol=0.06, paddle_max_z=0.08),
    'pull': dict(
        block=dict(start=(0.66, 0.08, 0.035), half=0.035, color=(0.95, 0.62, 0.13, 1), mass=0.12),
        goal=(0.38, 0.08, 0.035), goal_tol=0.05, marker_color=GREEN_MARKER, marker_radius=0.065),
    'packing': dict(
        box_center=(0.65, 0.0), box_inner_half=(0.10, 0.205), wall_thickness=0.01, wall_half_height=0.065,
        box_color=(0.64, 0.45, 0.27, 1), inside_z=(0.015, 0.13),
        blocks=[dict(name=n, start=(0.38, y, 0.025), half=0.025, color=c, mass=0.08) for n, y, c in zip(
            ('red', 'green', 'blue'), (-0.24, 0, 0.24), ((0.9, 0.2, 0.15, 1), (0.15, 0.7, 0.3, 1), (0.15, 0.35, 0.9, 1)))]),
    'assembly': dict(
        pillar=dict(starts=[(0.42, -0.23, 0.06), (0.42, 0.23, 0.06)], half=(0.035, 0.035, 0.06), color=(0.15, 0.45, 0.85, 1), mass=0.16),
        beam=dict(start=(0.4, 0, 0.025), half=(0.032, 0.15, 0.025), color=(0.96, 0.62, 0.15, 1), mass=0.1),
        markers=[(0.66, -0.105), (0.66, 0.105)], marker_color=(0.2, 0.8, 0.4, 0.45), marker_radius=0.045,
        pillar_xy_tol=0.035, pillar_z_tol=0.02, beam_z_tol=0.025),
    'open_drawer': dict(
        center=(0.54, 0.16, 0.045), side=1, shell_color=(0.32, 0.38, 0.46, 1), tray_color=(0.76, 0.55, 0.32, 1),
        handle_color=(0.15, 0.18, 0.22, 1), opening_range=(0.20, 0.30)),
}

ORIGINAL_TASKS = ("pick_and_place", "manipulation_rearrangement", "navigation")
TASK_NAMES = tuple(TASKS)


def get_task(name):
    return deepcopy(TASKS[name])


def family(spec):
    return spec.get("family", spec["task_name"])


def scene_params(spec):
    return deepcopy(spec.get("scene") or DEFAULT_SCENES[family(spec)])

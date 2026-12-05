from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
from itertools import product

from pathlib import Path

import bpy
import mathutils


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(args.video_path) if args.video_path else output_dir / "gray.mp4"
    first_frame_path = (
        Path(args.first_frame_path) if args.first_frame_path else output_dir / "first_frame.png"
    )

    _clear_scene()
    namespace = {"bpy": bpy, "math": math, "mathutils": mathutils,
                 "__file__": str(Path(args.scene_code).resolve()), "__name__": "generated_scene"}
    code = _load_scene_code(Path(args.scene_code))
    exec(compile(code, str(args.scene_code), "exec"), namespace)
    create_scene = namespace.get("create_scene")
    if not callable(create_scene):
        raise RuntimeError(f"{args.scene_code} must define create_scene().")
    try:
        create_scene()
    except Exception as exc:
        traceback.print_exc()
        print(
            f"[blender_render] create_scene() failed: {type(exc).__name__}: {exc}",
            file=sys.stderr, flush=True,
        )
        sys.exit(1)

    trajectory_info = _configure_camera_trajectory(args)
    zoom_info = _apply_camera_zoom(args.camera_zoom)
    _simplify_scene_for_control()
    _force_control_materials()
    _setup_common_render(args)
    framing_info = (_fit_camera_to_animation(args) if args.camera_framing == 'fit'
                    else {'mode': 'generated'})

    start = time.time()
    bpy.context.scene.frame_set(args.start_frame)
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.context.scene.render.filepath = str(first_frame_path)
    bpy.ops.render.render(write_still=True)

    _setup_video_output(video_path)
    bpy.context.scene.render.filepath = str(video_path)
    bpy.ops.render.render(animation=True)

    metadata = {
        "scene_code": str(Path(args.scene_code).resolve()),
        "video_path": str(video_path.resolve()),
        "first_frame_path": str(first_frame_path.resolve()),
        "start_frame": args.start_frame,
        "end_frame": args.end_frame,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "trajectory": trajectory_info,
        "camera_zoom": zoom_info,
        "camera_framing": framing_info,
        "elapsed_sec": round(time.time() - start, 3),
    }
    (output_dir / "render_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-code", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--video-path")
    parser.add_argument("--first-frame-path")
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--end-frame", type=int, default=121)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1248)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--camera-zoom", type=float, default=0.7,
                        help="Focal-length multiplier; below 1 widens the view (1 restores original framing).")
    parser.add_argument('--camera-framing', choices=['fit', 'generated'], default='fit')
    parser.add_argument('--camera-fit-end-frame', type=int,
                        help='Fit through this frame even when rendering a one-frame preview')
    parser.add_argument(
        "--trajectory-mode",
        choices=("generated", "add-if-missing", "override"),
        default="generated",
    )
    parser.add_argument("--camera-path", help="Txt camera path for add-if-missing/override modes.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.camera_zoom) or args.camera_zoom <= 0:
        parser.error('--camera-zoom must be positive and finite')
    return args


def _apply_camera_zoom(zoom):
    camera = bpy.context.scene.camera.data
    if camera.type not in {'PERSP', 'ORTHO'}:
        raise ValueError('Camera zoom supports perspective and orthographic cameras')
    field = 'ortho_scale' if camera.type == 'ORTHO' else 'lens'
    factor = 1.0 / zoom if camera.type == 'ORTHO' else zoom
    original = getattr(camera, field)
    setattr(camera, field, original * factor)
    action = camera.animation_data.action if camera.animation_data else None
    if action:
        for curve in action.fcurves:
            if curve.data_path == field:
                for key in curve.keyframe_points:
                    key.co.y *= factor
                    key.handle_left.y *= factor
                    key.handle_right.y *= factor
                curve.update()
    return {'factor': zoom, 'camera_type': camera.type, 'property': field,
            'original_value': original, 'adjusted_value': getattr(camera, field)}


def _fit_camera_to_animation(args):
    scene = bpy.context.scene
    camera = scene.camera
    end = args.camera_fit_end_frame or args.end_frame
    frames = range(args.start_frame, end + 1)
    if end < args.start_frame:
        raise ValueError('Camera fit range ends before the start frame')
    meshes = [o for o in scene.objects if o.type == 'MESH' and len(o.data.vertices)]
    excluded = [o for o in meshes if re.search(r'ground|floor|backdrop|background', o.name, re.I)]
    subjects = [o for o in meshes if o not in excluded]
    if not subjects:
        raise ValueError('No subject meshes available for camera framing')
    lo, hi = mathutils.Vector((math.inf,) * 3), mathutils.Vector((-math.inf,) * 3)
    poses = []
    for frame in frames:
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated_camera = camera.evaluated_get(graph)
        poses.append((frame, evaluated_camera.matrix_world.copy()))
        for obj in subjects:
            evaluated = obj.evaluated_get(graph)
            for corner in evaluated.bound_box:
                point = evaluated.matrix_world @ mathutils.Vector(corner)
                if not all(math.isfinite(x) for x in point):
                    raise ValueError('Nonfinite subject bounds')
                for axis in range(3):
                    lo[axis] = min(lo[axis], point[axis])
                    hi[axis] = max(hi[axis], point[axis])
    center = (lo + hi) * .5
    corners = [mathutils.Vector(v) for v in product(*zip(lo, hi))]
    coverage = .85
    camera.data.shift_x = camera.data.shift_y = 0
    distance_scale, ortho_scale = 1.0, 1.0
    planned = []
    for frame, matrix in poses:
        scene.frame_set(frame)
        direction = matrix.translation - center
        if direction.length < 1e-5:
            direction = matrix.to_quaternion() @ mathutils.Vector((0, 0, 1))
        distance = direction.length
        rotation = (-direction).to_track_quat('-Z', 'Y')
        projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),
            x=args.width, y=args.height, scale_x=scene.render.pixel_aspect_x,
            scale_y=scene.render.pixel_aspect_y)
        required = camera.data.clip_start * 2
        for corner in corners:
            local = rotation.inverted() @ (corner - center)
            extent = max(abs(local.x) * projection[0][0], abs(local.y) * projection[1][1])
            if camera.data.type == 'ORTHO':
                ortho_scale = max(ortho_scale, extent / coverage)
                required = max(required, local.z + camera.data.clip_start * 2)
            else:
                required = max(required, local.z + extent / coverage + camera.data.clip_start)
        distance_scale = max(distance_scale, required / distance)
        planned.append((frame, direction.copy(), rotation))
    if camera.data.type == 'ORTHO' and ortho_scale > 1:
        _apply_camera_zoom(1 / ortho_scale)
    camera.animation_data_clear()
    camera.parent = None
    camera.matrix_parent_inverse.identity()
    for constraint in list(camera.constraints):
        camera.constraints.remove(constraint)
    camera.rotation_mode = 'QUATERNION'
    camera.scale = (1, 1, 1)
    for frame, direction, rotation in planned:
        camera.location = center + direction * distance_scale
        camera.rotation_quaternion = rotation
        camera.keyframe_insert('location', frame=frame)
        camera.keyframe_insert('rotation_quaternion', frame=frame)
    for curve in camera.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'
    camera.data.clip_end = max(camera.data.clip_end,
        2 * max(v.length * distance_scale for _, v, _ in planned) + (hi - lo).length)
    max_extent = 0.0
    for frame in frames:
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = camera.evaluated_get(graph)
        inverse = evaluated.matrix_world.inverted()
        projection = evaluated.calc_matrix_camera(graph, x=args.width, y=args.height,
            scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y)
        for corner in corners:
            local = inverse @ corner
            if -local.z <= camera.data.clip_start:
                raise ValueError('Subject falls behind the fitted camera near plane')
            clip = projection @ local.to_4d()
            extent = max(abs(clip.x / clip.w), abs(clip.y / clip.w))
            max_extent = max(max_extent, extent)
    if max_extent > coverage + 1e-4:
        raise ValueError(f'Camera fit verification failed: {max_extent}')
    scene.frame_set(args.start_frame)
    return {'mode': 'fit', 'fit_start_frame': args.start_frame, 'fit_end_frame': end,
            'bounds_min': list(lo), 'bounds_max': list(hi), 'target': list(center),
            'subject_meshes': [o.name for o in subjects], 'excluded_background_meshes': [o.name for o in excluded],
            'distance_multiplier': distance_scale, 'ortho_multiplier': ortho_scale,
            'frame_coverage_limit': coverage, 'verified_max_projected_extent': max_extent}


def _load_scene_code(path: Path) -> str:
    code = path.read_text(encoding="utf-8")
    code = (
        code
        .replace("'BLENDER_EEVEE'", "'BLENDER_EEVEE_NEXT'")
        .replace('"BLENDER_EEVEE"', '"BLENDER_EEVEE_NEXT"')
    )
    code = re.sub(
        r"(\.view_settings\.look\s*=\s*)(['\"][^'\"]*['\"])",
        r"\1'None'",
        code,
    )
    return code


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def _simplify_scene_for_control() -> None:
    for obj in list(bpy.context.scene.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
            continue

        if obj.type == "CAMERA":
            obj.data.dof.use_dof = False
            continue

        if obj.type != "MESH":
            continue

        for modifier in list(obj.modifiers):
            if modifier.type in {"BEVEL", "SUBSURF", "DISPLACE", "WEIGHTED_NORMAL"}:
                obj.modifiers.remove(modifier)

        for polygon in obj.data.polygons:
            polygon.use_smooth = False


def _force_control_materials() -> None:
    control = bpy.data.materials.new("step1_flat_control_gray")
    control.diffuse_color = (0.36, 0.37, 0.35, 1.0)
    control.use_nodes = True
    bsdf = control.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.36, 0.37, 0.35, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0

    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(control)
            obj.color = (0.36, 0.37, 0.35, 1.0)
            obj.hide_render = False

    bpy.context.scene.world = bpy.context.scene.world or bpy.data.worlds.new("World")
    world = bpy.context.scene.world
    world.color = (0.18, 0.19, 0.18)
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.18, 0.19, 0.18, 1.0)
        background.inputs["Strength"].default_value = 0.55
    world.mist_settings.use_mist = False


def _configure_camera_trajectory(args: argparse.Namespace) -> dict:
    _ensure_camera(add_default_if_static=args.trajectory_mode == "generated")
    camera = bpy.context.scene.camera
    has_keys = _has_camera_animation(camera)

    if args.trajectory_mode == "generated":
        stabilized = _stabilize_generated_camera(camera)
        return {
            "mode": "generated",
            "source": "scene_code",
            "camera_had_animation": has_keys,
            "applied_external_path": False,
            "stabilized_orientation": stabilized,
        }

    if not args.camera_path:
        if args.trajectory_mode == "add-if-missing" and has_keys:
            return {
                "mode": "add-if-missing",
                "source": "scene_code",
                "camera_had_animation": True,
                "applied_external_path": False,
            }
        raise RuntimeError(f"--camera-path is required for trajectory mode: {args.trajectory_mode}")

    if args.trajectory_mode == "add-if-missing" and has_keys:
        return {
            "mode": "add-if-missing",
            "source": "scene_code",
            "camera_had_animation": True,
            "applied_external_path": False,
        }

    keyframes = _read_camera_path(Path(args.camera_path))
    _apply_camera_path(camera, keyframes, clear_existing=args.trajectory_mode == "override")
    return {
        "mode": args.trajectory_mode,
        "source": str(Path(args.camera_path).resolve()),
        "camera_had_animation": has_keys,
        "applied_external_path": True,
        "keyframe_count": len(keyframes),
    }


def _ensure_camera(add_default_if_static: bool) -> None:
    if bpy.context.scene.camera is None:
        bpy.ops.object.camera_add(location=(3.2, -4.0, 2.2))
        bpy.context.scene.camera = bpy.context.object

    camera = bpy.context.scene.camera
    target = _scene_center()
    _look_at(camera, target)
    camera.data.lens = camera.data.lens or 35

    if add_default_if_static and not _has_camera_animation(camera):
        camera.keyframe_insert("location", frame=1)
        camera.location.x *= 0.78
        camera.location.y *= 0.78
        camera.location.z *= 0.92
        _look_at(camera, target)
        camera.keyframe_insert("location", frame=121)


def _stabilize_generated_camera(camera: bpy.types.Object) -> bool:
    if any(
        constraint.type in {"TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"} and getattr(constraint, "target", None)
        for constraint in camera.constraints
    ):
        return False

    _remove_camera_rotation_keyframes(camera)
    target = bpy.data.objects.get("step1_generated_camera_target")
    if target is None:
        target = bpy.data.objects.new("step1_generated_camera_target", None)
        bpy.context.collection.objects.link(target)
    target.empty_display_type = "PLAIN_AXES"
    target.empty_display_size = 0.25
    target.location = _scene_center()
    target.hide_render = True

    track = camera.constraints.new(type="TRACK_TO")
    track.name = "step1_generated_camera_track"
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    track.target = target
    return True


def _remove_camera_rotation_keyframes(camera: bpy.types.Object) -> None:
    action = camera.animation_data.action if camera.animation_data else None
    if action is None:
        return
    for curve in list(action.fcurves):
        if curve.data_path == "rotation_euler":
            action.fcurves.remove(curve)


def _has_camera_animation(camera: bpy.types.Object) -> bool:
    if camera.animation_data and camera.animation_data.action:
        return True
    for constraint in camera.constraints:
        target = getattr(constraint, "target", None)
        if target and target.animation_data and target.animation_data.action:
            return True
    return False


def _read_camera_path(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Camera path file not found: {path}")
    keyframes: list[dict] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.replace(",", " ")
        parts = line.split()
        if parts[0].lower() in {"frame", "f"}:
            continue
        if len(parts) not in {7, 8}:
            raise ValueError(
                f"{path}:{line_no} expected 7 or 8 fields: "
                "frame cam_x cam_y cam_z target_x target_y target_z [lens]"
            )
        values = [float(part) for part in parts]
        keyframes.append(
            {
                "frame": int(values[0]),
                "camera": mathutils.Vector((values[1], values[2], values[3])),
                "target": mathutils.Vector((values[4], values[5], values[6])),
                "lens": values[7] if len(values) == 8 else None,
            }
        )
    if len(keyframes) < 2:
        raise ValueError(f"Camera path must contain at least two keyframes: {path}")
    return keyframes


def _apply_camera_path(
    camera: bpy.types.Object,
    keyframes: list[dict],
    *,
    clear_existing: bool,
) -> None:
    if clear_existing:
        camera.animation_data_clear()
        for constraint in list(camera.constraints):
            camera.constraints.remove(constraint)

    target = bpy.data.objects.get("step1_camera_path_target")
    if target is None:
        target = bpy.data.objects.new("step1_camera_path_target", None)
        bpy.context.collection.objects.link(target)
    target.empty_display_type = "PLAIN_AXES"
    target.empty_display_size = 0.25
    target.animation_data_clear()
    target.hide_render = True

    track = camera.constraints.get("step1_track_camera_path")
    if track is None:
        track = camera.constraints.new(type="TRACK_TO")
        track.name = "step1_track_camera_path"
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    track.target = target

    for item in keyframes:
        frame = item["frame"]
        camera.location = item["camera"]
        target.location = item["target"]
        if item["lens"] is not None:
            camera.data.lens = item["lens"]
            camera.data.keyframe_insert(data_path="lens", frame=frame)
        camera.keyframe_insert(data_path="location", frame=frame)
        target.keyframe_insert(data_path="location", frame=frame)

    if camera.animation_data and camera.animation_data.action:
        for curve in camera.animation_data.action.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "BEZIER"
    if target.animation_data and target.animation_data.action:
        for curve in target.animation_data.action.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "BEZIER"


def _setup_common_render(args: argparse.Namespace) -> None:
    scene = bpy.context.scene
    engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    if "BLENDER_WORKBENCH" in engines:
        scene.render.engine = "BLENDER_WORKBENCH"
        _setup_workbench_display(scene)
    elif "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        _add_minimal_flat_light()
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
        _add_minimal_flat_light()
    scene.frame_start = args.start_frame
    scene.frame_end = args.end_frame
    scene.frame_set(args.start_frame)
    scene.render.fps = args.fps
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    _setup_low_sample_eevee(scene)
    _setup_freestyle_edges(scene)


def _setup_workbench_display(scene: bpy.types.Scene) -> None:
    shading = scene.display.shading
    _set_if_allowed(shading, "light", "STUDIO")
    _set_if_allowed(shading, "color_type", "MATERIAL")
    _set_if_allowed(shading, "background_type", "VIEWPORT")
    shading.background_color = (0.18, 0.19, 0.18)
    if hasattr(shading, "show_cavity"):
        shading.show_cavity = True
    if hasattr(shading, "cavity_valley_factor"):
        shading.cavity_valley_factor = 0.8
    if hasattr(shading, "cavity_ridge_factor"):
        shading.cavity_ridge_factor = 0.15
    if hasattr(shading, "show_object_outline"):
        shading.show_object_outline = True
    if hasattr(shading, "object_outline_color"):
        shading.object_outline_color = (0.08, 0.08, 0.08)


def _set_if_allowed(obj: object, attr: str, value: str) -> None:
    try:
        setattr(obj, attr, value)
    except Exception:
        pass


def _add_minimal_flat_light() -> None:
    if any(obj.type == "LIGHT" for obj in bpy.context.scene.objects):
        return
    bpy.ops.object.light_add(type="SUN", location=(0, -3.5, 4.5))
    light = bpy.context.object
    light.name = "step1_minimal_sun"
    light.data.energy = 0.7
    if hasattr(light.data, "use_shadow"):
        light.data.use_shadow = False


def _setup_low_sample_eevee(scene: bpy.types.Scene) -> None:
    eevee = getattr(scene, "eevee", None)
    if eevee is None:
        return
    for attr, value in (
        ("taa_render_samples", 1),
        ("taa_samples", 1),
        ("use_gtao", False),
        ("use_bloom", False),
        ("use_volumetric_lights", False),
        ("use_volumetric_shadows", False),
    ):
        if hasattr(eevee, attr):
            try:
                setattr(eevee, attr, value)
            except Exception:
                pass


def _setup_freestyle_edges(scene: bpy.types.Scene) -> None:
    if not hasattr(scene.render, "use_freestyle"):
        return
    scene.render.use_freestyle = True
    line_sets = scene.view_layers[0].freestyle_settings.linesets
    if not line_sets:
        return
    line_set = line_sets[0]
    line_set.select_silhouette = True
    line_set.select_crease = True
    line_set.select_border = True
    line_set.select_material_boundary = False
    line_set.linestyle.color = (0.08, 0.08, 0.08)
    line_set.linestyle.thickness = 1.0


def _setup_video_output(video_path: Path) -> None:
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    video_path.parent.mkdir(parents=True, exist_ok=True)


def _scene_center() -> mathutils.Vector:
    coords = []
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            coords.extend([obj.matrix_world @ mathutils.Vector(corner) for corner in obj.bound_box])
    if not coords:
        return mathutils.Vector((0, 0, 0.5))
    center = sum(coords, mathutils.Vector()) / len(coords)
    center.z = max(center.z, 0.4)
    return center


def _look_at(obj: bpy.types.Object, target: mathutils.Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


if __name__ == "__main__":
    main()

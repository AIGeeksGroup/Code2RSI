"""Render any authored USD animation in Isaac Sim without PhysX resimulation."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from .runtime import create_application
from .scene import SceneCase, discover_scenes, load_scene, playback_for
from .video import FrameCapture, VideoWriter, add_studio_lights


def normalize_camera_optics(camera, meters_per_unit):
    """Rescale sub-unit perspective optics for RTX while preserving projection."""
    attributes = [camera.GetFocalLengthAttr(), camera.GetHorizontalApertureAttr(),
                  camera.GetVerticalApertureAttr(), camera.GetHorizontalApertureOffsetAttr(),
                  camera.GetVerticalApertureOffsetAttr()]
    before = {a.GetName(): a.Get() for a in attributes}
    factor = 100.0 * meters_per_unit
    if (camera.GetProjectionAttr().Get() != "perspective"
            or not 0 < before["focalLength"] < 1 or factor <= 1):
        return {"applied": False, "before": before, "after": before, "factor": 1.0}
    for attr in attributes:
        default = attr.Get()
        samples = [(time, attr.Get(time)) for time in attr.GetTimeSamples()]
        attr.Set(default * factor)
        for time, value in samples:
            attr.Set(value * factor, time)
    return {"applied": True, "factor": factor, "before": before,
            "after": {a.GetName(): a.Get() for a in attributes},
            "reason": "RTX compatibility for sub-unit USD perspective optics",
            "preserves": "aperture/focal and offset/focal ratios; camera pose and animation"}


def restore_transmission(stage, materials):
    """Restore fully transmissive Blender materials using export metadata."""
    from pxr import Gf, Sdf, Tf, UsdShade
    overrides = []
    for source in materials:
        if source["transmission"] < 0.999:
            continue
        name = Tf.MakeValidIdentifier(source["name"])
        for prim in stage.Traverse():
            if not prim.IsA(UsdShade.Material) or prim.GetName() != name:
                continue
            material = UsdShade.Material(prim)
            shader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild("ReplayGlass"))
            shader.CreateIdAttr("mdlMaterial")
            shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
            shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(source["ior"])
            shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(source["roughness"])
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*source["color"]))
            shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
            material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            overrides.append({"material": str(prim.GetPath()), "shader": "OmniGlass", "source": source})
    return overrides


def render_scene(case: SceneCase, output: Path, app, context, timeline, *,
                 size=(1280, 720), camera=None, fps=None, start=None, end=None,
                 lighting="studio") -> Path:
    """Render one scene using an already running Kit application."""
    from pxr import UsdGeom
    if not context.open_stage(str(case.scene_path)):
        raise RuntimeError(f"Could not open {case.scene_path}")
    try:
        timeline.pause()
        for _ in range(8):
            app.update()
        stage = context.get_stage()
        playback = playback_for(stage, case.metadata, fps=fps, start=start, end=end)
        overrides = restore_transmission(stage, case.metadata.get("transmission_materials", []))
        if lighting == "studio":
            add_studio_lights(stage, "/World/ImportedReplayDome", "/World/ImportedReplayKey",
                              fill=700, key=250, angle=5)
        if camera is not None:
            camera_prim = stage.GetPrimAtPath(camera)
            if not camera_prim or not camera_prim.IsA(UsdGeom.Camera):
                raise ValueError(f"No USD camera at {camera}")
        else:
            cameras = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
            if not cameras:
                raise ValueError(f"No camera in {case.scene_path}; add a camera to the source scene")
            camera_prim = cameras[0]
        optics = normalize_camera_optics(UsdGeom.Camera(camera_prim), UsdGeom.GetStageMetersPerUnit(stage))
        for _ in range(3):
            app.update()
        video = output / "isaac_imported_replay.mp4"
        capture = FrameCapture(camera_prim.GetPath(), size, pause_timeline=True)
        writer = None
        try:
            writer = VideoWriter(video, playback.fps, size)
            for frame in range(playback.start, playback.end + 1):
                timeline.set_current_time(playback.seconds(frame))
                app.update()
                writer.append(capture.capture())
            writer.finish()
        finally:
            try:
                if writer is not None:
                    writer.finish(publish=False)
            finally:
                capture.close()
        manifest_path = output / "render_manifest.json"
        manifest_path.write_text(json.dumps({
            "case": case.name, "source_usd": str(case.scene_path),
            "source_model": case.metadata.get("source_model"),
            "mode": "Isaac Sim USD animation replay", "physics_resimulation": False,
            "material_overrides": overrides, "lighting": lighting,
            "fps": playback.fps, "frames": playback.end - playback.start + 1,
            "frame_start": playback.start, "frame_end": playback.end,
            "time_codes_per_second": playback.time_codes_per_second,
            "resolution": list(size), "camera": str(camera_prim.GetPath()),
            "camera_optics_adaptation": optics, "video": str(video),
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"RENDERED {case.name}: {playback.end - playback.start + 1} frames", flush=True)
        return manifest_path
    finally:
        context.close_stage()


def render_cases(cases: list[SceneCase], output: Path, *, batch=True, gui=False,
                 size=(1280, 720), **options) -> list[Path]:
    """Preflight outputs, then render all selected inputs in one Kit process."""
    if not cases:
        raise ValueError("Select at least one scene")
    if any(n <= 0 or n % 2 for n in size):
        raise ValueError("H.264 width and height must be positive even numbers")
    outputs = [Path(output) / case.name if batch else Path(output) for case in cases]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Each scene must have its own output directory")
    for directory in outputs:
        if any((directory / name).exists() for name in ("isaac_imported_replay.mp4", "render_manifest.json")):
            raise FileExistsError(f"Use a new render directory: {directory}")
    app = create_application(headless=not gui, hide_ui=not gui)
    try:
        import omni.timeline
        import omni.usd
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        results = []
        for case, directory in zip(cases, outputs):
            directory.mkdir(parents=True, exist_ok=True)
            try:
                results.append(render_scene(case, directory, app, context, timeline, size=size, **options))
            except Exception as exc:
                details = traceback.format_exc()
                (directory / "failure.json").write_text(json.dumps({
                    "case": case.name, "error_type": type(exc).__name__,
                    "error": str(exc), "traceback": details,
                }, indent=2) + "\n", encoding="utf-8")
                print(details, file=sys.stderr, flush=True)
                raise
        return results
    finally:
        app.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path, help="USD file or exported scene directory")
    source.add_argument("--input", type=Path, help="Root containing case directories")
    parser.add_argument("--case", action="append", help="Select a case directory (repeatable); defaults to discovery")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera", help="USD camera prim path; defaults to the first camera")
    parser.add_argument("--fps", type=float, help="Output FPS override")
    parser.add_argument("--start", type=int, help="First USD time code, inclusive")
    parser.add_argument("--end", type=int, help="Last USD time code, inclusive")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--lighting", choices=("studio", "source"), default="studio")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args(argv)
    if args.scene is not None and args.case:
        parser.error("--case is only used with --input")
    cases = [load_scene(args.scene)] if args.scene is not None else discover_scenes(args.input, args.case)
    render_cases(cases, args.output, batch=args.input is not None, gui=args.gui,
                 size=(args.width, args.height), camera=args.camera, fps=args.fps,
                 start=args.start, end=args.end, lighting=args.lighting)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

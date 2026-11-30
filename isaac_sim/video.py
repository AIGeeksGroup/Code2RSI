"""Presentation and MP4 capture; imported without starting Kit.

Capture follows the Isaac Sim 5.1 Replicator getting-started example.
Rendering uses zero timeline delta so recording does not advance physics.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class VideoWriter:
    """Stream RGB frames to FFmpeg and publish only a successfully closed MP4."""

    def __init__(self, path: Path, fps: float, size=(1280, 720)):
        self.path, self.size = path, size
        self.frames = 0
        self._closed = False
        if path.exists():
            raise FileExistsError(path)
        executable = shutil.which("ffmpeg")
        if executable is None:
            try:
                import imageio_ffmpeg
                executable = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError as exc:
                raise RuntimeError("Install ffmpeg or pip install imageio-ffmpeg") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pending = path.with_name(path.stem + ".partial.mp4")
        self._log = path.with_suffix(".ffmpeg.log").open("wb")
        try:
            self._process = subprocess.Popen([
                executable, "-y", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
                "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.pending),
            ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)
        except Exception:
            self._log.close()
            raise

    def append(self, rgba):
        import numpy as np
        frame = np.asarray(rgba)
        if self._closed or frame.shape[:2] != (self.size[1], self.size[0]):
            raise RuntimeError(f"Missing/wrong render frame: {frame.shape}")
        if frame.ndim != 3 or frame.shape[2] not in (3, 4) or frame.dtype != np.uint8:
            raise RuntimeError("RGB annotator must return uint8 RGB/RGBA")
        self._process.stdin.write(np.ascontiguousarray(frame[:, :, :3]).tobytes())
        self.frames += 1

    def finish(self, *, publish=True):
        if self._closed:
            return
        self._closed = True
        try:
            self._process.stdin.close()
            status = self._process.wait(timeout=60)
        except BaseException:
            self._process.kill()
            self._process.wait()
            raise
        finally:
            self._log.close()
        if publish:
            if status != 0 or self.frames == 0:
                raise RuntimeError(f"Video encoding failed; see {self.path.with_suffix('.ffmpeg.log')}")
            self.pending.replace(self.path)
        else:
            self.pending.unlink(missing_ok=True)


class FrameCapture:
    """Shared RGB capture for a USD camera; rendering never advances physics."""

    def __init__(self, camera_path, size=(1280, 720), *, pause_timeline=False):
        import carb
        import omni.replicator.core as rep
        self.rep, self.pause_timeline = rep, pause_timeline
        carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
        rep.orchestrator.set_capture_on_play(False)
        self.product = rep.create.render_product(str(camera_path), size)
        self.rgb = rep.annotators.get("rgb")
        self.rgb.attach(self.product)

    def capture(self):
        self.rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=self.pause_timeline)
        return self.rgb.get_data()

    def close(self):
        self.rgb.detach()
        self.product.destroy()


def add_studio_lights(stage, dome_path, key_path, *, fill=600, key=1800, angle=10):
    """Add the shared neutral fill/key setup with task-specific intensities."""
    from pxr import Gf, UsdGeom, UsdLux
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(fill)
    light = UsdLux.DistantLight.Define(stage, key_path)
    light.CreateIntensityAttr(key)
    light.CreateAngleAttr(angle)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, 20))


class Presentation:
    """Local USD lighting/materials, visual arm links and one fixed camera."""

    def __init__(self, stage, initial_state, size=(1280, 720)):
        from pxr import Gf, Sdf, UsdGeom, UsdShade
        self.Gf, self.UsdGeom = Gf, UsdGeom
        self.stage, self.links = stage, {}
        add_studio_lights(stage, "/World/StudioFill", "/World/StudioKey")

        def material(name, color, roughness=.65, metallic=0):
            mat = UsdShade.Material.Define(stage, "/World/Looks/"+name)
            shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return mat

        mats = {
            "garment": material("Cloth", (.035, .42, .65), .85),
            "bench": material("Table", (.60, .52, .40)),
            "base": material("Base", (.10, .14, .19), .4, .3),
            "basket": material("Basket", (.24, .29, .33)),
            "left_wrist": material("Left", (.88, .29, .09), .35, .2),
            "right_wrist": material("Right", (.16, .34, .68), .35, .2),
        }
        for name, mat in mats.items():
            prim = stage.GetPrimAtPath("/World/"+name)
            if prim:
                # Default render purpose; preserves garment's physics binding.
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
        floor = UsdGeom.Cube.Define(stage, "/World/StudioFloor")
        floor.CreateSizeAttr(1)
        floor.AddTranslateOp().Set(Gf.Vec3d(0, 1, -.06))
        floor.AddScaleOp().Set(Gf.Vec3f(200, 200, .1))
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
            material("Floor", (.18, .21, .25), .9))
        # These links show the source shoulder/elbow poses, with no collisions.
        for side in ("left", "right"):
            for segment in ("upper", "lower"):
                link = UsdGeom.Capsule.Define(stage, f"/World/VisualArms/{side}_{segment}")
                link.CreateRadiusAttr(.045)
                link.CreateAxisAttr("Z")
                UsdShade.MaterialBindingAPI.Apply(link.GetPrim()).Bind(mats[side+"_wrist"])
                self.links[side, segment] = (link, link.AddTranslateOp(), link.AddOrientOp())
        self.update(initial_state)
        camera = UsdGeom.Camera.Define(stage, "/World/PresentationCamera")
        camera.CreateFocalLengthAttr(40)
        camera.CreateHorizontalApertureAttr(36)
        camera.CreateVerticalApertureAttr(36*size[1]/size[0])
        camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 100))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(2.8, 4.1, 3.5),
                                     Gf.Vec3d(0, 1.0, .85), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
        self._capture = FrameCapture(camera.GetPath(), size)

    def update(self, state):
        from .contract import source_to_stage
        Gf = self.Gf
        for (side, segment), (link, position, orientation) in self.links.items():
            arm = state["arms"][side]
            start, end = (("shoulder", "elbow") if segment == "upper" else ("elbow", "wrist"))
            if start not in arm or end not in arm:
                self.UsdGeom.Imageable(link).MakeInvisible()
                continue
            a, b = Gf.Vec3d(*source_to_stage(arm[start])), Gf.Vec3d(*source_to_stage(arm[end]))
            delta = b-a
            link.GetHeightAttr().Set(max(delta.GetLength(), 1e-6))
            position.Set((a+b)*.5)
            if delta.GetLength() > 1e-6:
                orientation.Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), delta.GetNormalized()).GetQuat()))

    def capture(self):
        return self._capture.capture()

    def close(self):
        self._capture.close()

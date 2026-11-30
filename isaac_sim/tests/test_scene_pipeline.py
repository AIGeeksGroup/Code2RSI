"""Portable scene inputs, CLI routing and renderer lifecycle without Kit."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from isaac_sim.__main__ import main as cli
from isaac_sim.export_scene import export_blend
from isaac_sim.replay_scene import normalize_camera_optics, render_cases, render_scene
from isaac_sim.runtime import create_application
from isaac_sim.scene import discover_scenes, load_scene, playback_for


class SceneInputTest(unittest.TestCase):
    def test_discovers_unlisted_tasks_without_model_or_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, suffix in (("new_robot_task", ".usda"), ("new_collision", ".usd")):
                (root / name).mkdir()
                (root / name / f"scene{suffix}").write_text("#usda 1.0")
            (root / "unrelated").mkdir()
            cases = discover_scenes(root)
            self.assertEqual([c.name for c in cases], ["new_collision", "new_robot_task"])
            self.assertTrue(all(c.metadata == {} for c in cases))
            self.assertEqual(load_scene(root / "new_robot_task").name, "new_robot_task")
            with self.assertRaises(FileNotFoundError):
                discover_scenes(root, ["missing_task"])

    def test_reads_relative_manifest_scene_and_legacy_scene_usdc(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "custom.usda").touch()
            metadata = {"scene": "custom.usda", "case": "custom_task", "fps": 24,
                        "frame_start": 0, "frame_end": 5}
            (directory / "manifest.json").write_text(json.dumps(metadata))
            scene = load_scene(directory)
            self.assertEqual(scene.scene_path, (directory / "custom.usda").resolve())
            self.assertEqual(scene.metadata, metadata)
            self.assertEqual(scene.name, "custom_task")
            (directory / "manifest.json").write_text(json.dumps({"case": "B_04", "fps": 24}))
            (directory / "custom.usda").rename(directory / "scene.usdc")
            self.assertEqual(load_scene(directory).name, "B_04")

    def test_playback_uses_usd_time_codes_and_keeps_frame_zero(self):
        stage = Mock()
        stage.GetTimeCodesPerSecond.return_value = 60
        stage.GetFramesPerSecond.return_value = 30
        stage.GetStartTimeCode.return_value = 0
        stage.GetEndTimeCode.return_value = 120
        timing = playback_for(stage, {})
        self.assertEqual((timing.start, timing.end, timing.fps), (0, 120, 30))
        self.assertEqual(timing.seconds(60), 1.0)
        timing = playback_for(stage, {"fps": 24, "frame_start": 1, "frame_end": 5}, end=3)
        self.assertEqual((timing.start, timing.end, timing.fps), (1, 3, 24))
        self.assertEqual(timing.seconds(1), 1 / 60)
        for options in ({"fps": 0}, {"fps": float("nan")}, {"start": 10, "end": 0}):
            with self.assertRaises(ValueError):
                playback_for(stage, {}, **options)

    def test_cli_routes_both_workflows_without_importing_simulators(self):
        for command, module in (("export", "export_scene"), ("replay", "replay_scene"),
                                ("simulate", "run"), ("simulate-all", "run_all")):
            with self.subTest(command=command), patch(f"isaac_sim.{module}.main", return_value=0) as entry:
                self.assertEqual(cli([command, "--help"]), 0)
                entry.assert_called_once_with(["--help"])

    def test_kit_sees_only_program_name_and_argv_is_restored(self):
        argv = ["entry", "replay", "--scene", "task.usd"]
        def startup(settings):
            self.assertEqual(sys.argv, ["entry"])
            self.assertEqual(settings, {"headless": True})
            raise RuntimeError("startup failed")
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {
            "isaacsim": types.SimpleNamespace(SimulationApp=startup),
        }):
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                create_application(headless=True)
            self.assertIs(sys.argv, argv)


class ExportTest(unittest.TestCase):
    def test_any_blend_exports_a_loadable_case_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            blend = root / "new_task.blend"
            blend.write_bytes(b"source scene")
            output = root / "export"
            scene = types.SimpleNamespace(
                frame_start=0, frame_end=2, camera=None, objects=[],
                render=types.SimpleNamespace(fps=30, fps_base=1, resolution_x=640, resolution_y=480))
            def usd_export(**kwargs):
                Path(kwargs["filepath"]).write_bytes(b"test USD")
                return {"FINISHED"}
            wm = Mock()
            wm.usd_export.side_effect = usd_export
            bpy = types.SimpleNamespace(ops=types.SimpleNamespace(wm=wm),
                context=types.SimpleNamespace(scene=scene),
                data=types.SimpleNamespace(materials=[]), app=types.SimpleNamespace(version_string="test"))
            with patch.dict(sys.modules, {"bpy": bpy}):
                export_blend(blend, output)
                case = load_scene(output)
                self.assertEqual(case.name, "new_task")
                self.assertIsNone(case.metadata["source_model"])
                self.assertEqual(case.metadata["frame_start"], 0)
                self.assertEqual(blend.read_bytes(), b"source scene")
                self.assertFalse(wm.save_as_mainfile.called)
                with self.assertRaises(FileExistsError):
                    export_blend(blend, output)
                self.assertEqual(wm.usd_export.call_count, 1)


class RenderTest(unittest.TestCase):
    def setup_scene(self):
        stage = Mock()
        stage.GetTimeCodesPerSecond.return_value = 60
        stage.GetFramesPerSecond.return_value = 30
        stage.GetStartTimeCode.return_value = 0
        stage.GetEndTimeCode.return_value = 2
        camera = Mock()
        camera.GetPath.return_value = "/World/Camera"
        camera.IsA.return_value = True
        stage.Traverse.return_value = [camera]
        context = Mock()
        context.get_stage.return_value = stage
        return context

    def test_render_samples_exact_times_publishes_manifest_and_closes_resources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.usda").touch()
            case = load_scene(root)
            capture, writer, timeline = Mock(), Mock(), Mock()
            context = self.setup_scene()
            with patch.dict(sys.modules, {"pxr": types.SimpleNamespace(UsdGeom=Mock())}), \
                 patch("isaac_sim.replay_scene.restore_transmission", return_value=[]), \
                 patch("isaac_sim.replay_scene.normalize_camera_optics", return_value={}), \
                 patch("isaac_sim.replay_scene.FrameCapture", return_value=capture), \
                 patch("isaac_sim.replay_scene.VideoWriter", return_value=writer):
                manifest = render_scene(case, root, Mock(), context, timeline, lighting="source")
            self.assertEqual([call.args[0] for call in timeline.set_current_time.call_args_list], [0, 1/60, 2/60])
            self.assertEqual(writer.append.call_count, 3)
            self.assertEqual(json.loads(manifest.read_text())["frames"], 3)
            self.assertFalse(json.loads(manifest.read_text())["physics_resimulation"])
            capture.close.assert_called_once()
            context.close_stage.assert_called_once()

    def test_render_failure_aborts_video_and_does_not_publish_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.usda").touch()
            case = load_scene(root)
            capture, writer = Mock(), Mock()
            capture.capture.side_effect = RuntimeError("render failed")
            context = self.setup_scene()
            with patch.dict(sys.modules, {"pxr": types.SimpleNamespace(UsdGeom=Mock())}), \
                 patch("isaac_sim.replay_scene.restore_transmission", return_value=[]), \
                 patch("isaac_sim.replay_scene.normalize_camera_optics", return_value={}), \
                 patch("isaac_sim.replay_scene.FrameCapture", return_value=capture), \
                 patch("isaac_sim.replay_scene.VideoWriter", return_value=writer):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    render_scene(case, root, Mock(), context, Mock(), lighting="source")
            writer.finish.assert_called_once_with(publish=False)
            capture.close.assert_called_once()
            context.close_stage.assert_called_once()
            self.assertFalse((root / "render_manifest.json").exists())

    def test_output_preflight_happens_before_kit_startup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.usda").touch()
            case = load_scene(root)
            (root / "render_manifest.json").write_text("existing")
            with patch("isaac_sim.replay_scene.create_application") as startup:
                with self.assertRaises(FileExistsError):
                    render_cases([case], root, batch=False)
                with self.assertRaises(ValueError):
                    render_cases([case], root / "other", size=(1279, 720))
                startup.assert_not_called()

    def test_failure_is_saved_before_kit_shutdown(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.usda").touch()
            case = load_scene(root)
            output = root / "output"
            omni = types.ModuleType("omni")
            omni.timeline = types.ModuleType("omni.timeline")
            omni.usd = types.ModuleType("omni.usd")
            omni.timeline.get_timeline_interface = Mock()
            omni.usd.get_context = Mock()
            app = Mock()
            def close():
                failure = json.loads((output / "failure.json").read_text())
                self.assertEqual(failure["error"], "render failed")
            app.close.side_effect = close
            with patch.dict(sys.modules, {"omni": omni, "omni.timeline": omni.timeline, "omni.usd": omni.usd}), \
                 patch("isaac_sim.replay_scene.create_application", return_value=app), \
                 patch("isaac_sim.replay_scene.render_scene", side_effect=RuntimeError("render failed")), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    render_cases([case], output, batch=False)
            app.close.assert_called_once()

    def test_optics_rescale_default_and_animated_values_without_changing_ratios(self):
        class Attribute:
            def __init__(self, name, value):
                self.name, self.value, self.samples = name, value, {0: value, 2: value * 2}
            def GetName(self): return self.name
            def GetTimeSamples(self): return list(self.samples)
            def Get(self, time=None): return self.value if time is None else self.samples[time]
            def Set(self, value, time=None):
                if time is None: self.value = value
                else: self.samples[time] = value
        camera = Mock()
        attributes = []
        for name, value in (("FocalLength", .4), ("HorizontalAperture", .36),
                            ("VerticalAperture", .2), ("HorizontalApertureOffset", 0),
                            ("VerticalApertureOffset", 0)):
            attr = Attribute(name[0].lower() + name[1:], value)
            getattr(camera, f"Get{name}Attr").return_value = attr
            attributes.append(attr)
        camera.GetProjectionAttr.return_value.Get.return_value = "perspective"
        result = normalize_camera_optics(camera, 1)
        self.assertTrue(result["applied"])
        self.assertAlmostEqual(attributes[1].Get() / attributes[0].Get(), .9)
        self.assertAlmostEqual(attributes[0].Get(2), 80)
        self.assertFalse(normalize_camera_optics(camera, 1)["applied"])


if __name__ == "__main__":
    unittest.main()

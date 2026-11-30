import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from isaac_sim.contract import Case, cases_for_method, source_to_stage
from isaac_sim.runner import replay
from tools.isaac_sim.compare import compare
from isaac_sim.geometry import make_shirt
from isaac_sim.run_all import main as run_all
from tools.isaac_sim.validate import validate_trajectory


class ExecutionTest(unittest.TestCase):
    def case(self):
        case = cases_for_method("gpt6_astra_final")[0]
        trace = copy.deepcopy(case.trace)
        trace["states"] = trace["states"][:1]
        return Case(case.task,case.task_source,case.trace_path,case.trace_sha256,trace)

    def test_writes_before_backend_shutdown(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            class Backend:
                experiment_notes = ("Example task adapter",)
                def reset(self,*args): pass
                def step(self,command): return {"finite": 1.0}
                def close(self):
                    assert (output / "isaac_trajectory.json").is_file()
            replay(self.case(),Backend(),output)
            payload = json.loads((output / "isaac_trajectory.json").read_text())
            self.assertEqual(payload["experiment_notes"], ["Example task adapter"])

    def test_failure_closes_backend_and_does_not_publish_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            class Backend:
                closed = False
                def reset(self,*args): pass
                def step(self,command): return {"nan": float("nan")}
                def close(self): self.closed = True
            backend = Backend()
            with self.assertRaises(ValueError):
                replay(self.case(),backend,output)
            self.assertTrue(backend.closed)
            self.assertFalse((output / "isaac_trajectory.json").exists())

    def test_batch_uses_one_child_per_task_and_refuses_old_output(self):
        with tempfile.TemporaryDirectory() as directory:
            def child(cmd,**kwargs):
                output = Path(cmd[cmd.index("--out")+1])
                (output / "isaac_trajectory.json").write_text("{}")
                (output / "isaac_replay.mp4").write_bytes(b"mock-video")
            argv = ["run_all","--method","gpt6_astra_final","--out",directory]
            with patch("sys.argv",argv), patch("isaac_sim.run_all.subprocess.run",side_effect=child) as run:
                run_all()
                self.assertEqual(run.call_count,5)
                self.assertTrue(all(c.kwargs["check"] for c in run.call_args_list))
                self.assertEqual(len({c.args[0][c.args[0].index("--task")+1] for c in run.call_args_list}),5)
                with self.assertRaises(SystemExit):
                    run_all()
                self.assertEqual(run.call_count,5)

    def test_failure_record_survives_kit_terminating_during_close(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            class Backend:
                def reset(self, *args):
                    raise RuntimeError("scene initialization failed")
                def close(self):
                    raise SystemExit(0)  # Kit can terminate before traceback printing.
            with self.assertRaises(SystemExit):
                replay(self.case(), Backend(), output)
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["error_type"], "RuntimeError")
            self.assertIn("scene initialization failed", failure["traceback"])
            self.assertEqual(failure["completed_frames"], 0)
            self.assertFalse((output / "isaac_trajectory.json").exists())

    def test_compare_uses_nodes_and_rejects_different_actions(self):
        case = self.case()
        g = case.states[0]["garment"]
        nodes = make_shirt(source_to_stage(g["center"]),g["fold"]).points
        with tempfile.TemporaryDirectory() as directory:
            ip,bp = Path(directory)/"isaac.json",Path(directory)/"bullet.json"
            common = {"task":case.task,"fps":case.fps}
            i = {**common,"source_sha256":case.trace_sha256,
                 "frames":[{"frame":0,"motion_state":case.states[0],"observed":{"garment":{"node_positions":nodes}}}]}
            b = {**common,"frames":[{"frame":0,"motion_state":copy.deepcopy(case.states[0]),
                                    "garment":{"node_positions":nodes,"fold":{"leftSleeve":999}}}]}
            ip.write_text(json.dumps(i));bp.write_text(json.dumps(b))
            report = compare(case,ip,bp)
            self.assertEqual(report["node_distance_mean_m"],0)
            self.assertIsNone(report["task_success"])
            settle = {**copy.deepcopy(b["frames"][0]),"frame":1,"phase":"settle"}
            b["frames"].append(settle)
            bp.write_text(json.dumps(b))
            report = compare(case,ip,bp)
            self.assertEqual(report["compared_frames"],1)
            self.assertEqual(report["pybullet_settle_frames_not_compared"],1)
            self.assertFalse(report["post_settle_comparison_available"])
            del settle["phase"]
            bp.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError,"extra Bullet frames"):
                compare(case,ip,bp)
            b["frames"].pop()
            b["frames"][0]["motion_state"]["arms"]["left"]["grip"] = 1
            bp.write_text(json.dumps(b))
            with self.assertRaises(ValueError):
                compare(case,ip,bp)

    def test_nonfinite_command_rejected(self):
        with self.assertRaises(ValueError):
            source_to_stage((0,math.inf,0))

    def test_validator_rejects_frozen_mesh_and_wrong_hash(self):
        case = self.case()
        g = case.states[0]["garment"]
        nodes = make_shirt(source_to_stage(g["center"]),g["fold"]).points
        data = {"schema":"agenticwm-isaac-sim-replay-v2", "backend":"isaac_sim",
                "observed_up_axis":"Z", "units":"m", "task":case.task,
                "source_sha256":case.trace_sha256,"fps":case.fps,
                "frames":[{"frame":0,"motion_state":case.states[0],
                    "observed":{"garment":{"node_positions":nodes,
                        "attached":{"left":0,"right":0},
                        "attachment_errors_m":{"left":0.0,"right":0.0}}}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"trajectory.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"unchanged"):
                validate_trajectory(case,path)
            data["frames"][0]["observed"]["garment"]["node_positions"] = [
                (p[0],p[1],p[2]-.01) for p in nodes]
            path.write_text(json.dumps(data))
            self.assertIsNone(validate_trajectory(case,path)["task_success"])
            data["source_sha256"] = "wrong"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"hash"):
                validate_trajectory(case,path)

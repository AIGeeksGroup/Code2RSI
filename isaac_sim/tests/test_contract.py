import json
import tempfile
import unittest
from pathlib import Path

from isaac_sim.contract import cases_for_method, load_case, source_to_stage, task_ids
from isaac_sim.runner import replay


class ContractTest(unittest.TestCase):
    def test_saved_five_tasks_are_discovered(self):
        self.assertEqual(len(task_ids()), 5)

    def test_source_axis_mapping(self):
        self.assertEqual(source_to_stage((1, 2, 3)), (1.0, 3.0, 2.0))

    def test_saved_method_has_one_trace_for_each_registered_task(self):
        cases = cases_for_method("gpt6_astra_final")
        self.assertEqual(tuple(case.task for case in cases), task_ids())
        self.assertTrue(all(case.trace_path.name == "trace.json" for case in cases))

    def test_runner_uses_same_commands_and_records_observations(self):
        class Backend:
            def __init__(self):
                self.commands = []
                self.closed = False

            def reset(self, scene, initial_state, fps):
                self.fps = fps

            def step(self, command):
                self.commands.append(command)
                return {"wrist": command["arms"]["left"]["wrist"]}

            def close(self):
                self.closed = True

        state = {
            "frame": 0,
            "arms": {
                side: {"wrist": [0, 1, 2], "grip": 0}
                for side in ("left", "right")
            },
            "garment": {"center": [0, 1, 2], "fold": {}},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "trace.json"
            path.write_text(json.dumps({
                "units": "m", "up_axis": "Y", "fps": 30,
                "set": {}, "states": [state],
            }), encoding="utf-8")
            case = load_case(task_ids()[0], path)
            backend = Backend()
            trajectory = json.loads(replay(case, backend, root / "out").read_text())
            self.assertEqual(backend.commands, [state])
            self.assertTrue(backend.closed)
            self.assertEqual(trajectory["frames"][0]["observed"]["wrist"], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

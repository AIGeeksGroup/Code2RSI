import ast
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from isaac_sim.geometry import make_shirt, measure_shape, select_patch
from isaac_sim.garment import IsaacGarment
from isaac_sim.contract import ROOT, cases_for_method, source_to_stage


class GeometryTest(unittest.TestCase):
    def test_topology_matches_pybullet_generator_without_importing_simulator(self):
        source = ast.parse((ROOT / "physical/backend/garment.py").read_text())
        fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "make_tshirt_mesh")
        namespace = {"Path": Path}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "<reference geometry>", "exec"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shirt.obj"
            for folded in (False, True):
                namespace["make_tshirt_mesh"](path, folded_sleeves=folded)
                lines = path.read_text().splitlines()
                points = [tuple(map(float, l.split()[1:])) for l in lines if l.startswith("v ")]
                faces = [tuple(int(i)-1 for i in l.split()[1:]) for l in lines if l.startswith("f ")]
                mesh = make_shirt((0,0,0), {"leftSleeve": int(folded), "rightSleeve": int(folded)})
                self.assertEqual(len(points), 437)
                self.assertEqual([set(f) for f in faces], [set(f) for f in mesh.triangles])
                self.assertLess(max(math.dist(a,b) for a,b in zip(points,mesh.points)), 1e-6)

    def test_five_initial_states_have_connected_nondegenerate_mesh(self):
        for case in cases_for_method("gpt6_astra_final"):
            g = case.states[0]["garment"]
            mesh = make_shirt(source_to_stage(g["center"]), g["fold"])
            seen = {0}
            for _ in range(len(mesh.points)):
                previous = len(seen)
                for f in mesh.triangles:
                    if seen.intersection(f):
                        seen.update(f)
                if previous == len(seen):
                    break
            self.assertEqual(len(seen), len(mesh.points), case.task)

    def test_cuffs_exist_at_first_sleeve_closure(self):
        for case in cases_for_method("gpt6_astra_final"):
            if case.task not in ("fold_left_sleeve", "fold_right_sleeve"):
                continue
            side = "left" if "left" in case.task else "right"
            g = case.states[0]["garment"]
            mesh = make_shirt(source_to_stage(g["center"]), g["fold"])
            state = next(s for s in case.states if s["arms"][side]["grip"] >= .5)
            nodes = select_patch(mesh.points, mesh.triangles, source_to_stage(state["arms"][side]["wrist"]))
            self.assertTrue(set(nodes).intersection(mesh.groups[side+"_cuff"]))

    def test_initial_fold_is_independent_and_rest_stays_flat(self):
        flat = make_shirt((0,0,0), {})
        left = make_shirt((0,0,0), {"leftSleeve": 1})
        self.assertEqual(left.rest, flat.rest)
        metrics = measure_shape(left,left.points)
        self.assertAlmostEqual(metrics["left_cuff_inward"], 1)
        self.assertAlmostEqual(metrics["right_cuff_inward"], 0)

    def test_vertical_sleeve_not_reported_as_complete_fold(self):
        mesh = make_shirt((0,0,0), {"leftSleeve": .5})
        metrics = measure_shape(mesh,mesh.points)
        self.assertAlmostEqual(metrics["left_cuff_inward"], .5)
        self.assertGreater(metrics["left_cuff_height_m"], .49)

    def test_patch_excludes_remote_and_owned_nodes(self):
        points = ((0,0,0), (.02,0,0), (0,.02,0), (9,0,0), (0,0,.02))
        triangles = ((0,1,2),(1,2,3))
        nodes = select_patch(points,triangles,(0,0,0),occupied=(4,))
        self.assertEqual(set(nodes), {0,1,2})
        self.assertFalse(select_patch(points,triangles,(5,5,5)))

    def test_invalid_measurement_is_rejected(self):
        mesh = make_shirt((0,0,0), {})
        with self.assertRaises(ValueError):
            measure_shape(mesh, [])
        points = list(mesh.points)
        points[0] = (float("nan"),0,0)
        with self.assertRaises(ValueError):
            measure_shape(mesh, points)

    def test_attachment_uses_current_positions_and_release_is_independent(self):
        garment = IsaacGarment.__new__(IsaacGarment)
        garment.geometry = make_shirt((0,0,0), {})
        moved = tuple((p[0],p[1],p[2]+.5) for p in garment.geometry.points)
        garment.points = lambda: moved
        garment._attached_nodes = {"left": (), "right": ()}
        garment._local_points = {"left": (), "right": ()}
        garment._attachments = {}
        garment._grasp_records = {}
        garment.stage = Mock()
        garment.mesh = Mock()
        garment.Gf = Mock()
        garment.Gf.Vec3f = lambda *p: p
        with patch("isaac_sim.garment.set_attribute") as setter:
            nodes = garment.attach("left","/World/left_wrist",(-.92,0,.5))
            self.assertTrue(nodes)
            values = next(call.args[2] for call in setter.call_args_list
                          if call.args[1] == "omniphysics:localPositionsSrc1")
            self.assertTrue(all(abs(p[2]) < 1e-9 for p in values))
            garment.attach("right","/World/right_wrist",(.92,0,.5))
            garment.release("left")
            self.assertFalse(garment._attached_nodes["left"])
            self.assertTrue(garment._attached_nodes["right"])

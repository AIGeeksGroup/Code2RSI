"""Isaac Sim rigid scene backend for the shared motion contract.

The Isaac Sim application is created before importing any Kit or USD modules.
This module stays importable in the ordinary development environment.
"""

from __future__ import annotations

import math
from typing import Any

from .contract import source_to_stage
from .garment import IsaacGarment


class IsaacSimBackend:
    """Run one Z-up rigid work cell with two independently commanded wrists.

    The backend builds the shared rigid work cell and a PhysX surface
    deformable garment. ``step`` reports values read back from the USD stage;
    authored fold controls are retained only as input metadata.
    """

    experiment_notes = (
        "Kinematic wrist proxy; no articulated robot dynamics.",
        "Self-collision enabled; no Bullet torso pins or table support forces.",
        "Geometric diagnostics are not calibrated task-success metrics.",
        "Requires physics_smoke on the same Isaac installation.",
    )

    def __init__(self, *, headless: bool = True, substeps: int = 16,
                 grasp_policy: str = "finite_patch", max_edge_ratio: float = 1.3) -> None:
        if substeps < 1:
            raise ValueError("substeps must be positive")
        if grasp_policy not in ("legacy", "finite_patch"):
            raise ValueError("Unknown grasp policy")
        if not math.isfinite(max_edge_ratio) or (max_edge_ratio != 0 and max_edge_ratio <= 1):
            raise ValueError("max_edge_ratio must be >1, or 0 to disable the diagnostic guard")
        self._grasp_policy = grasp_policy
        self._max_edge_ratio = max_edge_ratio
        try:
            from .runtime import create_application
            self._app = create_application(headless=headless)
        except ImportError as exc:
            raise RuntimeError(
                "Isaac Sim is unavailable; run this backend with the Python "
                "environment supplied by an Isaac Sim installation"
            ) from exc
        try:
            import carb
            import omni.usd
            from isaacsim.core.api import World
            from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
        except Exception:
            self._app.close()
            raise
        self._World = World
        self._usd_context = omni.usd.get_context()
        self._Gf = Gf
        self._UsdGeom = UsdGeom
        self._UsdPhysics = UsdPhysics
        self._PhysxSchema = PhysxSchema
        self._UsdShade = UsdShade
        self._headless = headless
        # Readback below uses USD, so Fabric-only output must not hide motion.
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateVelocitiesToUsd", True)
        settings.set_bool("/physics/fabricEnabled", False)
        self._substeps = substeps
        self._world: Any | None = None
        self._wrist_ops: dict[str, Any] = {}
        self._wrist_paths: dict[str, str] = {}
        self._garment: IsaacGarment | None = None
        self._grasped: set[str] = set()
        self._closed = False
        self._previous_positions: dict[str, tuple] = {}
        self._presentation = None
        self._video = None
        self._last_rgb = None

    def _cube(
        self,
        path: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        *,
        kinematic: bool,
    ) -> Any:
        # Keep actor local coordinates in metres (no inherited collider scale).
        root = self._UsdGeom.Xform.Define(self._stage, path)
        translate = root.AddTranslateOp()
        translate.Set(self._Gf.Vec3d(*center))
        cube = self._UsdGeom.Cube.Define(self._stage, path + "/collider")
        cube.CreateSizeAttr(1.0)
        xform = self._UsdGeom.Xformable(cube.GetPrim())
        xform.AddScaleOp().Set(self._Gf.Vec3f(*size))
        self._UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if kinematic:
            rigid = self._UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
            rigid.CreateKinematicEnabledAttr(True)
        return translate

    def reset(self, scene: dict[str, Any], initial_state: dict[str, Any], fps: float) -> None:
        if self._closed:
            raise RuntimeError("backend is closed")
        if self._world is not None:
            raise RuntimeError("create a fresh backend for each independent episode")
        self._world = self._World(
            physics_dt=1.0 / (fps * self._substeps),
            rendering_dt=1.0 / fps,
            stage_units_in_meters=1.0,
        )
        self._stage = self._usd_context.get_stage()
        if self._stage is None:
            raise RuntimeError("Isaac Sim did not create a USD stage")
        self._UsdGeom.SetStageUpAxis(self._stage, self._UsdGeom.Tokens.z)
        scenes = [p for p in self._stage.Traverse() if p.IsA(self._UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError("expected one physics scene")
        scene_api = self._PhysxSchema.PhysxSceneAPI.Apply(scenes[0])
        scene_api.CreateEnableGPUDynamicsAttr(True)
        scene_api.CreateBroadphaseTypeAttr("GPU")
        physics_scene = self._UsdPhysics.Scene(scenes[0])
        physics_scene.CreateGravityDirectionAttr(self._Gf.Vec3f(0, 0, -1))
        physics_scene.CreateGravityMagnitudeAttr(9.81)
        self._UsdGeom.Xform.Define(self._stage, "/World/attachments")
        for name, box in scene.items():
            if not name.replace("_", "").isalnum() or not isinstance(box, dict):
                raise ValueError(f"unsupported scene object {name!r}")
            center = source_to_stage(box["center"])
            size = source_to_stage(box["size"])
            self._cube(f"/World/{name}", center, size, kinematic=False)
        for side in ("left", "right"):
            wrist = source_to_stage(initial_state["arms"][side]["wrist"])
            self._previous_positions[side] = wrist
            self._wrist_paths[side] = f"/World/{side}_wrist"
            self._wrist_ops[side] = self._cube(
                self._wrist_paths[side], wrist, (0.10, 0.09, 0.07),
                kinematic=True,
            )
        garment_center = source_to_stage(initial_state["garment"]["center"])
        self._garment = IsaacGarment.create(
            self._stage,
            self._Gf,
            self._UsdGeom,
            self._PhysxSchema,
            UsdPhysics=self._UsdPhysics,
            UsdShade=self._UsdShade,
            center=garment_center,
            initial_fold=initial_state["garment"].get("fold", {}),
            initial_yaw=float(initial_state["garment"].get("yaw", 0.0)),
            grasp_policy=self._grasp_policy,
        )
        self._world.reset()

    def step(self, command: dict[str, Any]) -> dict[str, Any]:
        if self._world is None:
            raise RuntimeError("call reset before step")
        targets = {s: source_to_stage(command["arms"][s]["wrist"]) for s in self._wrist_ops}
        for side in self._wrist_ops:
            closing = float(command["arms"][side]["grip"]) >= 0.5
            if not closing and side in self._grasped:
                assert self._garment is not None
                self._garment.release(side)
                self._grasped.remove(side)
        for tick in range(self._substeps):
            alpha = (tick + 1) / self._substeps
            for side, op in self._wrist_ops.items():
                position = tuple(self._previous_positions[side][a] +
                                 alpha*(targets[side][a]-self._previous_positions[side][a])
                                 for a in range(3))
                op.Set(self._Gf.Vec3d(*position))
                if float(command["arms"][side]["grip"]) >= 0.5 and side not in self._grasped:
                    if self._garment.attach(side, self._wrist_paths[side], position):
                        self._grasped.add(side)
            self._world.step(render=False)
        self._previous_positions = targets
        if not self._headless:
            self._world.render()
        observed = {}
        for side, op in self._wrist_ops.items():
            value = op.Get()
            observed[side] = {
                "position": [float(value[i]) for i in range(3)],
                "position_kind": "kinematic_target_usd_readback",
                "grip_command": float(command["arms"][side]["grip"]),
            }
        garment = self._garment.observe({s:o["position"] for s,o in observed.items()})
        if self._max_edge_ratio and garment.strain["max_edge_ratio"] > self._max_edge_ratio:
            raise RuntimeError(
                f"Excessive cloth extension at frame {command['frame']}: "
                f"edge ratio {garment.strain['max_edge_ratio']:.3f} exceeds diagnostic limit "
                f"{self._max_edge_ratio:.3f}. Check grasped material and action feasibility. "
                "This limit is a replay guard, not a calibrated material failure criterion.")
        return {
            "rigid": {"wrists": observed},
            "garment": garment.to_dict() if garment is not None else None,
            "cloth_schema_configured": True,
            "runtime_validation": "requires_separate_physics_smoke_test",
            "execution_config": {"grasp_policy": self._grasp_policy,
                                 "max_edge_ratio_guard": self._max_edge_ratio},
        }

    def close(self) -> None:
        if not self._closed:
            try:
                if self._video is not None:
                    self._video.finish(publish=False)
                if self._presentation is not None:
                    self._presentation.close()
            finally:
                self._closed = True
                self._app.close()

    def start_video(self, output, initial_state, fps):
        from .video import Presentation, VideoWriter
        self._video = VideoWriter(output / "isaac_replay.mp4", fps)
        self._presentation = Presentation(self._stage, initial_state)
        self._video_fps, self._video_output = fps, output
        self.capture_video(initial_state)
        from PIL import Image
        Image.fromarray(self._last_rgb[:, :, :3]).save(output / "start.png")
        for _ in range(max(0, round(fps*.5)-1)):
            self._video.append(self._last_rgb)

    def capture_video(self, state):
        self._presentation.update(state)
        self._last_rgb = self._presentation.capture().copy()
        self._video.append(self._last_rgb)

    def finish_video(self):
        from PIL import Image
        Image.fromarray(self._last_rgb[:, :, :3]).save(self._video_output / "final.png")
        # A still hold gives viewers time to see the result; no physics steps.
        for _ in range(round(self._video_fps)):
            self._video.append(self._last_rgb)
        self._video.finish()

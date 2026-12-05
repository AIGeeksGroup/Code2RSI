from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pybullet as p
import pybullet_data


@dataclass(frozen=True)
class Camera:
    target: tuple[float, float, float]
    distance: float = 1.5
    yaw: float = 45.0
    pitch: float = -35.0
    fov: float = 52.0


class PyBulletSimulation:

    def __init__(
        self,
        *,
        gui: bool = False,
        time_step: float = 1.0 / 240.0,
        camera: Camera | None = None,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.time_step = float(time_step)
        self.camera = camera or Camera((0.5, 0.0, 0.25))
        self.width = int(width)
        self.height = int(height)
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("PyBullet failed to create a physics client")
        self._closed = False
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.resetSimulation(physicsClientId=self.client)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.time_step, physicsClientId=self.client)
        p.setRealTimeSimulation(0, physicsClientId=self.client)
        p.setPhysicsEngineParameter(
            deterministicOverlappingPairs=1,
            numSolverIterations=120,
            physicsClientId=self.client,
        )
        p.loadURDF("plane.urdf", physicsClientId=self.client)

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            p.stepSimulation(physicsClientId=self.client)

    def add_box(
        self,
        position: Sequence[float],
        half_extents: Sequence[float],
        color: Sequence[float],
        *,
        mass: float = 0.0,
    ) -> int:
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=self.client,
        )
        return int(
            p.createMultiBody(
                baseMass=mass,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=position,
                physicsClientId=self.client,
            )
        )

    def add_goal_marker(
        self,
        position: Sequence[float],
        color: Sequence[float],
        *,
        radius: float = 0.10,
    ) -> int:
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=0.006,
            rgbaColor=color,
            physicsClientId=self.client,
        )
        return int(
            p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=visual,
                basePosition=(position[0], position[1], position[2]),
                physicsClientId=self.client,
            )
        )

    def render(self) -> np.ndarray:
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self.camera.target,
            distance=self.camera.distance,
            yaw=self.camera.yaw,
            pitch=self.camera.pitch,
            roll=0.0,
            upAxisIndex=2,
        )
        projection = p.computeProjectionMatrixFOV(
            fov=self.camera.fov,
            aspect=self.width / self.height,
            nearVal=0.02,
            farVal=20.0,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            self.width,
            self.height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client,
        )
        return np.asarray(rgba, dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3]

    def close(self) -> None:
        if not self._closed:
            p.disconnect(physicsClientId=self.client)
            self._closed = True

    def __enter__(self) -> "PyBulletSimulation":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


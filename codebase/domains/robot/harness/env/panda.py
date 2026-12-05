from __future__ import annotations

import math
from collections.abc import Sequence

import pybullet as p

from simulation import PyBulletSimulation
from video import VideoRecorder


class PandaController:
    HOME = (0.0, -0.45, 0.0, -2.30, 0.0, 1.90, 0.78)

    def __init__(self, sim: PyBulletSimulation, base_position: Sequence[float] = (0, 0, 0)) -> None:
        self.sim = sim
        self.body = int(
            p.loadURDF(
                "franka_panda/panda.urdf",
                basePosition=base_position,
                useFixedBase=True,
                physicsClientId=sim.client,
            )
        )
        self.arm_joints: list[int] = []
        self.finger_joints: list[int] = []
        self.ee_link = -1
        for index in range(p.getNumJoints(self.body, physicsClientId=sim.client)):
            info = p.getJointInfo(self.body, index, physicsClientId=sim.client)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            if info[2] == p.JOINT_REVOLUTE and len(self.arm_joints) < 7:
                self.arm_joints.append(index)
            if "finger_joint" in joint_name:
                self.finger_joints.append(index)
            if link_name == "panda_grasptarget":
                self.ee_link = index
        if len(self.arm_joints) != 7 or self.ee_link < 0:
            raise RuntimeError("Unexpected Franka Panda joint layout in pybullet_data")
        for joint, value in zip(self.arm_joints, self.HOME):
            p.resetJointState(self.body, joint, value, physicsClientId=sim.client)
        self.set_gripper(0.04)
        self.orientation = p.getQuaternionFromEuler((math.pi, 0.0, 0.0))
        self.sim.step(60)

    def set_gripper(self, opening: float) -> None:
        target = max(0.0, min(0.04, float(opening)))
        for joint in self.finger_joints:
            p.setJointMotorControl2(
                self.body,
                joint,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=40.0,
                physicsClientId=self.sim.client,
            )

    def move_to(
        self,
        target: Sequence[float],
        recorder: VideoRecorder,
        *,
        steps: int = 90,
        capture_every: int = 4,
    ) -> None:
        state = p.getLinkState(
            self.body,
            self.ee_link,
            computeForwardKinematics=True,
            physicsClientId=self.sim.client,
        )
        start = state[4]
        for step in range(steps):
            ratio = (step + 1) / steps
            ratio = ratio * ratio * (3.0 - 2.0 * ratio)
            position = tuple(start[i] + (float(target[i]) - start[i]) * ratio for i in range(3))
            joints = p.calculateInverseKinematics(
                self.body,
                self.ee_link,
                position,
                self.orientation,
                maxNumIterations=100,
                residualThreshold=1e-5,
                physicsClientId=self.sim.client,
            )
            for joint, value in zip(self.arm_joints, joints[:7]):
                p.setJointMotorControl2(
                    self.body,
                    joint,
                    p.POSITION_CONTROL,
                    targetPosition=value,
                    force=240.0,
                    positionGain=0.18,
                    velocityGain=1.0,
                    physicsClientId=self.sim.client,
                )
            self.sim.step()
            if step % capture_every == 0:
                recorder.add(self.sim.render())

    def actuate_gripper(
        self,
        opening: float,
        recorder: VideoRecorder,
        *,
        steps: int = 45,
        capture_every: int = 3,
    ) -> None:
        self.set_gripper(opening)
        for step in range(steps):
            self.sim.step()
            if step % capture_every == 0:
                recorder.add(self.sim.render())

    def attach(self, body: int) -> int:
        link_state = p.getLinkState(
            self.body,
            self.ee_link,
            computeForwardKinematics=True,
            physicsClientId=self.sim.client,
        )
        child_position, child_orientation = p.getBasePositionAndOrientation(
            body, physicsClientId=self.sim.client
        )
        inverse_position, inverse_orientation = p.invertTransform(link_state[4], link_state[5])
        relative_position, relative_orientation = p.multiplyTransforms(
            inverse_position,
            inverse_orientation,
            child_position,
            child_orientation,
        )
        return int(
            p.createConstraint(
                self.body,
                self.ee_link,
                body,
                -1,
                p.JOINT_FIXED,
                (0, 0, 0),
                relative_position,
                (0, 0, 0),
                parentFrameOrientation=relative_orientation,
                childFrameOrientation=(0, 0, 0, 1),
                physicsClientId=self.sim.client,
            )
        )

    def detach(self, constraint: int) -> None:
        p.removeConstraint(constraint, physicsClientId=self.sim.client)

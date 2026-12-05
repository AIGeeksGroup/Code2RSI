"""Replay one policy and sample RGB + visible dynamic masks on physics time."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import pybullet as p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy', type=Path, required=True)
    ap.add_argument('--task', type=Path, required=True)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(args.runtime))
    from generated_runtime import TrackedSimulation, setup, measure
    from simulation import Camera
    from video import VideoRecorder

    spec = json.loads(args.task.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    stride, width, height = 24, 640, 480
    horizon = spec['max_steps'] + 120
    timeline = np.arange(0, horizon + 1, stride, dtype=np.int64)
    rgb, masks = [], []
    dynamic = []
    camera = Camera(**spec['camera'])

    class SampledSimulation(TrackedSimulation):
        def sample(self):
            view = p.computeViewMatrixFromYawPitchRoll(camera.target, camera.distance,
                        camera.yaw, camera.pitch, 0, 2)
            projection = p.computeProjectionMatrixFOV(camera.fov, width/height, 0.02, 20.)
            _, _, rgba, _, segmentation = p.getCameraImage(width, height,
                viewMatrix=view, projectionMatrix=projection, renderer=p.ER_TINY_RENDERER,
                flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=self.client)
            rgb.append(np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy())
            seg = np.asarray(segmentation, dtype=np.int64).reshape(height, width)
            body = seg & ((1 << 24) - 1)
            link = (seg >> 24) - 1
            mask = np.zeros((height, width), dtype=bool)
            for bid, lid in dynamic:
                mask |= (seg >= 0) & (body == bid) & (link == lid)
            masks.append(np.packbits(mask, axis=-1))

        def step(self, count=1):
            for _ in range(count):
                super().step()
                if self.active and self.steps % stride == 0:
                    self.sample()

        def render(self):
            if rgb and self.camera == camera:
                return rgb[-1]
            return super().render()

    class IgnoredRecorder:
        path = args.out / 'render.mp4'
        @property
        def frame_count(self):
            return len(rgb)
        def add(self, frame):
            pass
        def hold(self, frame, frames=15):
            pass

    error = None
    with SampledSimulation(spec, camera=camera, width=width, height=height) as sim:
        robot, bodies = setup(sim, spec)
        for i in range(p.getNumBodies(physicsClientId=sim.client)):
            bid = p.getBodyUniqueId(i, physicsClientId=sim.client)
            if p.getDynamicsInfo(bid, -1, physicsClientId=sim.client)[0] > 0:
                dynamic.append((bid, -1))
            moving = set()
            for lid in range(p.getNumJoints(bid, physicsClientId=sim.client)):
                info = p.getJointInfo(bid, lid, physicsClientId=sim.client)
                if info[2] != p.JOINT_FIXED or info[16] in moving:
                    moving.add(lid)
                    dynamic.append((bid, lid))
        def observe():
            entries = []
            for i in range(p.getNumBodies(physicsClientId=sim.client)):
                bid = p.getBodyUniqueId(i, physicsClientId=sim.client)
                entries.append(dict(body_id=bid,
                    position=list(p.getBasePositionAndOrientation(bid, physicsClientId=sim.client)[0]),
                    shapes=[dict(type={p.GEOM_BOX:'box', p.GEOM_CYLINDER:'cylinder'}.get(v[2], 'other'),
                                 color=list(v[7])) for v in p.getVisualShapeData(bid, physicsClientId=sim.client)]))
            return entries
        ctx = SimpleNamespace(sim=SimpleNamespace(client=sim.client, time_step=sim.time_step),
            robot=robot, bodies=bodies, recorder=IgnoredRecorder(), step=sim.step, observe=observe)
        sim.active = True
        sim.sample()
        try:
            module_spec = importlib.util.spec_from_file_location('replayed_policy', args.policy)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            solve = module.SOLVERS[spec.get('family', spec['task_name'])](spec) if args.reference else module.solve
            solve(ctx)
        except Exception:
            error = traceback.format_exc()
        sim.spec = dict(spec, max_steps=sim.steps + 120)
        if sim.mobile is not None:
            p.resetBaseVelocity(sim.mobile, [0,0,0], [0,0,0], physicsClientId=sim.client)
        sim.step(120)
        result = measure(sim, spec, bodies)
        result.update(error=error, simulation_steps=sim.steps)
        if error:
            result['success'] = False
        if args.reference:
            checks = getattr(ctx, 'grasp_checks', [])
            result['grasp_checks'] = checks
            if not checks or not all(c['bilateral_contact'] for c in checks):
                raise RuntimeError('Reference has no verified bilateral grasps')
        sampled_steps = sim.steps - sim.steps % stride
        if sim.steps % stride:
            sim.sample()
            last_rgb, last_mask = rgb.pop(), masks.pop()
        else:
            last_rgb, last_mask = rgb[-1], masks[-1]
        observed_frames = len(rgb)
        while len(rgb) < len(timeline):
            rgb.append(last_rgb)
            masks.append(last_mask)
        if len(rgb) != len(timeline):
            raise RuntimeError('Replay exceeded the fixed evaluation horizon')
    np.savez_compressed(args.out/'frames.npz', rgb=np.stack(rgb), mask=np.stack(masks),
        steps=timeline, times=timeline / 240., shape=np.array([len(rgb),height,width]))
    with VideoRecorder(args.out/'render.mp4', fps=10) as writer:
        for frame in rgb:
            writer.add(frame)
    metadata = dict(protocol='pybullet-visual-v1', task=spec['task_name'], task_spec=spec,
        width=width, height=height, physics_hz=240, sample_every_steps=stride,
        frames=len(timeline), horizon_steps=horizon, observed_frames=observed_frames,
        last_regular_sample_step=sampled_steps,
        padding='freeze terminal state after 120 settling steps',
        mask_scope='all articulated moving links and dynamic rigid bodies; static occluders retained',
        dynamic_parts=dynamic, result=result)
    (args.out/'capture.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(dict(task=spec['task_name'], success=result['success'], error=bool(error), frames=len(rgb))), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Execute a generated PyBullet scene and render it, without task-specific geometry."""
import argparse
import json
import os
from pathlib import Path
import runpy
import traceback
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import pybullet as p
import pybullet_data

try:
    from .softbody_mesh import prepare_surface
except ImportError:
    from softbody_mesh import prepare_surface


def render_program(code_path, config, out):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Rendering requires a Slurm allocation; submit with sbatch --gpus=0.')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    width, height = config['width'], config['height']
    fps, count = config['fps'], config['frames']
    substeps = max(1, int(np.ceil(600 / fps)))
    dt = 1 / (fps * substeps)
    keys = sorted({0, count // 2, count - 1, *config.get('keyframes', [])})
    if any(not isinstance(k, int) or not 0 <= k < count for k in keys):
        raise ValueError('keyframes must be integer frame indices inside the video')
    cid = p.connect(p.DIRECT)
    if cid < 0:
        raise RuntimeError('PyBullet DIRECT connection failed')
    ctx = dict(p=p, client_id=cid, assets_dir=config.get('assets_dir'), output_dir=str(out),
               width=width, height=height, fps=fps, frames=count, dt=dt,
               duration=(count - 1) / fps, state={})
    started = time.monotonic()
    original_load_soft_body = p.loadSoftBody
    mesh_repairs = []
    if config.get('soft_mesh_mode', 'validate'):
        def load_soft_body(fileName, *args, **kwargs):
            prepared, repair = prepare_surface(fileName, config.get('soft_mesh_mode', 'validate'))
            if repair:
                mesh_repairs.append(repair)
                (out / 'mesh_repairs.json').write_text(json.dumps(mesh_repairs, indent=2) + '\n')
            return original_load_soft_body(str(prepared), *args, **kwargs)
        p.loadSoftBody = load_soft_body
    def progress(phase, completed=0):
        payload = dict(phase=phase, completed_frames=completed, total_frames=count,
                       elapsed_s=round(time.monotonic() - started, 1), updated=time.time())
        temporary = out / 'render_progress.json.tmp'
        temporary.write_text(json.dumps(payload) + '\n')
        temporary.replace(out / 'render_progress.json')
        print(f'{phase}: {completed}/{count} frames, elapsed={payload["elapsed_s"]}s', flush=True)

    progress('building scene')
    try:
        p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD, physicsClientId=cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(dt, physicsClientId=cid)
        program = runpy.run_path(str(code_path), run_name='generated_scene')
        build, update = program.get('build'), program.get('update')
        if not callable(build) or not callable(update):
            raise ValueError('generated scene must define build(ctx) and update(ctx, t, dt)')
        scene = build(ctx)
        if not isinstance(scene, dict) or 'camera' not in scene:
            raise ValueError('build(ctx) must return a dictionary containing camera')
        ctx['scene'] = scene
        p.setTimeStep(dt, physicsClientId=cid)
        soft_ids = list(scene.get('soft_body_ids', []))
        tracked = list(scene.get('tracked_body_ids', []))
        if soft_ids:
            p.setTimeStep(0, physicsClientId=cid)
            try:
                p.stepSimulation(physicsClientId=cid)
            finally:
                p.setTimeStep(dt, physicsClientId=cid)
        traces, trace_frames, observations = {}, {}, []

        def image(camera):
            if callable(camera):
                camera = camera(ctx)
            view = camera.get('view_matrix')
            if view is None:
                view = p.computeViewMatrix(camera['eye'], camera['target'], camera.get('up', [0, 0, 1]))
            projection = camera.get('projection_matrix')
            if projection is None:
                projection = p.computeProjectionMatrixFOV(camera.get('fov', 50), width / height,
                                                         camera.get('near', config.get('camera_near', .01)),
                                                         camera.get('far', config.get('camera_far', 100)))
            _, _, rgba, _, segmentation = p.getCameraImage(width, height, viewMatrix=view,
                projectionMatrix=projection, renderer=p.ER_TINY_RENDERER,
                flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                shadow=1, lightDirection=scene.get('light_direction', [1, -1, 3]), physicsClientId=cid)
            rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()
            return rgb, np.asarray(segmentation).reshape(height, width)

        progress('simulating')
        last_progress = time.monotonic()
        with imageio.get_writer(str(out / 'video.mp4'), fps=fps, macro_block_size=1,
                                ffmpeg_params=['-threads', '1', '-tune', 'zerolatency', '-flush_packets', '1', '-movflags',
                                               '+frag_keyframe+empty_moov+default_base_moof',
                                               '-frag_duration', '1000000']) as writer:
            for k in range(count):
                if k:
                    for sub in range(1, substeps + 1):
                        t = (k - 1) / fps + sub * dt
                        ctx['time'], ctx['frame'] = t, k
                        update(ctx, t, dt)
                        p.stepSimulation(physicsClientId=cid)
                ctx['time'], ctx['frame'] = k / fps, k
                state = dict(frame=k, time=k / fps, soft_bodies={}, bodies={})
                for body in soft_ids:
                    vertices = np.asarray(p.getMeshData(body, -1, flags=p.MESH_DATA_SIMULATION_MESH,
                                                        physicsClientId=cid)[1], dtype=float)
                    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                        raise RuntimeError(f'invalid simulation mesh for body {body}, frame {k}')
                    label = f'body_{body}'
                    if k in keys:
                        traces[f'{label}_frame_{k:04d}'] = vertices.copy()
                        trace_frames.setdefault(label, []).append(k)
                    state['soft_bodies'][str(body)] = dict(nodes=len(vertices),
                        minimum=vertices.min(axis=0).tolist(), maximum=vertices.max(axis=0).tolist())
                for body in tracked:
                    pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=cid)
                    if not np.isfinite([*pos, *orn]).all():
                        raise RuntimeError(f'invalid body {body} state at frame {k}')
                    state['bodies'][str(body)] = dict(position=pos, orientation_xyzw=orn)
                observations.append(state)
                rgb, seg = image(scene['camera'])
                writer.append_data(rgb)
                if k == 0 or k == count - 1 or time.monotonic() - last_progress >= 5:
                    progress('simulating', k + 1)
                    last_progress = time.monotonic()
                if k in keys:
                    Image.fromarray(rgb).save(out / f'frame_{k:04d}.png')
                    np.save(out / f'segmentation_{k:04d}.npy', seg)
        if traces:
            np.savez_compressed(out / 'soft_body_keyframes.npz', **traces)
        physics = dict(backend='pybullet', renderer='TinyRenderer', frames=count, fps=fps,
                       time_step=dt, keyframes=keys, soft_body_trace_frames=trace_frames,
                       representation_notes=scene.get('notes', ''), observations=observations)
        (out / 'physics.json').write_text(json.dumps(physics, indent=2, allow_nan=False) + '\n')
        progress('completed', count)
        return physics
    finally:
        p.loadSoftBody = original_load_soft_body
        p.disconnect(physicsClientId=cid)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    try:
        render_program(args.code.resolve(), json.loads(args.config.read_text()), args.out)
    except Exception:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'execution_error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

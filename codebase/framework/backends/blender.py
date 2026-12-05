"""Shared scene.py -> gray.mp4 + first_frame.png. Does not call a model."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'domains/text_scene/code2rsi'))
from common import read_json, write_json
from render_context import render_context
from sandbox_blender import run_blender


def main():
    from framework.cli import require_compute
    require_compute()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    p.add_argument('--scene-code', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--blender-bin', default=os.getenv('BLENDER_BIN', 'blender'))
    p.add_argument('--threads', type=int, default=int(os.getenv('SLURM_CPUS_PER_TASK', '2')))
    p.add_argument('--camera-zoom', type=float, default=0.7)
    p.add_argument('--camera-framing', choices=['fit', 'generated'], default='fit')
    p.add_argument('--camera-fit-end-frame', type=int)
    p.add_argument('--case-json', type=Path)
    p.add_argument('--prompt-file', type=Path)
    p.add_argument('--case-id')
    p.add_argument('--method', choices=['base-no-harness', 'harness', 'harness-rsi'])
    p.add_argument('--model')
    p.add_argument('--state-version', dest='rsi_version', type=int, help='Internal state: 1 baseline, 2 first RSI round')
    p.add_argument('--dataset-name')
    p.add_argument('--runtime-ro', type=Path, action='append', default=[],
                   help='Dedicated Blender/runtime directory to mount read-only (repeatable)')
    for flag, value in [('start-frame', 1), ('end-frame', 121), ('fps', 24), ('width', 1248), ('height', 704), ('timeout', 1800)]:
        p.add_argument('--' + flag, type=int, default=value)
    p.add_argument('--trajectory-mode', choices=['generated', 'add-if-missing', 'override'], default='generated')
    p.add_argument('--camera-path', type=Path)
    args = p.parse_args()
    if not math.isfinite(args.camera_zoom) or args.camera_zoom <= 0:
        p.error('--camera-zoom must be positive and finite')
    binary = shutil.which(args.blender_bin)
    if binary is None:
        p.error('Blender executable not found; set --blender-bin')
    if not args.scene_code.is_file():
        p.error('scene.py does not exist')
    if args.end_frame < args.start_frame or min(args.fps, args.width, args.height, args.timeout, args.threads) < 1:
        p.error('invalid frame range, dimensions, fps or timeout')
    if args.trajectory_mode != 'generated' and not args.camera_path:
        p.error('--camera-path is required for an explicit camera trajectory mode')
    context = render_context(args.scene_code, case_json=args.case_json, prompt_file=args.prompt_file,
        case_id=args.case_id, variant=args.method, model=args.model, rsi_version=args.rsi_version,
        dataset=args.dataset_name)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    for name in ('gray.mp4', 'first_frame.png', 'render_metadata.json'):
        (out / name).unlink(missing_ok=True)
    command = [binary, '--threads', str(args.threads), '-b', '--factory-startup', '--python-exit-code', '3', '--python',
               str(Path(__file__).with_name('blender_render_cpu.py' if args.device == 'cpu' else 'blender_render.py').resolve()), '--',
               '--scene-code', str(args.scene_code.resolve()), '--output-dir', str(out)]
    for field in ('start_frame', 'end_frame', 'fps', 'width', 'height', 'trajectory_mode', 'camera_zoom', 'camera_framing'):
        command += ['--' + field.replace('_', '-'), str(getattr(args, field))]
    if args.camera_fit_end_frame is not None:
        command += ['--camera-fit-end-frame', str(args.camera_fit_end_frame)]
    if args.camera_path:
        command += ['--camera-path', str(args.camera_path.resolve())]
    write_json(out / 'task.json', context)
    write_json(out / 'render_status.json', {**context, 'status': 'running', 'command': command})
    try:
        inputs = [args.scene_code.resolve(), Path(__file__).with_name('blender_render.py'),
                  Path(__file__).with_name('blender_render_cpu.py')]
        if args.camera_path:
            inputs.append(args.camera_path.resolve())
        run_blender(command, out, inputs, [out], out / 'render.log', args.timeout, args.runtime_ro)
        for name in ('gray.mp4', 'first_frame.png', 'render_metadata.json'):
            if not (out / name).is_file() or (out / name).stat().st_size == 0:
                raise RuntimeError(f'Missing render artifact {name}')
        write_json(out / 'render_metadata.json', {**context,
            **{k: v for k, v in read_json(out / 'render_metadata.json').items() if k not in context}})
    except BaseException as exc:
        write_json(out / 'render_status.json', {**context, 'status': 'failed', 'error_type': type(exc).__name__})
        raise
    write_json(out / 'render_status.json', {**context, 'status': 'complete', 'command': command})
    print(out / 'gray.mp4')


if __name__ == '__main__':
    main()

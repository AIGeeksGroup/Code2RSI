#!/usr/bin/env python3
"""Nitro world -> action replay + GT first frame + prompt -> local OmniWeaving."""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code2rsi'))
from common import write_json, read_json
from configuration import DEFAULT_DATASET, load_cases, load_config
from runtime import require_compute
from replay import run_world
from media import ffmpeg_binary, extract_first, prepare_condition
from video import render_video, DEFAULT_REPO, DEFAULT_MODEL, DEFAULT_PYTHON
from inputs import prepare_inputs
from timeline import PREFIX_SCOPE, OUTPUT_FPS, MAX_VIDEO_FRAMES


def prepare(case, world, out, *, config=None, max_frames=None, condition_fps=24):
    require_compute()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    case = prepare_inputs(case, out / 'inputs')
    if (out / 'prepared.json').exists() or (out / 'step1_replay').exists():
        raise ValueError('Preparation already started; use a new output directory')
    if condition_fps != OUTPUT_FPS or condition_fps > case['fps']:
        raise ValueError('The single-segment protocol requires 24 fps and native fps >= 24')
    code = out / 'step1_code'
    code.mkdir(exist_ok=True)
    destination = code / 'world.py'
    if Path(world).resolve() != destination.resolve():
        if destination.exists():
            raise ValueError('Refusing to replace an existing world.py')
        shutil.copyfile(world, destination)
    (out / 'prompt.txt').write_text(case['prompt'])
    write_json(out / 'case.json', case)
    status = {'status': 'running', 'case_id': case['id']}
    try:
        metadata = run_world(case, destination, out / 'step1_replay', config=config, max_frames=max_frames)
        ffmpeg = ffmpeg_binary((config or {}).get('ffmpeg'))
        reference_dir = out / 'step2_reference'
        reference_dir.mkdir(exist_ok=False)
        shutil.copyfile(case['keyframe_paths'][0], reference_dir / 'refined.png')
        write_json(reference_dir / 'metadata.json', {'source': case['source_reference'], 'frame_index': 0,
                   'method': 'lossless first-frame extraction; no image model',
                   'prefix_reference_sha256': case['input_hashes'][case['reference']]})
        chunks = prepare_condition(out / 'step1_replay/replay.mp4', out / 'condition',
                                   metadata['num_frames'], case['fps'], condition_fps, ffmpeg)
        if len(chunks) != 1 or chunks[0]['video_length'] > MAX_VIDEO_FRAMES:
            raise ValueError('New experiments must fit one OmniWeaving segment')
        w, h = case['resolution']
        ratios = {'16:9': 16/9, '9:16': 9/16, '1:1': 1, '4:3': 4/3, '3:4': 3/4}
        ratio = min(ratios, key=lambda key: abs(math.log((w/h) / ratios[key])))
        write_json(out / 'prepared.json', {'case_id': case['id'], 'replay': metadata,
                   'reference': 'step2_reference/refined.png', 'chunks': chunks,
                   'aspect_ratio': ratio, 'duration_seconds': metadata['num_frames'] / case['fps'],
                   'output_fps': OUTPUT_FPS,
                   'output_duration_seconds': chunks[0]['valid_frames'] / OUTPUT_FPS,
                   'scope': PREFIX_SCOPE if metadata['num_frames'] == case['num_frames'] else 'shorter_prefix'})
        status['status'] = 'complete'
    except BaseException as exc:
        status.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(out / 'prepare_status.json', status)
    return read_json(out / 'prepared.json')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-id')
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--world-code', type=Path, help='Existing self-contained World program; bypass model generation')
    p.add_argument('--config', type=Path, default=ROOT.parents[1] / 'configs/game_scene.toml')
    p.add_argument('--variant', choices=('harness', 'harness-rsi'), default='harness-rsi')
    p.add_argument('--version', type=int, help='Render only this state version (base=1, RSI round1=2); all rounds are saved')
    p.add_argument('--allow-model-calls', action='store_true')
    p.add_argument('--start-at', choices=('code', 'replay', 'video'), default='code')
    p.add_argument('--stop-after', choices=('code', 'prepare', 'video'), default='prepare')
    p.add_argument('--max-frames', type=int, help='Explicit replay prefix for local checks')
    p.add_argument('--condition-fps', type=int, default=24)
    p.add_argument('--omniweaving-repo', type=Path, default=DEFAULT_REPO)
    p.add_argument('--model-path', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--omniweaving-python', default=DEFAULT_PYTHON)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--dry-run', action='store_true', help='Print plan; no models or output writes')
    args = p.parse_args(argv)
    require_compute()
    render_outputs = []
    if args.start_at == 'video':
        if args.stop_after != 'video':
            p.error('--start-at video requires --stop-after video')
        from layout import output_rounds
        render_outputs = ([args.output_dir] if (args.output_dir / 'prepared.json').is_file()
                          else [folder for folder in output_rounds(args.output_dir)
                                if (folder / 'prepared.json').is_file()])
        if not render_outputs:
            p.error('No prepared output rounds found')
    else:
        if not args.case_id:
            p.error('--case-id required before video stage')
        if args.start_at == 'replay' and (not args.world_code or args.stop_after == 'code'):
            p.error('--start-at replay requires --world-code and stop-after prepare/video')
        cases = load_cases(args.dataset)
        case = next((c for c in cases if c['id'] == args.case_id), None)
        if case is None:
            p.error('Unknown case ID')
        if args.dry_run:
            print(json.dumps({'case_id': case['id'], 'world': str(args.world_code) if args.world_code else args.variant,
                              'reference': case['reference'], 'reference_frame': 0,
                              'actions': case['actions'], 'stop_after': args.stop_after,
                              'task': 'tiv2v', 'condition_fps': args.condition_fps}, indent=2))
            return 0
        cfg = load_config(args.config)
        if args.world_code is None and not args.allow_model_calls:
            p.error('Model calls are disabled; pass --allow-model-calls')
        from pipeline import build_case
        rows = build_case(case, args.output_dir, cfg, prepare, authorized=args.allow_model_calls,
                          variant=args.variant, world_code=args.world_code,
                          prepare_outputs=args.stop_after != 'code', max_frames=args.max_frames,
                          condition_fps=args.condition_fps)
        if args.stop_after == 'code':
            return 0
        render_outputs = [args.output_dir / row['folder'] for row in rows if row['prepared']]
    if args.stop_after == 'video':
        if args.version is not None:
            from layout import round_directory
            render_outputs = [p for p in render_outputs if p.name == round_directory(args.version)]
            if not render_outputs:
                p.error('Requested state version has no prepared round')
        for output in render_outputs:
            result = render_video(output, repo=args.omniweaving_repo, model=args.model_path,
                                  python=args.omniweaving_python, steps=args.steps, seed=args.seed, dry_run=args.dry_run)
            print(json.dumps({'output': str(output), **result}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from framework.cli import dispatch, environment, require_compute
from framework.utils.paths import ROOT, DEFAULT_OMNIWEAVING_REPO, DEFAULT_OMNIWEAVING_MODEL_PATH, OMNIWEAVING_PYTHON


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def video_plan(args):
    output = args.output_dir.resolve()
    image = args.reference_image.resolve()
    prompt = args.prompt_file.resolve()
    video = args.structure_video.resolve()
    stages = []
    if args.refine_image:
        stages.append(('image', [sys.executable, str(ROOT / 'framework/generators/image_refine.py'),
            '--first-frame', str(image), '--prompt-file', str(prompt),
            '--output-dir', str(output / 'appearance'), '--model', args.image_model,
            *(['--config', str(args.image_config.resolve())] if args.image_config else []),
            *(['--allow-model-calls'] if args.allow_model_calls else [])], output / 'appearance/refined.png'))
        image = output / 'appearance/refined.png'
    stages.append(('video', [sys.executable, str(ROOT / 'framework/generators/video_generation.py'),
        '--gray-video', str(video), '--refined-image', str(image), '--prompt-file', str(prompt),
        '--output-dir', str(output / 'video'), '--launcher', 'direct',
        '--omniweaving-repo', str(args.omniweaving_repo.resolve()),
        '--model-path', str(args.model_path.resolve()), '--omniweaving-python', args.omniweaving_python,
        '--video-length', str(args.video_length), '--fps', str(args.fps),
        '--aspect-ratio', args.aspect_ratio, '--steps', str(args.steps)], output / 'video/final.mp4'))
    return stages


def video_main(argv):
    parser = argparse.ArgumentParser(description='Existing structure video + appearance reference → OmniWeaving')
    parser.add_argument('--structure-video', type=Path, required=True)
    parser.add_argument('--reference-image', type=Path, required=True)
    parser.add_argument('--prompt-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--refine-image', action='store_true')
    parser.add_argument('--image-model', default='')
    parser.add_argument('--image-config', type=Path)
    parser.add_argument('--allow-model-calls', action='store_true')
    parser.add_argument('--omniweaving-repo', type=Path, default=DEFAULT_OMNIWEAVING_REPO)
    parser.add_argument('--model-path', type=Path, default=DEFAULT_OMNIWEAVING_MODEL_PATH)
    parser.add_argument('--omniweaving-python', default=str(OMNIWEAVING_PYTHON))
    parser.add_argument('--video-length', type=int, default=121)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--aspect-ratio', default='16:9', choices=['16:9', '9:16', '1:1', '4:3', '3:4'])
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse completed stages; an unfinished API stage is not retried')
    args = parser.parse_args(argv)
    require_compute()
    if not 33 <= args.video_length <= 161 or (args.video_length - 1) % 8:
        parser.error('video-length must be 33..161 and 8k+1 aligned')
    if args.fps < 1 or args.steps < 1:
        parser.error('fps and steps must be positive')
    if args.refine_image and not args.image_model:
        parser.error('--refine-image requires an explicitly selected --image-model')
    plan = video_plan(args)
    if args.dry_run:
        print(json.dumps([{'stage': stage, 'argv': command, 'artifact': str(artifact)}
                          for stage, command, artifact in plan], ensure_ascii=False, indent=2))
        return 0
    if args.refine_image and not args.allow_model_calls:
        parser.error('Image refinement requires prior external API consent and --allow-model-calls')
    inputs = [args.structure_video, args.reference_image, args.prompt_file]
    for path in inputs:
        if not path.is_file() or not path.stat().st_size:
            parser.error(f'Missing input: {path}')
    for path in (args.omniweaving_repo / 'generate.py', args.model_path / 'config.json'):
        if not path.is_file():
            parser.error(f'Missing local dependency: {path}')
    import os
    if not any(os.environ.get(key) for key in ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'SLURM_GPUS_ON_NODE')):
        parser.error('OmniWeaving requires a GPU allocation')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps({
        'plan': [(s, c, str(a)) for s, c, a in plan],
        'inputs': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }, sort_keys=True).encode()).hexdigest()
    record = output / 'workflow.json'
    import fcntl
    with (output / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if record.exists():
            state = json.loads(record.read_text())
            if not args.resume or state['identity'] != identity:
                parser.error('Existing workflow: use --resume with unchanged inputs and settings')
        else:
            state = {'identity': identity, 'stages': {}}
            save(record, state)
        for stage, command, artifact in plan:
            previous = state['stages'].get(stage, {})
            if previous.get('status') == 'complete':
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != previous['sha256']:
                    raise RuntimeError(f'Completed artifact changed or disappeared: {artifact}')
                continue
            if stage == 'image' and previous:
                raise RuntimeError('Image call did not complete cleanly; inspect its receipt before any new API request')
            state['stages'][stage] = {'status': 'running', 'argv': command}
            save(record, state)
            try:
                with (output / f'{stage}.log').open('a') as log:
                    subprocess.run(command, cwd=ROOT, env=environment(), stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                if not artifact.is_file() or not artifact.stat().st_size:
                    raise RuntimeError(f'Missing output: {artifact}')
                state['stages'][stage].update(status='complete', sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
            except BaseException:
                state['stages'][stage]['status'] = 'failed'
                save(record, state)
                raise
            save(record, state)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['video']:
        return video_main(argv[1:])
    return dispatch('workflow', argv)

if __name__ == '__main__':
    raise SystemExit(main())

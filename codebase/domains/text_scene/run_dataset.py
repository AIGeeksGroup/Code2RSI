#!/usr/bin/env python3
"""Default: generate code for the 10 development cases; render/refine in separate jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code2rsi'))
from common import digest, read_json, source_hash, write_json
from configuration import DEFAULT_DATASET, load_cases, load_config, dependency_errors
from workflow import Controller, experiment_lock
from framework.execution import termination_signals
from layout import DEFAULT_OUTPUT_ROOT, model_directory, data_directory, round_directory
from framework.utils.paths import DEFAULT_OMNIWEAVING_REPO, DEFAULT_OMNIWEAVING_MODEL_PATH


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=['base-no-harness', 'harness', 'harness-rsi'], default='base-no-harness')
    p.add_argument('--stage', choices=['code', 'render', 'image', 'video'], default='code')
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--model', '--model-name', dest='model')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument('--harness-config', type=Path, default=Path(__file__).resolve().parents[2] / 'configs/text_scene.toml')
    p.add_argument('--api-config', type=Path)
    p.add_argument('--image-model')
    p.add_argument('--rsi-version', type=int, help='Public RSI round (1 = first optimization); baseline uses --variant harness')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--max-new-rounds', type=int, help='Pause RSI after N candidate decisions; baseline is separate')
    p.add_argument('--baseline-only', action='store_true', help='Initialize/resume RSI baseline, then stop')
    p.add_argument('--allow-model-calls', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--blender-bin', default=os.getenv('BLENDER_BIN'))
    p.add_argument('--runtime-ro', type=Path, action='append', default=[], help='Additional dedicated Blender runtime directory')
    p.add_argument('--render-device', choices=['cpu', 'auto'], default='cpu')
    p.add_argument('--camera-zoom', type=float, default=0.7)
    p.add_argument('--camera-framing', choices=['fit', 'generated'], default='fit')
    p.add_argument('--render-timeout', type=int, default=7200)
    p.add_argument('--omniweaving-repo', type=Path, default=DEFAULT_OMNIWEAVING_REPO)
    p.add_argument('--omniweaving-model-path', type=Path, default=DEFAULT_OMNIWEAVING_MODEL_PATH)
    p.add_argument('--omniweaving-python', default=os.getenv('OMNIWEAVING_PYTHON', sys.executable))
    p.add_argument('--launcher', choices=['direct', 'conda', 'apptainer'], default='direct')
    p.add_argument('--step3-steps', type=int, default=50)
    args = p.parse_args(argv)
    if args.max_new_rounds is not None and args.max_new_rounds < 1:
        p.error('--max-new-rounds must be positive')
    if (args.max_new_rounds is not None or args.baseline_only) and (args.variant != 'harness-rsi' or args.stage != 'code'):
        p.error('--max-new-rounds and --baseline-only require harness-rsi code stage')
    if args.baseline_only and args.max_new_rounds is not None:
        p.error('Choose --baseline-only or --max-new-rounds')
    if args.rsi_version is not None and (args.rsi_version < 1 or args.variant != 'harness-rsi' or args.stage == 'code'):
        p.error('--rsi-version selects a saved harness-rsi version for render/image/video')
    if args.repeat < 1 or args.render_timeout < 1 or args.step3_steps < 1:
        p.error('repeat, timeout and inference steps must be positive')
    return args


def prepare(args):
    cases = load_cases(args.dataset.resolve())
    cfg = load_config(args.harness_config)
    if args.repeat > 1 and (args.variant != 'harness-rsi' or args.stage == 'code'):
        raise ValueError('--repeat selects an existing RSI repeat for a downstream stage')
    if args.variant == 'harness-rsi' and args.repeat > cfg['optimization']['runs']:
        raise ValueError('--repeat exceeds the configured RSI repeat count')
    model = args.model or (cfg['harness']['model'] if args.variant != 'base-no-harness' else
                           os.getenv('STEP1_MODEL') or os.getenv('OPENAI_MODEL'))
    if not model:
        if args.dry_run:
            model = 'model-unconfigured'
        else:
            raise ValueError('Specify --model / --model-name (or the configured harness model)')
    if args.stage == 'code' and args.variant != 'base-no-harness' and args.model and cfg['harness']['model'] and args.model != cfg['harness']['model']:
        raise ValueError('--model must match the model already selected in the Harness profile/config')
    model_root = args.output_root.expanduser().absolute() / model_directory(model)
    cfg['paths']['work'] = str(model_root.resolve())
    cfg['paths']['output_root'] = str(args.output_root.expanduser().resolve())
    if args.variant == 'harness-rsi' and args.stage == 'code':
        training = [c for c in load_cases(Path(cfg['paths']['cases'])) if c['split'] == 'train']
        if training != cases or any(c['split'] != 'train' for c in cases):
            raise ValueError('RSI batch must match the configured training set; heldout cases cannot train RSI')
    version = args.rsi_version + 1 if args.rsi_version is not None else None
    if args.variant == 'harness-rsi' and args.stage != 'code' and version is None:
        control = model_root / 'control.json'
        if control.exists():
            ref = read_json(control).get('reference')
            version = ref['version'] if ref else None
        if version is None:
            if args.dry_run:
                version = 1
            else:
                raise ValueError('No retained RSI version yet; train first or select --rsi-version')
    variant_dir = round_directory(version) if version is not None else ('harness-only' if args.variant == 'harness' else args.variant)
    return cases, cfg, model, model_root, variant_dir


def plan_cases(args, cases, cfg, model, model_root, variant_dir):
    if args.variant == 'harness-rsi' and args.stage == 'code':
        return [{'operation': 'rsi_init_baseline_run', 'training_count': len(cases),
                 'training_case_ids': [c['id'] for c in cases], 'work': str(model_root),
                 'round_layout': '{harness-only|rsi-1|rsi-2|rsi-3}/step1/data-{index}/attempt-{repair}/workspace/scene.py',
                 'evaluation': cfg['evaluation']['mode'], 'rendering': False,
                 'baseline_only': args.baseline_only, 'max_new_rounds': args.max_new_rounds}]
    plans = []
    for case in cases:
        label = data_directory(case)
        dirs = {n: model_root / variant_dir / f'step{n}' / label for n in range(1, 5)}
        if args.variant == 'harness-rsi' and cfg['optimization']['runs'] > 1:
            dirs = {n: p / f'repeat-{args.repeat}' for n, p in dirs.items()}
        if args.stage == 'code':
            cmd = [sys.executable, str(ROOT / 'generate.py'), '--variant', args.variant,
                   '--prompt', case['prompt'], '--output-dir', str(dirs[1])]
            if args.variant == 'base-no-harness':
                cmd += ['--model', model]
                if args.api_config:
                    cmd += ['--api-config', str(args.api_config.resolve())]
            else:
                cmd += ['--config', str(args.harness_config.resolve()), '--case-id', case['id']]
            artifact = dirs[1] / 'scene.py'
        elif args.stage == 'render':
            cmd = [sys.executable, str(ROOT.parents[1] / 'framework/backends/blender.py'), '--scene-code', str(dirs[1] / 'scene.py'),
                   '--output-dir', str(dirs[2]), '--blender-bin', args.blender_bin or cfg['evaluation'].get('blender_bin', 'blender'),
                   '--device', args.render_device, '--timeout', str(args.render_timeout),
                   '--camera-zoom', str(args.camera_zoom), '--camera-framing', args.camera_framing]
            cmd += ['--case-json', str(dirs[1] / 'case.json'), '--method', args.variant, '--model', model]
            if args.variant == 'harness-rsi':
                cmd += ['--state-version', str(1 if variant_dir == 'harness-only' else int(variant_dir.removeprefix('rsi-')) + 1)]
            for runtime in [*cfg['evaluation'].get('runtime_ro', []), *args.runtime_ro]:
                cmd += ['--runtime-ro', str(Path(runtime).resolve())]
            artifact = dirs[2] / 'gray.mp4'
        elif args.stage == 'image':
            cmd = [sys.executable, str(ROOT.parents[1] / 'framework/generators/image_refine.py'),
                   '--first-frame', str(dirs[2] / 'first_frame.png'), '--prompt-file', str(dirs[1] / 'prompt.txt'),
                   '--output-dir', str(dirs[3])]
            if args.image_model:
                cmd += ['--model', args.image_model]
            if args.api_config:
                cmd += ['--config', str(args.api_config.resolve())]
            artifact = dirs[3] / 'refined.png'
        else:
            cmd = [sys.executable, str(ROOT.parents[1] / 'framework/generators/video_generation.py'), '--gray-video', str(dirs[2] / 'gray.mp4'),
                   '--refined-image', str(dirs[3] / 'refined.png'), '--prompt-file', str(dirs[1] / 'prompt.txt'),
                   '--output-dir', str(dirs[4]), '--omniweaving-repo', str(args.omniweaving_repo.resolve()),
                   '--model-path', str(args.omniweaving_model_path.resolve()), '--omniweaving-python', args.omniweaving_python,
                   '--launcher', args.launcher, '--steps', str(args.step3_steps)]
            artifact = dirs[4] / 'final.mp4'
        if args.allow_model_calls and args.stage in {'code', 'image'}:
            cmd += ['--allow-model-calls']
        plans.append({'case_id': case['id'], 'data_directory': label, 'stage': args.stage,
                      'argv': cmd, 'artifact': str(artifact)})
    return plans


def run_rsi(cfg, max_new_rounds=None, baseline_only=False):
    errors = dependency_errors(cfg)
    if errors:
        raise ValueError('\n'.join(errors))
    controller = Controller(cfg, authorized=True)
    with termination_signals(), experiment_lock(controller.work):
        if not controller.control_file.exists():
            controller.init()
        if read_json(controller.control_file)['reference'] is None:
            controller.baseline()
        result = (read_json(controller.control_file)['reference'] if baseline_only
                  else controller.harness_evolution_loop(max_new_rounds=max_new_rounds))
        controller.report()
        return result


def main(argv=None):
    args = parse_args(argv)
    cases, cfg, model, model_root, variant_dir = prepare(args)
    plans = plan_cases(args, cases, cfg, model, model_root, variant_dir)
    description = {'stage': args.stage, 'variant': args.variant, 'model': model,
                   'dataset': str(args.dataset.resolve()), 'count': len(cases), 'model_root': str(model_root), 'plans': plans}
    if args.stage == 'code':
        description['input_fingerprint'] = digest({'cases': cases, 'implementation': source_hash(),
                                                  'config': cfg if args.variant != 'base-no-harness' else None})
    if args.dry_run:
        print(json.dumps(description, indent=2, ensure_ascii=False))
        return 0
    if args.stage in {'code', 'image'} and not args.allow_model_calls:
        raise ValueError('Model execution is disabled; pass --allow-model-calls')
    if args.variant == 'harness-rsi' and args.stage == 'code':
        result = run_rsi(cfg, max_new_rounds=args.max_new_rounds, baseline_only=args.baseline_only)
        print(json.dumps({'retained_version': result['version'], 'score': result['score'], 'work': cfg['paths']['work']}))
        return 0
    ledger = model_root / variant_dir / ('step1' if args.stage == 'code' else {'render':'step2','image':'step3','video':'step4'}[args.stage]) / f'batch-{args.variant}-{digest(description)[:12]}.json'
    model_root.mkdir(parents=True, exist_ok=True)
    with termination_signals(), experiment_lock(ledger.parent):
        saved = read_json(ledger) if ledger.exists() else {'description': description, 'completed': {}}
        if saved['description'] != description:
            raise RuntimeError('Batch plan changed')
        write_json(ledger, saved)
        for case, plan in zip(cases, plans):
            artifact = Path(plan['artifact'])
            old = saved['completed'].get(case['id'])
            if old:
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != old['sha256']:
                    raise RuntimeError(f'Completed artifact changed: {artifact}')
                continue
            if args.stage == 'code':
                if args.variant == 'harness':
                    from domains.text_scene.generate import generate
                    generate(case, artifact.parent, cfg, 'harness', authorized=True)
                else:
                    receipt = artifact.parent / 'generation.json'
                    if receipt.exists():
                        previous = read_json(receipt)
                        if (previous.get('status') != 'complete' or previous.get('model') != model or not artifact.is_file()
                            or hashlib.sha256(artifact.read_bytes()).hexdigest() != previous.get('scene_sha256')
                            or not (artifact.parent / 'prompt.txt').is_file()
                            or (artifact.parent / 'prompt.txt').read_text() != case['prompt']):
                            raise RuntimeError(f'Failed, changed or incomplete API output; inspect {receipt}')
                    else:
                        write_json(artifact.parent / 'case.json', {'id': case['id'], 'data_index': case.get('data_index'),
                                  'source_index': case.get('source_index'), 'split': case['split'], 'prompt': case['prompt']})
                        subprocess.run(plan['argv'], check=True)
            else:
                subprocess.run(plan['argv'], check=True)
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise RuntimeError(f'Expected output not produced: {artifact}')
            saved['completed'][case['id']] = {'artifact': str(artifact), 'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}
            write_json(ledger, saved)
    print(f'{args.stage}: {len(cases)} cases saved under {model_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

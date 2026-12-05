#!/usr/bin/env python3
"""Three code-generation variants followed by a single shared video pipeline."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code2rsi'))
from common import write_json
from configuration import DEFAULT_DATASET, load_cases, load_config, dependency_errors
from framework.utils.paths import DEFAULT_OMNIWEAVING_REPO, DEFAULT_OMNIWEAVING_MODEL_PATH

STAGES = ('code', 'render', 'image', 'video')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=('base-no-harness', 'harness', 'harness-rsi'), required=True)
    p.add_argument('--all-file-path', '--output-dir', dest='output', type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--case-id')
    inputs.add_argument('--prompt')
    inputs.add_argument('--prompt-file', type=Path)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--harness-config', type=Path, default=ROOT.parents[1] / 'configs/text_scene.toml')
    p.add_argument('--rsi-version', type=int)
    p.add_argument('--api-config', type=Path)
    p.add_argument('--model', help='Baseline text model')
    p.add_argument('--image-model', help='Image edit model')
    p.add_argument('--allow-model-calls', action='store_true')
    p.add_argument('--blender-bin', default=os.getenv('BLENDER_BIN', 'blender'))
    p.add_argument('--camera-zoom', type=float, default=0.7)
    p.add_argument('--camera-framing', choices=['fit', 'generated'], default='fit')
    p.add_argument('--runtime-ro', type=Path, action='append', default=[], help='Dedicated render dependencies mounted read-only')
    p.add_argument('--start-at', choices=STAGES, default='code')
    p.add_argument('--stop-after', choices=STAGES, default='code')
    p.add_argument('--scene-code', type=Path, help='Existing scene.py when starting at render')
    p.add_argument('--dry-run', action='store_true', help='Print argv only; no calls, GPU jobs or output files')
    p.add_argument('--omniweaving-repo', type=Path, default=DEFAULT_OMNIWEAVING_REPO)
    p.add_argument('--omniweaving-model-path', type=Path, default=DEFAULT_OMNIWEAVING_MODEL_PATH)
    p.add_argument('--launcher', choices=('direct', 'conda', 'apptainer'), default=os.getenv('OMNIWEAVING_LAUNCHER', 'direct'))
    p.add_argument('--omniweaving-python', default=os.getenv('OMNIWEAVING_PYTHON', sys.executable))
    p.add_argument('--step3-steps', type=int, default=50)
    args = p.parse_args(argv)
    if STAGES.index(args.start_at) > STAGES.index(args.stop_after):
        p.error('--start-at must not follow --stop-after')
    if args.rsi_version is not None and args.variant != 'harness-rsi':
        p.error('--rsi-version requires harness-rsi')
    if args.scene_code and args.start_at != 'render':
        p.error('--scene-code is used only with --start-at render')
    if args.step3_steps < 1:
        p.error('--step3-steps must be positive')
    return args


def input_case(args):
    if args.case_id:
        matches = [x for x in load_cases(args.dataset.resolve()) if x['id'] == args.case_id]
        if not matches:
            raise ValueError(f'Unknown case id: {args.case_id}')
        return matches[0]
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding='utf-8')
    if not prompt.strip():
        raise ValueError('empty prompt')
    return {'id': 'custom_scene', 'prompt': prompt, 'task_type': 'blender_scene', 'split': 'train'}


def build_plan(args, case):
    out = args.output.resolve()
    step1 = out / 'step1'
    prompt_path = out / 'input_prompt.txt'
    base = [sys.executable, str(ROOT / 'generate.py'), '--variant', args.variant, '--prompt-file', str(prompt_path),
            '--output-dir', str(step1)]
    if args.variant == 'base-no-harness':
        if args.model:
            base += ['--model', args.model]
        if args.api_config:
            base += ['--api-config', str(args.api_config.resolve())]
    else:
        base += ['--config', str(args.harness_config.resolve()), '--case-id', case['id']]
        if args.rsi_version is not None:
            base += ['--version', str(args.rsi_version + 1)]
    if args.allow_model_calls:
        base += ['--allow-model-calls']
    render = [sys.executable, str(ROOT.parents[1] / 'framework/backends/blender.py'), '--scene-code', str(step1 / 'scene.py'),
              '--output-dir', str(step1), '--blender-bin', args.blender_bin,
              '--camera-zoom', str(args.camera_zoom), '--camera-framing', args.camera_framing]
    render += [part for path in args.runtime_ro for part in ('--runtime-ro', str(path))]
    render += ['--prompt-file', str(step1 / 'prompt.txt'), '--case-id', case['id'], '--method', args.variant]
    render_model = args.model
    if not render_model and args.variant != 'base-no-harness':
        render_model = load_config(args.harness_config)['harness'].get('model')
    if render_model:
        render += ['--model', render_model]
    if args.rsi_version is not None:
        render += ['--state-version', str(args.rsi_version + 1)]
    refine = [sys.executable, str(ROOT.parents[1] / 'framework/generators/image_refine.py'), '--all-file-path', str(out)]
    if args.image_model:
        refine += ['--model', args.image_model]
    if args.api_config:
        refine += ['--config', str(args.api_config.resolve())]
    if args.allow_model_calls:
        refine += ['--allow-model-calls']
    video = [sys.executable, str(ROOT.parents[1] / 'framework/generators/video_generation.py'), '--all-file-path', str(out),
             '--omniweaving-repo', str(args.omniweaving_repo.resolve()),
             '--model-path', str(args.omniweaving_model_path.resolve()), '--launcher', args.launcher,
             '--omniweaving-python', args.omniweaving_python, '--steps', str(args.step3_steps)]
    commands = dict(zip(STAGES, (base, render, refine, video)))
    return [(s, commands[s]) for s in STAGES[STAGES.index(args.start_at):STAGES.index(args.stop_after)+1]]


def preflight(args, plan):
    stages = {s for s, _ in plan}
    if stages & {'code', 'image'} and not args.allow_model_calls:
        raise ValueError('Model calls are disabled; pass --allow-model-calls (--dry-run stays offline).')
    if 'render' in stages and not shutil.which(args.blender_bin):
        raise ValueError('Local Blender executable missing; set --blender-bin')
    if 'code' in stages:
        if args.variant != 'base-no-harness':
            cfg = load_config(args.harness_config)
            errors = dependency_errors(cfg)
            if errors:
                raise ValueError('\n'.join(errors))
            if args.variant == 'harness-rsi':
                from workflow import Controller
                controller = Controller(cfg)
                controller.integrity()
                from common import read_json
                control = read_json(controller.control_file)
                if not control['reference']:
                    raise ValueError('Run the RSI baseline before generation')
        else:
            from framework.utils.models import load_api_config
            cfg = load_api_config(args.api_config, args.model, default_model='',
                                  model_env_vars=('STEP1_MODEL', 'OPENAI_MODEL'),
                                  model_config_keys=('step1_model', 'openai_model'))
            if not cfg.api_key:
                raise ValueError('Baseline API key missing')
    if 'image' in stages:
        from framework.utils.models import load_api_config
        cfg = load_api_config(args.api_config, args.image_model, default_model='',
                              model_env_vars=('STEP2_MODEL', 'OPENAI_IMAGE_MODEL'),
                              model_config_keys=('step2_model', 'openai_image_model'))
        if not cfg.api_key:
            raise ValueError('Image API key missing')
        for package in ('requests', 'PIL'):
            if importlib.util.find_spec(package) is None:
                raise ValueError(f'Image step dependency missing in {sys.executable}: {package}')
    if 'video' in stages:
        for p in (args.omniweaving_repo / 'generate.py', args.omniweaving_model_path / 'config.json'):
            if not p.is_file():
                raise ValueError(f'Local OmniWeaving dependency missing: {p}')
        if args.launcher in {'conda', 'apptainer'} and not shutil.which(args.launcher):
            raise ValueError(f'Launcher missing: {args.launcher}')


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if not any(x.split('=', 1)[0] in {'--case-id', '--prompt', '--prompt-file'} for x in raw):
        from run_dataset import main as batch_main
        return batch_main(raw)
    args = parse_args(raw)
    case = input_case(args)
    plan = build_plan(args, case)
    if args.dry_run:
        print(json.dumps({'variant': args.variant, 'case_id': case['id'], 'prompt': case['prompt'],
                          'stages': [{'stage': s, 'argv': cmd} for s, cmd in plan]}, ensure_ascii=False, indent=2))
        return 0
    preflight(args, plan)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / f'pipeline_{args.start_at}_{args.stop_after}.json'
    with receipt.open('x') as f:
        json.dump({'status': 'started'}, f)
    step1 = out / 'step1'; step1.mkdir(exist_ok=True)
    old_prompt = step1 / 'prompt.txt'
    if old_prompt.exists() and old_prompt.read_text() != case['prompt']:
        raise ValueError('Existing run has a different prompt; use a new output directory')
    (out / 'input_prompt.txt').write_text(case['prompt'], encoding='utf-8')
    if args.start_at == 'render' and args.scene_code:
        source = args.scene_code.resolve()
        if source != (step1 / 'scene.py').resolve():
            if (step1 / 'scene.py').exists():
                raise ValueError('Refusing to overwrite existing scene.py')
            shutil.copy2(source, step1 / 'scene.py')
    if args.start_at != 'code':
        old_prompt.write_text(case['prompt'], encoding='utf-8')
    state = {'variant': args.variant, 'case_id': case['id'], 'status': 'running', 'completed': []}
    try:
        for stage, cmd in plan:
            state['stage'] = stage
            write_json(receipt, state)
            subprocess.run(cmd, check=True)
            state['completed'].append(stage)
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='failed', error_type=type(exc).__name__)
        write_json(receipt, state)
        raise
    write_json(receipt, state)
    print(f'Completed through {args.stop_after}: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

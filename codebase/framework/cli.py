import argparse
import json
import os
import subprocess
import sys

from framework.utils.paths import ROOT

ENTRIES = {
    'dynamic_scene': {'rsi': 'code2rsi/workflow.py', 'harness': 'code2rsi/workflow.py'},
    'deformable_object': {'rsi': 'code2rsi/workflow.py', 'harness': 'verifier/main.py'},
    'robot': {'rsi': 'code2rsi/workflow.py', 'harness': 'harness/harness.py'},
    'text_scene': {'rsi': 'code2rsi/workflow.py', 'harness': 'generate.py', 'workflow': 'main.py'},
    'game_scene': {'rsi': 'code2rsi/workflow.py', 'harness': 'main.py', 'workflow': 'main.py'},
    'task_driven_game': {'rsi': 'code2rsi/workflow.py', 'harness': 'code2rsi/workflow.py'},
}

HARNESS_PREFIX = {'text_scene': ['--variant', 'harness'],
                  'game_scene': ['--variant', 'harness', '--stop-after', 'code']}
HARNESS_SUFFIX = {'dynamic_scene': ['baseline'], 'task_driven_game': ['baseline']}

MODEL_CONSENT = {'robot', 'deformable_object'}


def require_compute():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run task code on a compute node: sbatch --gpus=0 scripts/run.sbatch ...')


def environment():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    env.setdefault('PYBULLET_ROBOT_DATASET', str(ROOT / 'data/robot'))
    env.setdefault('PYBULLET_ROBOT_OUT', str(ROOT / 'outputs/robot'))
    return env


def run_script(script, args, *, python=None, cwd=None):
    require_compute()
    return subprocess.call([python or sys.executable, str(script), *args],
                           cwd=cwd or ROOT, env=environment())


def has_flag(options, name):
    return name in options or any(x.startswith(name + '=') for x in options)


def domain_options(kind, domain, script, options):
    if has_flag(options, '--help') or '-h' in options:
        return options
    if script.name == 'workflow.py' and not has_flag(options, '--config'):
        options = ['--config', str(ROOT / 'configs' / (domain + '.toml')), *options]
    if kind == 'harness':
        options = [*HARNESS_PREFIX.get(domain, []), *options, *HARNESS_SUFFIX.get(domain, [])]
    return options


def check_model_consent(parser, options):
    offline = any(flag in options for flag in ('--help', '-h', '--dry-run', '--no-llm')) or options == ['check']
    if offline:
        return options
    if '--allow-model-calls' not in options:
        parser.error('Generation requires --allow-model-calls')
    if not has_flag(options, '--model'):
        parser.error('Select a model with --model')
    return [x for x in options if x != '--allow-model-calls']


def dispatch(kind, argv=None):
    parser = argparse.ArgumentParser(description=f'Code2RSI {kind}; arguments after -- go to the domain CLI.')
    parser.add_argument('--domain', required=True, choices=ENTRIES)
    parser.add_argument('--python', default=sys.executable, help='Domain runtime interpreter')
    parser.add_argument('--plan', action='store_true', help='Print argv without importing a domain')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    require_compute()
    entry = ENTRIES[args.domain].get(kind)
    if entry is None:
        parser.error(f'{args.domain} has no {kind} pipeline; use its harness or an existing structure video')
    script = ROOT / 'domains' / args.domain / entry
    options = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    options = domain_options(kind, args.domain, script, options)
    if args.plan:
        print(json.dumps([args.python, str(script), *options], indent=2))
        return 0
    if kind == 'harness' and args.domain in MODEL_CONSENT:
        options = check_model_consent(parser, options)
    return run_script(script, options, python=args.python)

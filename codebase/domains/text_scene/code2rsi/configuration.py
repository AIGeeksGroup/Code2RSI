from __future__ import annotations
import re
import shutil
import tomllib
from pathlib import Path
from common import read_json
from layout import DEFAULT_OUTPUT_ROOT, model_directory

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT.parents[1] / 'data/text_scene/example.json'


def load_config(path: Path) -> dict:
    path = path.resolve()
    with path.open('rb') as f:
        cfg = tomllib.load(f)
    cfg['paths'].setdefault('output_root', str(DEFAULT_OUTPUT_ROOT))
    for key in ('work', 'cases', 'harness_repo', 'profile_home', 'output_root', 'harness_entry'):
        value = cfg['paths'].get(key, '')
        cfg['paths'][key] = str((path.parent / Path(value).expanduser()).resolve()) if value else ''
    if not cfg['paths']['work']:
        label = cfg['harness'].get('model') or 'model-unconfigured'
        cfg['paths']['work'] = str(Path(cfg['paths']['output_root']) / model_directory(label))
    cfg.setdefault('evaluation', {})
    if cfg.get('api_gateway', {}).get('secrets_file'):
        cfg['api_gateway']['secrets_file'] = str((path.parent / Path(cfg['api_gateway']['secrets_file']).expanduser()).resolve())
    for section, key, default in [('harness', 'node', 'node'), ('evaluation', 'blender_bin', 'blender')]:
        value = cfg[section].get(key, default)
        cfg[section][key] = str((path.parent / value).resolve()) if '/' in value else shutil.which(value) or value
    for section in ("harness", "evaluation"):
        options = cfg.setdefault(section, {})
        options["runtime_ro"] = [str((path.parent / Path(p).expanduser()).resolve())
                                 for p in options.get("runtime_ro", [])]
    for key in ('runs', 'rounds', 'proposal_tries'):
        value = cfg['optimization'][key]
        if type(value) is not int or value < 1:
            raise ValueError(f'optimization.{key} must be a positive integer')
    limit = cfg['optimization']['max_harness_calls']
    if type(limit) is not int or limit < 0:
        raise ValueError('optimization.max_harness_calls must be a nonnegative integer (0 means unlimited)')
    if type(cfg['optimization']['repairs']) is not int or cfg['optimization']['repairs'] < 0:
        raise ValueError('repairs must be a nonnegative integer')
    cfg['optimization'].setdefault('stop_on_target', True)
    if type(cfg['optimization']['stop_on_target']) is not bool:
        raise ValueError('optimization.stop_on_target must be boolean')
    target = cfg['optimization']['target']
    if type(target) not in (float, int) or not 0 <= target <= 100:
        raise ValueError('target must be finite and in [0,100]')
    if cfg['harness']['timeout_sec'] <= 0 or cfg['evaluation'].get('timeout_sec', 120) <= 0:
        raise ValueError('timeouts must be positive')
    mode = cfg['evaluation'].get('mode', 'blender')
    if mode not in {'static', 'blender', 'external'}:
        raise ValueError('evaluation.mode must be static, blender or external')
    if mode == 'external':
        cmd = cfg['evaluation'].get('command', [])
        if not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise ValueError('external evaluation requires explicit local argv')
        cfg['evaluation']['command'] = [str((path.parent / x).resolve()) if x.startswith('.') else x for x in cmd]
    workers = cfg.get('evaluation', {}).get('max_workers', 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('evaluation.max_workers must be an integer in [1,32]')
    return cfg


def load_cases(path: Path) -> list[dict]:
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError('cases must be a nonempty JSON list')
    cases, seen, output_names = [], set(), set()
    for i, row in enumerate(data):
        name = row.get('id', f'phygenbench_{row.get("source_index", i):03d}')
        prompt = row.get('prompt', row.get('caption'))
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in seen:
            raise ValueError('case ids must be unique filename-safe strings')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f'empty prompt: {name}')
        split = row.get('split', 'train')
        if split not in {'train', 'heldout'}:
            raise ValueError(f'invalid split: {name}')
        number = row.get('data_index')
        if number is not None and (type(number) is not int or number < 1 or number in output_names):
            raise ValueError('data_index must be unique positive integers')
        if number is not None:
            output_names.add(number)
        seen.add(name)
        cases.append({**row, 'id': name, 'prompt': prompt, 'task_type': 'blender_scene', 'split': split})
    return cases


def public_input(case):
    return {'id': case['id'], 'prompt': case['prompt'],
            'timeline': {'start_frame': 1, 'end_frame': 121, 'fps': 24}}


def harness_entry(cfg):
    return Path(cfg['paths'].get('harness_entry') or Path(cfg['paths']['harness_repo']) / 'apps/cli/lib/bin.js')


def dependency_errors(cfg):
    errors = []
    repo = cfg['paths']['harness_repo']
    if not repo or not harness_entry(cfg).is_file():
        errors.append('Set paths.harness_repo and paths.harness_entry to an installed DeepSeek Harness')
    if not shutil.which(cfg['harness']['node']):
        errors.append('Node executable missing')
    home = cfg['paths']['profile_home']
    if not home or not (Path(home) / 'profiles').is_dir():
        errors.append('Set paths.profile_home to a prepared DSH_HOME containing profiles/')
    if not cfg['harness'].get('model'):
        errors.append('harness.model must match the model selected in the DSH profile')
    if cfg['evaluation'].get('mode', 'blender') == 'blender' and not shutil.which(cfg['evaluation']['blender_bin']):
        errors.append('Set evaluation.blender_bin to a local Blender executable')
    return errors

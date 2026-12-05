from __future__ import annotations
import hashlib
import re
import shutil
import sys
import tomllib
from pathlib import Path
from common import read_json
from layout import DEFAULT_OUTPUT_ROOT, model_directory

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT.parents[1] / 'data/game_scene/example.json'


def load_cases(path):
    path = Path(path).resolve()
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError('Manifest must be a nonempty list')
    cases, seen = [], set()
    for row in data:
        name = row['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in seen:
            raise ValueError('Case IDs must be unique and filename-safe')
        seen.add(name)
        folder = path.parent / name
        prompt_file = folder / 'prompt.txt'
        prompt = prompt_file.read_text() if prompt_file.is_file() else row.get('prompt', row.get('task', ''))
        if not prompt.strip():
            raise ValueError(f'Empty prompt: {name}')
        reference = folder / 'reference.mp4'
        action_name = Path(row.get('action_labels', {}).get('files', {}).get('raw', 'actions_raw.parquet')).name
        actions = folder / action_name
        keys = [folder / 'frame_0.png']
        if not reference.is_file() or not actions.is_file() or not keys[0].is_file():
            raise ValueError(f'Missing local video, actions or keyframes: {folder}')
        fps, count = float(row['fps']), int(row['num_frames'])
        if fps <= 0 or count <= 0:
            raise ValueError('Invalid action timeline')
        signatures = {}
        for file in [reference, actions, *keys]:
            stat = file.stat()
            signatures[str(file)] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        cases.append({**row, 'id': name, 'prompt': prompt.strip(), 'task_type': 'nitro_world',
                      'split': row.get('split', 'example'),
                      'case_dir': str(folder), 'reference': str(reference), 'actions': str(actions),
                      'keyframe_paths': [str(p) for p in keys], 'source_files': signatures,
                      'fps': fps, 'num_frames': count})
    return cases


def public_input(case):
    return {'id': case['id'], 'prompt': case['prompt'],
            'timeline': {'fps': case['fps'], 'num_frames': case['num_frames'],
                         'duration_seconds': case['duration_seconds'],
                         'alignment': 'frame t is rendered before step(actions[t])'},
            'resolution': case['resolution'], 'actions': 'actions_raw.parquet',
            'keyframes': [Path(p).name for p in case['keyframe_paths']],
            'keyframe_times_seconds': case.get('observation_times_seconds'),
            'action_provenance': 'NitroGen model-inferred labels, not recorded controller inputs',
            'contract': 'world.py: World(), reset(), step(action_row), render() -> PIL.Image RGB'}


def stage_inputs(case, workspace):
    for source in [case['actions'], *case['keyframe_paths']]:
        source = Path(source)
        target = workspace / ('actions_raw.parquet' if str(source) == case['actions'] else source.name)
        if target.is_symlink():
            raise ValueError('Symlink in staged observations')
        shutil.copyfile(source, target)


def inputs_unchanged(case, workspace):
    for source in [case['actions'], *case['keyframe_paths']]:
        target = workspace / ('actions_raw.parquet' if source == case['actions'] else Path(source).name)
        if not target.is_file() or target.is_symlink():
            return False
        with target.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != case['input_hashes'][source]:
                return False
    return True


def load_config(path):
    path = Path(path).resolve()
    cfg = tomllib.loads(path.read_text())
    paths = cfg['paths']
    paths.setdefault('output_root', str(DEFAULT_OUTPUT_ROOT))
    for key in ('work', 'cases', 'harness_repo', 'profile_home', 'output_root', 'harness_entry'):
        value = paths.get(key, '')
        paths[key] = str((path.parent / Path(value).expanduser()).resolve()) if value else ''
    if not paths['work']:
        paths['work'] = str(Path(paths['output_root']) / model_directory(cfg['harness'].get('model') or 'unconfigured') / 'rsi')
    for section in ('harness', 'evaluation'):
        cfg.setdefault(section, {})
        cfg[section]['runtime_ro'] = [str((path.parent / p).resolve()) for p in cfg[section].get('runtime_ro', [])]
    cfg['evaluation'].setdefault('python', sys.executable)
    cfg['harness'].setdefault('node', 'node')
    for section, key in (('harness', 'node'), ('evaluation', 'python')):
        value = cfg[section][key]
        cfg[section][key] = str((path.parent / value).absolute()) if '/' in value else shutil.which(value) or value
    if cfg.get('api_gateway', {}).get('secrets_file'):
        cfg['api_gateway']['secrets_file'] = str((path.parent / cfg['api_gateway']['secrets_file']).resolve())
    opt = cfg['optimization']
    for key in ('runs', 'rounds', 'proposal_tries'):
        if type(opt[key]) is not int or opt[key] < 1:
            raise ValueError(f'optimization.{key} must be positive')
    for key in ('repairs', 'max_harness_calls'):
        if type(opt[key]) is not int or opt[key] < 0:
            raise ValueError(f'optimization.{key} must be nonnegative')
    if not 0 <= opt['target'] <= 100:
        raise ValueError('target must be in [0,100]')
    if cfg['evaluation'].get('mode', 'replay') not in {'static', 'replay'}:
        raise ValueError('evaluation.mode must be static or replay')
    if not 1 <= cfg['evaluation'].get('max_workers', 1) <= 32:
        raise ValueError('max_workers must be in [1,32]')
    return cfg


def harness_entry(cfg):
    return Path(cfg['paths'].get('harness_entry') or Path(cfg['paths']['harness_repo']) / 'apps/cli/lib/bin.js')


def dependency_errors(cfg):
    errors = []
    if not harness_entry(cfg).is_file():
        errors.append('Configure an installed local harness_repo / harness_entry')
    if not shutil.which(cfg['harness']['node']):
        errors.append('Node executable missing')
    if not (Path(cfg['paths']['profile_home']) / 'profiles').is_dir():
        errors.append('Configure profile_home containing profiles/')
    if not cfg['harness'].get('model'):
        errors.append('Set harness.model')
    return errors

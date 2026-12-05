from pathlib import Path
from urllib.parse import quote
import re

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / 'outputs/game_scene'


def model_directory(model):
    if not isinstance(model, str) or not model.strip() or model.strip() in {'.', '..'}:
        raise ValueError('An explicit model name is required for the output directory')
    return quote(model.strip(), safe='-_.')


def data_directory(case):
    number = case.get('data_index')
    if type(number) is int and number > 0:
        return f'data-{number}'
    name = case['id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('case ID is not a safe output name')
    return f'data-{name}'


def round_directory(version):
    if type(version) is not int or version < 1:
        raise ValueError('RSI version must be a positive integer')
    return 'base' if version == 1 else f'rsi_round{version - 1}'


def method_context(version):
    return {'method': 'harness-only' if version == 1 else 'harness-rsi',
            'method_folder': round_directory(version), 'state_version': version,
            'rsi_round': version - 1, 'rsi_version': version - 1,
            'uses_harness': True, 'rsi_optimization_applied': version > 1}


def output_rounds(case_folder):
    import json
    case_folder = Path(case_folder)
    index = case_folder / 'rounds.json'
    if index.is_file():
        rows = json.loads(index.read_text())['rounds']
        return [case_folder / round_directory(row['state_version']) for row in rows]
    if (case_folder / 'prepared.json').is_file():
        return [case_folder]
    return []

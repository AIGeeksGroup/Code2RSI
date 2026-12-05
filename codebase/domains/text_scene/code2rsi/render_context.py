from pathlib import Path
from common import read_json
from layout import round_directory


def render_context(scene, *, case_json=None, prompt_file=None, case_id=None,
                   variant=None, model=None, rsi_version=None, dataset=None):
    scene = Path(scene).resolve()
    parents = list(scene.parents)[:4]
    case_path = Path(case_json) if case_json else next(
        (p / 'case.json' for p in parents if (p / 'case.json').is_file()), None)
    case = read_json(case_path) if case_path else {}
    generation = next((read_json(p / 'generation.json') for p in parents
                       if (p / 'generation.json').is_file()), {})
    selection = next((read_json(p / 'selection.json') for p in parents
                      if (p / 'selection.json').is_file()), {})
    variant = variant or generation.get('variant')
    if not variant:
        for parent in parents:
            if (parent.name.startswith('rsi-') or parent.name == 'harness-only') and (parent / 'state.json').is_file():
                variant = 'harness-rsi'
                rsi_version = rsi_version or read_json(parent / 'state.json').get('version')
                break
    prompt = case.get('prompt', case.get('caption'))
    prompt_path = Path(prompt_file) if prompt_file else next(
        (p / 'prompt.txt' for p in parents if (p / 'prompt.txt').is_file()), None)
    if prompt_path:
        text = prompt_path.read_text(encoding='utf-8')
        if prompt is not None and prompt != text:
            raise ValueError('Task prompt differs between case.json and prompt file')
        prompt = text
    if case_id and case.get('id') and case_id != case['id']:
        raise ValueError('Task id differs from case.json')
    if variant == 'harness-rsi':
        rsi_version = rsi_version or generation.get('retained_version') or selection.get('version')
    else:
        rsi_version = None
    optimized = (rsi_version > 1) if rsi_version is not None else None
    method = variant
    label = {'harness': 'Harness', 'harness-rsi': 'Code2RSI'}.get(variant, 'not recorded')
    if variant == 'harness-rsi' and rsi_version == 1:
        method, label = 'harness-only', 'Harness only (initial baseline)'
    elif variant == 'harness-rsi' and optimized:
        label = f'Harness + RSI (optimized state of round {rsi_version - 1})'
    if variant == 'harness':
        method, label = 'harness-only', 'Harness only (initial baseline)'
    provenance = scene.parent / 'provenance.json'
    provenance = read_json(provenance) if provenance.is_file() else {}
    manual = provenance.get('origin') == 'local_compatibility_repair'
    if manual:
        label += ' + local compatibility repair'
    task_id = case_id or case.get('id')
    return {'task_id': task_id, 'task_prompt': prompt,
            'dataset': dataset or ('PhyGenBench' if str(task_id).startswith('phygenbench_') else None),
            'data_index': case.get('data_index'), 'split': case.get('split'),
            'method': method or 'unknown', 'method_name': label, 'pipeline_variant': variant,
            'model': model or generation.get('model'),
            'uses_harness': variant in ('harness', 'harness-rsi') if variant else None,
            'state_version': rsi_version,
            'method_folder': round_directory(rsi_version) if rsi_version else 'harness-only' if variant == 'harness' else variant,
            'rsi_round': rsi_version - 1 if rsi_version else 0 if variant == 'harness' else None,
            'rsi_version': rsi_version - 1 if rsi_version else 0 if variant == 'harness' else None,
            'rsi_stage': ('baseline' if rsi_version == 1 else 'optimized_state' if optimized else None),
            'rsi_optimization_applied': optimized if variant == 'harness-rsi' else False if variant else None,
            'source_origin': 'local_compatibility_repair' if manual else 'model_output' if variant else 'unknown',
            'manual_repair': manual,
            'selected_attempt': selection.get('selected_attempt') if not manual else None}

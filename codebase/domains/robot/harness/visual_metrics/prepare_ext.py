"""Snapshot sources and replay the 14 additional held-out scenes (eval_ext_tasks); no policy generation.

Same protocol as prepare.py (pybullet-visual-v1) with three differences: tasks come from the dataset's ext
set, candidate runs are <run>-ext14 (sources from _metrics_uniform/<run>-ext14.json), and the runtime is the
current harness/env (reference_answers/runtime plus the `family` dispatch; every other file is byte-identical,
which is asserted). References are the parametric policies in reference_answers/reference_policy.py applied to
each ext scene. Output: <root>/_visual_metrics/<model-dir>-ext14/.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENV = HERE.parent / 'env'
DATASET = HERE.parents[3] / 'data' / 'robot' / 'eval_ext_tasks'
RUNS = ('fixed_harness', 'rsi-1', 'rsi-2')
FAMILIES = ('pick_and_place', 'manipulation_rearrangement', 'push', 'pull', 'packing', 'assembly', 'open_drawer')
TASKS = tuple(f'{f}_{v}' for f in FAMILIES for v in 'ab')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = args.root / 'reference_answers'
    runtime = args.out / 'runtime'
    runtime.mkdir(exist_ok=True)
    for source in sorted((reference / 'runtime').glob('*.py')):
        current = ENV / source.name
        if source.name not in ('generated_runtime.py', 'task_catalog.py') and digest(source) != digest(current):
            raise ValueError(f'{source.name} differs between the frozen reference runtime and harness/env')
        shutil.copy2(current, runtime / source.name)
    shutil.copy2(HERE / 'reference_policy_ext.py', args.out / 'reference_policy.py')
    episodes = []
    for task in TASKS:
        folder = args.out / 'reference' / task
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATASET / task / 'task.json', folder / 'task.json')
        episodes.append(dict(id=f'reference/{task}', task=task, reference=True,
            policy=str(args.out / 'reference_policy.py'), source=str(HERE / 'reference_policy_ext.py'),
            task_source=str(DATASET / task / 'task.json')))
    for run in RUNS:
        tag = f'{run}-ext14'
        sources = json.loads((args.root / args.model_dir / '_metrics_uniform' / f'{tag}.json').read_text())['tasks']
        for task in TASKS:
            source = Path(sources[task]['source']).parent
            folder = args.out / run / task
            folder.mkdir(parents=True, exist_ok=True)
            missing_delivery = sources[task]['progress'] is None or not all((source / n).is_file() for n in ('generated.py', 'result.json'))
            for name in ('generated.py', 'task.json', 'result.json'):
                if (source / name).is_file():
                    shutil.copy2(source / name, folder / ('original_result.json' if name == 'result.json' else name))
            if not (folder / 'task.json').is_file():
                shutil.copy2(DATASET / task / 'task.json', folder / 'task.json')
            if missing_delivery:
                (folder / 'capture.json').write_text(json.dumps(dict(missing_delivery=True,
                    result=dict(success=False, error='Missing final policy or execution result'))) + '\n')
            if json.loads((folder / 'task.json').read_text()) != json.loads((args.out / 'reference' / task / 'task.json').read_text()):
                raise ValueError(f'{run}/{task}: reference and policy scene specifications differ')
            episodes.append(dict(id=f'{run}/{task}', task=task, reference=False,
                policy=str(folder / 'generated.py'), source=str(source / 'generated.py'),
                task_source=str(source / 'task.json'), missing_delivery=missing_delivery))
    for e in episodes:
        e['policy_sha256'] = digest(Path(e['policy'])) if Path(e['policy']).is_file() else None
        e['task_sha256'] = digest(args.out / e['id'] / 'task.json')
    manifest = dict(protocol='pybullet-visual-v1', model_dir=args.model_dir, task_set='ext', tasks=TASKS, runs=RUNS,
        run_tags=[f'{r}-ext14' for r in RUNS], source_selection='_metrics_uniform/<run>-ext14.json source manifests',
        runtime_sha256={p.name: digest(p) for p in sorted(runtime.glob('*.py'))}, episodes=episodes)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    def replay(e):
        folder = args.out / e['id']
        if e.get('missing_delivery'):
            print(e['id'], 'missing final delivery; visual scores will be zero', flush=True)
            return
        command = [sys.executable, str(HERE / 'capture.py'), '--policy', e['policy'],
                   '--task', str(folder / 'task.json'), '--runtime', str(runtime), '--out', str(folder)]
        if e['reference']:
            command.append('--reference')
        with (folder / 'capture.log').open('w') as log:
            env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))}
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=900, env=env)
        if result.returncode:
            raise RuntimeError(f'{e["id"]}: replay failed, see {folder}/capture.log')
        meta = json.loads((folder / 'capture.json').read_text())
        if e['reference'] and not meta['result']['success']:
            raise RuntimeError(f'{e["id"]}: reference task failed')
        if not e['reference']:
            recorded = json.loads((folder / 'original_result.json').read_text())
            if recorded['success'] != meta['result']['success']:
                raise RuntimeError(f'{e["id"]}: replay changed the recorded completion flag')
        print(e['id'], 'success=', meta['result']['success'], 'error=', bool(meta['result']['error']), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(replay, episodes))
    (args.out / 'capture_complete.json').write_text(json.dumps({'episodes': len(episodes)}) + '\n')


if __name__ == '__main__':
    main()

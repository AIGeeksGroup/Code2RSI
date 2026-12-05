"""Snapshot sources and replay the seven held-out tasks; no policy generation."""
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
TASKS = ('pick_and_place', 'manipulation_rearrangement', 'push', 'pull', 'packing', 'assembly', 'open_drawer')
RUNS = ('fixed_harness', 'rsi-1', 'rsi-2')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True, help='pybullet_robot output root')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model-dir', default='deepseek-v4.1-flash-clean')
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = args.root/'reference_answers'
    runtime = args.out/'runtime'
    runtime.mkdir(exist_ok=True)
    for source in sorted((reference/'runtime').glob('*.py')):
        shutil.copy2(source, runtime/source.name)
    shutil.copy2(reference/'reference_policy.py', args.out/'reference_policy.py')
    episodes = []
    for task in TASKS:
        folder = args.out/'reference'/task
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference/f'{task}_v1/task.json', folder/'task.json')
        episodes.append(dict(id=f'reference/{task}', task=task, reference=True,
            policy=str(args.out/'reference_policy.py'), source=str(reference/'reference_policy.py'),
            task_source=str(reference/f'{task}_v1/task.json')))
    for run in RUNS:
        existing = args.root/args.model_dir/'_metrics_uniform'/f'{run}.json'
        sources = json.loads(existing.read_text())['tasks']
        for task in TASKS:
            source = Path(sources[task]['source']).parent
            folder = args.out/run/task
            folder.mkdir(parents=True, exist_ok=True)
            missing_delivery = not all((source/name).is_file() for name in ('generated.py','result.json'))
            for name in ('generated.py', 'task.json', 'result.json'):
                if (source/name).is_file():
                    shutil.copy2(source/name, folder/('original_result.json' if name=='result.json' else name))
            if missing_delivery:
                (folder/'capture.json').write_text(json.dumps(dict(missing_delivery=True,
                    result=dict(success=False, error='Missing final policy or execution result')))+'\n')
            if json.loads((folder/'task.json').read_text()) != json.loads((args.out/'reference'/task/'task.json').read_text()):
                raise ValueError(f'{run}/{task}: reference and policy scene specifications differ')
            episodes.append(dict(id=f'{run}/{task}', task=task, reference=False,
                policy=str(folder/'generated.py'), source=str(source/'generated.py'),
                task_source=str(source/'task.json'), missing_delivery=missing_delivery))
    for e in episodes:
        e['policy_sha256'] = digest(Path(e['policy'])) if Path(e['policy']).is_file() else None
        e['task_sha256'] = digest(args.out/e['id']/'task.json')
    manifest = dict(protocol='pybullet-visual-v1', model_dir=args.model_dir,
        tasks=TASKS, runs=RUNS, source_selection='existing _metrics_uniform source manifests',
        runtime_sha256={p.name:digest(p) for p in sorted(runtime.glob('*.py'))}, episodes=episodes)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    def replay(e):
        folder=args.out/e['id']
        if e.get('missing_delivery'):
            print(e['id'], 'missing final delivery; visual scores will be zero', flush=True)
            return
        command=[sys.executable, str(HERE/'capture.py'), '--policy',e['policy'],
            '--task',str(folder/'task.json'), '--runtime',str(runtime), '--out',str(folder)]
        if e['reference']:
            command.append('--reference')
        with (folder/'capture.log').open('w') as log:
            env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','PASSWORD'))}
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=900,env=env)
        if result.returncode:
            raise RuntimeError(f'{e["id"]}: replay failed, see {folder}/capture.log')
        meta=json.loads((folder/'capture.json').read_text())
        if e['reference'] and not meta['result']['success']:
            raise RuntimeError(f'{e["id"]}: reference task failed')
        if not e['reference']:
            recorded=json.loads((folder/'original_result.json').read_text())
            if recorded['success'] != meta['result']['success']:
                raise RuntimeError(f'{e["id"]}: replay changed the recorded completion flag')
        print(e['id'], 'success=',meta['result']['success'], 'error=',bool(meta['result']['error']),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(replay,episodes))
    (args.out/'capture_complete.json').write_text(json.dumps({'episodes':len(episodes)})+'\n')


if __name__ == '__main__':
    main()

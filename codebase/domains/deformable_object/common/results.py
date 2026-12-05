import json
from pathlib import Path
import shutil

SCHEMA = 'code2rsi.deformable_object.result.v1'


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def write_feedback(folder, text, *, execution_ok, score=None, error=None):
    path = Path(folder) / 'feedback.json'
    write_json(path, dict(execution_ok=execution_ok, score=score, feedback=text, error=error))
    (Path(folder) / 'feedback.txt').write_text(text)
    return path.read_text()


def artifact(root, path):
    path = Path(path)
    return str(path.relative_to(root)) if path.is_file() and path.stat().st_size else None


def artifacts(root, folder, final=False):
    return {key: artifact(root, folder / name) for key, name in {
        'scene': 'scene_best.py' if final else 'scene.py',
        'video': 'simulated.mp4' if final else 'video.mp4',
        'physics': 'physics.json', 'metrics': 'metrics.json',
        'deformation': 'deformation.json',
        'feedback': 'feedback.json' if (folder / 'feedback.json').is_file() else 'feedback.txt',
    }.items()}


def summarize(out, *, harness, mode, model, task, run_id=None, rsi_round=0,
              exit_code=0, selection=None, error=None):
    out = Path(out)
    if not out.is_dir():
        return None
    info = read_json(out / 'run_info.json', {})
    rows = {r['round']: r for r in read_json(out / 'log.json', [])}
    rounds = []
    for folder in sorted(out.glob('round_[0-9]*')):
        if not folder.is_dir() or not folder.name[6:].isdigit():
            continue
        index = int(folder.name[6:])
        row = rows.get(index, {})
        files = artifacts(out, folder)
        rendered = bool(files['scene'] and files['video'])
        score = row.get('score') if harness in {'verifier', 'harness-rsi'} else None
        record = dict(schema=SCHEMA, round=index,
                      status='rendered' if rendered else 'failed',
                      score=dict(value=score, scale=[0, 10] if score is not None else None,
                                 source='verifier' if score is not None else None),
                      error=row.get('error') or row.get('api_error'), artifacts=files)
        write_json(folder / 'result.json', record)
        rounds.append(record)
    best = read_json(out / 'best.json', {})
    best_index = best.get('round')
    chosen = next((r for r in rounds if r['round'] == best_index and r['status'] == 'rendered'), None)
    if chosen:
        source = out / f'round_{best_index:02d}'
        for name in ('physics.json', 'metrics.json', 'deformation.json', 'feedback.json', 'feedback.txt'):
            if (source / name).is_file():
                shutil.copyfile(source / name, out / name)
    files = artifacts(out, out, final=True)
    delivered = bool(chosen and files['scene'] and files['video'])
    failure = error or info.get('error')
    status = 'completed' if exit_code == 0 and info.get('status') != 'failed' and delivered else 'failed'
    result = dict(schema=SCHEMA, harness=harness, mode=mode, backend='pybullet',
                  model=model, task=task, run_id=run_id, rsi_round=rsi_round,
                  status=status, exit_code=exit_code, delivered=delivered,
                  selected_round=best_index if chosen else None,
                  selection=selection or 'verifier_best',
                  score=chosen['score'] if chosen else dict(value=None, scale=None, source=None),
                  error=failure, artifacts=files, rounds=rounds,
                  round_count=len(rounds),
                  trace=artifact(out, out / 'session/events.jsonl'))
    write_json(out / 'result.json', result)
    return result

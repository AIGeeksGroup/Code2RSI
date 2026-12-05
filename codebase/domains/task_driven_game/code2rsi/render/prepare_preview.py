"""Snapshot one completed episode without changing the running experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import digest
from evaluation import parse_world


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--database', type=Path, required=True)
    p.add_argument('--episode-key', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    started = time.perf_counter()
    with sqlite3.connect(a.database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        row = db.execute('SELECT value FROM records WHERE key=?', (a.episode_key,)).fetchone()
    if row is None:
        raise ValueError('Episode is not complete or key does not exist')
    episode = json.loads(row[0])
    dataset = Path(__file__).resolve().parents[4] / 'data/task_driven_game/cases.json'
    case = next((c for c in json.loads(dataset.read_text()) if c['id'] == episode['case_id']), None)
    if digest(episode['files']) != episode['artifact_hash']:
        raise ValueError('Artifact hash mismatch')
    files = episode['files']
    blocks, inventory, supplies, spawn, errors = parse_world(
        files['scene.mcfunction'] + '\n' + files['addtask.mcfunction'])
    if errors:
        raise ValueError('Cannot faithfully parse scene commands: ' + '\n'.join(errors))
    blocks = {pos: name for pos, name in blocks.items() if name not in {'air', 'cave_air', 'void_air'}}
    if not blocks:
        raise ValueError('No visible blocks')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump({
            'schema': 1, 'kind': 'static_voxel_scene_preview',
            'created_at': datetime.now(timezone.utc).isoformat(),
            'database': str(a.database.resolve()), 'episode_key': a.episode_key,
            'episode': episode, 'case': case, 'task': json.loads(files['task.json']),
            'blocks': [[*pos, name] for pos, name in sorted(blocks.items())],
            'block_counts': dict(Counter(blocks.values())), 'spawn': spawn,
            'inventory': dict(inventory), 'supplies': dict(supplies),
            'preparation_seconds': time.perf_counter() - started,
            'limitations': [
                'Static construction visualization, not gameplay or task completion evidence.',
                'No Minecraft engine, physics, item use, crafting, or block updates are executed.',
                'Block state properties are omitted by the static parser. The renderer documents its visual approximations separately.',
                'Block identifiers are taken from the static parser, not validated against a Minecraft version.',
            ],
        }, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'Snapshot {a.episode_key} with {len(blocks)} blocks -> {a.output}', flush=True)


if __name__ == '__main__':
    main()

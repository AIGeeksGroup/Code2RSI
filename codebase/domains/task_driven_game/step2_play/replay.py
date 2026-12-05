"""Replay recorded LLM macros in a fresh live world, without any model calls.

Analogous to recovered step3a_replay_actions.py. Results are explicitly replay
results and do not count as an additional independent policy evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from play import Bridge, Store, compact_server, digest, progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Completed play directory')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        parser.error('run-id must be a directory name')
    source = args.source.resolve()
    original = Store(source/'results.sqlite3', readonly=True)
    manifest = original.get('manifest')
    decisions = sorted(original.records('decision/'), key=lambda pair: int(pair[0].split('/')[-1]))
    original.close()
    files = manifest['source']['episode']['files']
    if digest(files) != manifest['source']['episode']['artifact_hash']:
        raise ValueError('Build source hash mismatch')
    output = source.parent/args.run_id
    output.mkdir(exist_ok=False)
    store = Store(output/'results.sqlite3')
    store.put('manifest', {
        'stage': 'step2_replay', 'source_play': str(source),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'original_manifest': manifest,
        'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.iterdir() if p.suffix in {'.py', '.cjs'}},
        'policy': 'Replay saved LLM macros, no new decisions or API calls',
    })
    bridge = None
    start = time.perf_counter()
    summary = {'status': 'running', 'stage': 'step2_replay', 'task_completed': False,
               'api_requests': 0, 'actual_cost_usd_known': 0, 'source_play': str(source)}
    try:
        bridge = Bridge(store, args.run_id, output)
        with store.step(args.run_id, 'scene_setup_and_viewer'):
            state = bridge.call('init', timeout=360, output=str(output), files=files, record=True)
        initial = state
        store.put('initial_state', initial)
        events = []
        complete, details = progress(manifest['goal'], initial, state, events)
        for key, decision in decisions:
            if complete:
                break
            if 'choice' not in decision:
                continue
            with store.step(args.run_id, 'execute_actions', source_decision=key):
                result = bridge.call('act', actions=decision['choice']['actions'], timeout=180)
            events.extend(result['results'])
            state = result['state']
            complete, details = progress(manifest['goal'], initial, state, events, details.get('target_index', 0))
            store.put(key, {'choice': decision['choice'], 'outcome': result, 'completed': complete, 'progress': details})
            print(f'{key} completed={complete} inventory={state["inventory"]}', flush=True)
        summary.update(status='complete', task_completed=complete, progress=details, final_state=state)
    except Exception as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        if bridge:
            try:
                summary.update(bridge.close())
            except Exception as exc:
                summary['shutdown_error'] = str(exc)
        summary['video_recorded'] = bool(summary.get('video') and not summary['video'].get('error')
                                          and (output/'gameplay.webm').is_file())
        with store.step(args.run_id, 'compact_world'):
            compact_server(output)
        summary['wall_seconds'] = time.perf_counter()-start
        store.put('summary', summary)
        store.close()
        (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'video', 'final_state'}}, indent=2))
    return 0 if summary['task_completed'] and summary['video_recorded'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

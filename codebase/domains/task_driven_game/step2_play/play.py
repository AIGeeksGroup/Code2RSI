"""Adapted Step 1/2 task player from old_pwm/archive/pipeline/step1_play_task.py.

Preserves scene setup -> observation -> LLM short macros -> execute -> trajectory
recording -> task summary. Uses real Java Minecraft via Mineflayer for CPU-only
execution and extends navigation to the six dataset families. The fixed player
does not modify the build harness or its RSI state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'code2rsi'))
sys.path.insert(0, str(HERE.parents[2]))
from common import digest
from evaluation import parse_world
from experiment_store import Store
from api_harness import Client, CallStopped, transport
from framework.utils import providers
from run_experiment import component, configuration
from domains.task_driven_game.step2_play.tasks import contract, progress, SYSTEM, TOOLS


def batch_transport(payload, key, timeout):
    stop = Path(os.environ['MC_BATCH_STOP_FILE']) if os.environ.get('MC_BATCH_STOP_FILE') else None
    if stop and stop.exists():
        raise CallStopped('Batch stopped after an account or billing error')

    def mark(code):
        if stop and str(code) in {'401', '402', '403'}:
            try:
                with stop.open('x') as file:
                    json.dump({'http_status': code, 'time_utc': datetime.now(timezone.utc).isoformat(),
                               'reason': 'Account, permission or billing error. No new model calls.'}, file)
            except FileExistsError:
                pass
    try:
        response, http = transport(payload, key, timeout)
    except urllib.error.HTTPError as exc:
        mark(exc.code)
        raise
    if isinstance(response.get('error'), dict):
        mark(response['error'].get('code'))
    return response, http


class Bridge:
    def __init__(self, store, run_id, output):
        self.store, self.run_id = store, run_id
        self.responses = queue.Queue()
        self.sequence = 0
        self.log = (output/'backend.log').open('w')
        self.process = subprocess.Popen([os.environ['MC_NODE'], str(HERE/'minecraft_bridge.cjs')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, env={k:v for k,v in os.environ.items() if not k.endswith(('API_KEY','API_TOKEN'))})
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            for line in self.process.stdout:
                row = json.loads(line)
                if row['type'] == 'event':
                    self.store.event(self.run_id, row['kind'], {'backend_time_utc': row['time_utc'], **row['payload']})
                else:
                    self.responses.put(row)
        except Exception as exc:
            self.responses.put({'error': str(exc)})
        finally:
            self.responses.put({'error': 'Backend process closed'})

    def call(self, op, timeout=180, **values):
        self.sequence += 1
        self.process.stdin.write(json.dumps(dict(id=self.sequence, op=op, **values))+'\n')
        self.process.stdin.flush()
        try:
            row = self.responses.get(timeout=timeout)
        except queue.Empty:
            self.process.terminate()
            raise TimeoutError(f'Backend {op} timed out')
        if 'error' in row:
            raise RuntimeError(row['error'])
        if row.get('id') != self.sequence:
            raise RuntimeError('Backend response sequence mismatch')
        return row['value']

    def close(self):
        result = {}
        try:
            if self.process.poll() is None:
                result = self.call('close', timeout=60)
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    result['shutdown_warning'] = 'Backend required termination after returning its close result'
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait()
            self.thread.join(timeout=5)
            self.log.close()
        return result


def load_episode(args, config):
    root = Path(config['experiment']['output_root'])/config['model']['id'].split('/')[-1]
    database = root/'step1'/args.method/args.case_id/'results.sqlite3'
    key = f'episode/{args.build_run_id}/{args.method}/{args.case_id}/{args.phase}/round{args.round}/repeat1'
    with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True) as db:
        row = db.execute('SELECT value FROM records WHERE key=?', (key,)).fetchone()
    if row is None:
        raise ValueError('Selected completed build episode not found')
    episode = json.loads(row[0])
    if digest(episode['files']) != episode['artifact_hash']:
        raise ValueError('Build artifacts do not match their hash')
    case = next(c for c in json.loads(Path(config['experiment']['cases']).read_text()) if c['id'] == args.case_id)
    files = episode['files']
    missing = sorted({'scene.mcfunction', 'addtask.mcfunction', 'task.json'}-files.keys())
    if missing:
        raise ValueError('Build episode is missing required files: '+', '.join(missing))
    *_, errors = parse_world(files['scene.mcfunction']+'\n'+files['addtask.mcfunction'])
    if errors:
        raise ValueError('Build commands fail the supported command gate: '+'; '.join(errors))
    task = json.loads(files['task.json'])
    return root, {'database': str(database), 'episode_key': key, 'episode': episode, 'case': case, 'task': task}


def load_key():
    endpoint = providers.provider('deepseek')
    key_name = endpoint.key_name()
    if endpoint.api_key:
        return
    if not os.environ.get('GAMING_KEY_FILE'):
        raise ValueError(f'Set {key_name} or GAMING_KEY_FILE')
    path = Path(os.environ['GAMING_KEY_FILE'])
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().removeprefix('export ').partition('=')
        if sep and name.strip() == key_name:
            tokens = shlex.split(value, comments=True)
            if len(tokens) == 1:
                os.environ[key_name] = tokens[0]
                return
    raise ValueError('DeepSeek key unavailable; no model call made')


def compact_server(output):
    server = output/'server'
    if not server.exists():
        return
    properties = server/'server.properties'
    if properties.exists():
        lines = properties.read_text().splitlines()
        properties.write_text('\n'.join('rcon.password=[REDACTED]' if s.startswith('rcon.password=') else s for s in lines)+'\n')
    temp = output/'world.tar.gz.tmp'
    with tarfile.open(temp, 'w:gz', dereference=False) as archive:
        for p in server.iterdir():
            if not p.is_symlink():
                archive.add(p, arcname=p.name)
    temp.replace(output/'world.tar.gz')
    shutil.rmtree(server)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-run-id', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--case-id', required=True)
    p.add_argument('--method', choices=['fixed_harness','harness_rsi','rsi-1','rsi-2','rsi-3'], required=True)
    p.add_argument('--phase', choices=['train','heldout'], default='train')
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--max-decisions', type=int, default=12)
    p.add_argument('--budget-usd', type=float, default=0.05)
    p.add_argument('--allow-model-calls', action='store_true')
    p.add_argument('--record', action='store_true')
    p.add_argument('--inspect', action='store_true', help='Validate input without starting Minecraft or calling a model')
    args = p.parse_args()
    for name in [args.build_run_id,args.run_id,args.case_id]:
        component(name)
    if not 1 <= args.max_decisions <= 30 or not 0 < args.budget_usd <= 0.05:
        p.error('Pilot limits are 1..30 decisions and a positive budget up to $0.05')
    config = configuration(Path(__file__).resolve().parents[3] / 'configs/task_driven_game_gameplay.toml')
    root, source = load_episode(args, config)
    goal = contract(source['case'], source['task'])
    if args.inspect:
        print(json.dumps({'source': source['episode_key'], 'goal': goal}, indent=2)); return
    if not args.allow_model_calls:
        p.error('Actual play requires --allow-model-calls')
    load_key()
    output = root/'step2'/args.method/args.case_id/args.run_id
    output.mkdir(parents=True, exist_ok=False)
    store = Store(output/'results.sqlite3')
    config['model'].update(max_tokens=10240, max_request_bytes=80000, timeout_seconds=120)
    config['experiment']['max_calls_per_method'] = 60
    client = Client(config, store, args.run_id, args.budget_usd, authorized=True, sender=batch_transport)
    manifest = {'stage':'step2_play', 'created_at':datetime.now(timezone.utc).isoformat(),
        'source':source,'goal':goal,'player_config':config['model'], 'budget_usd':args.budget_usd,
        'max_decisions':args.max_decisions,'observation_mode':'structured live game state, no image input',
        'legacy_source':'old_pwm/archive/pipeline/step1_play_task.py',
        'legacy_source_sha256':'e5619fa5b0fb34fb4ad6aa23d17608944e436e91bc5bf9f8bbcba5c3d02a1c7e',
        'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir() if f.suffix in {'.py','.cjs'}},
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'record':args.record,
        'slurm_array_job_id':os.environ.get('SLURM_ARRAY_JOB_ID'),
        'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID'),
        'batch_manifest':os.environ.get('MC_BATCH_MANIFEST'),
        'source_reuse':'Adapted setup/observe/LLM short macro/execute/trajectory/summary loop from old_pwm. Backend changed to Mineflayer; six task contracts added.'}
    store.put('manifest',manifest)
    bridge = None; start = time.perf_counter(); events=[]; completed=False; details={}; state=None
    summary = {'status':'running','execution_ok':False,'task_completed':False,'decisions':0}
    try:
        if os.environ.get('MC_BATCH_STOP_FILE') and Path(os.environ['MC_BATCH_STOP_FILE']).exists():
            raise CallStopped('Batch account stop flag is set')
        bridge = Bridge(store,args.run_id,output)
        with store.step(args.run_id,'scene_setup_and_viewer'):
            state = bridge.call('init',timeout=360,output=str(output),files=source['episode']['files'],record=args.record)
        summary['execution_ok'] = True
        initial = state
        store.put('initial_state',initial)
        completed,details = progress(goal,initial,state,events)
        history=[]
        for decision in range(args.max_decisions):
            if completed:
                break
            observation={'task':source['case']['prompt'],'goal':goal,'progress':details,'state':state,'recent_actions':history[-8:]}
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(observation,ensure_ascii=False)}]
            response=client.call(messages,TOOLS,'player',f'decision{decision}',store,{'stage':'step2_play','case_id':args.case_id,'build_method':args.method,'decision':decision})
            message=response['choices'][0]['message']
            calls=message.get('tool_calls') or []
            if len(calls)!=1 or calls[0]['function']['name']!='act':
                history.append({'ok':False,'error':'Return exactly one act tool call with 1..4 actions'})
                store.put(f'decision/{decision}',{'message':message,'error':'invalid tool selection'})
                summary['decisions']=decision+1
                continue
            try:
                choice=json.loads(calls[0]['function']['arguments'])
                actions=choice['actions']
                if not isinstance(actions,list) or not 1<=len(actions)<=4:
                    raise ValueError('One to four actions required')
            except (ValueError,KeyError,TypeError) as exc:
                history.append({'ok':False,'error':str(exc)})
                store.put(f'decision/{decision}',{'message':message,'error':'invalid action arguments'})
                summary['decisions']=decision+1
                continue
            with store.step(args.run_id,'execute_actions',decision=decision):
                result=bridge.call('act',actions=actions,timeout=180)
            events.extend(result['results']);history.extend(result['results']);state=result['state']
            completed,details=progress(goal,initial,state,events,details.get('target_index',0))
            store.put(f'decision/{decision}',{'choice':choice,'outcome':result,'progress':details,'completed':completed})
            summary['decisions']=decision+1
            print(f'Decision {decision+1}: {[a["action"] for a in actions]}, completed={completed}, inventory={state["inventory"]}',flush=True)
        summary.update(status='complete',task_completed=completed,progress=details,final_state=state)
    except Exception as exc:
        summary.update(status='failed',error=f'{type(exc).__name__}: {exc}',final_state=state)
        print(summary['error'],flush=True)
    finally:
        if bridge:
            try:
                summary.update(bridge.close())
            except Exception as exc:
                summary['shutdown_error']=str(exc)
        summary['video_recorded'] = bool(summary.get('video') and
            not summary['video'].get('error') and (output/'gameplay.webm').is_file())
        calls=[v for _,v in store.records(f'call/{args.run_id}/')]
        summary.update(wall_seconds=time.perf_counter()-start,api_requests=len(calls),
            actual_cost_usd_known=sum(c.get('actual_cost_usd') or 0 for c in calls),
            reserved_or_actual_usd=sum(c['accounted_cost_usd'] for c in calls),
            prompt_tokens=sum(c.get('prompt_tokens') or 0 for c in calls),
            completion_tokens=sum(c.get('completion_tokens') or 0 for c in calls),
            unknown_usage_requests=sum(c.get('actual_cost_usd') is None for c in calls))
        with store.step(args.run_id,'compact_world'):
            compact_server(output)
        summary['wall_seconds'] = time.perf_counter()-start
        store.put('summary',summary);store.close()
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'video','final_state'}},indent=2),flush=True)
    return 0 if summary['status']=='complete' and completed else 1


if __name__ == '__main__':
    raise SystemExit(main())

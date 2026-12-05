"""Three valid RSI candidates continuing the actual fixed-harness round-zero artifacts.

Optimization and selection see training data only. The same frozen player evaluates
each candidate. Rejected candidates remain visible but do not become the reference.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'step2_play'))
from play import load_key, batch_transport
from common import digest
from configuration import public_input
from experiment_store import Store, encode, utc
from api_harness import Client, FileHarness, score_files
from optimizer import apply_proposal
from prompts import CONSTRUCT
from framework.rsi import optimizer_prompt
from run_experiment import component, configuration, dataset

PROPOSAL_TOOL = [{'type':'function','function':{
    'name':'submit_proposal', 'description':'Submit one complete reusable RSI guidance update for validation.',
    'parameters':{'type':'object','properties':{
        **{key:{'type':'string'} for key in ['diagnosis','hypothesis','predicted_behavior_change','summary_title','summary','physical_reflection']},
        'files':{'type':'array','minItems':1,'items':{'type':'object','properties':{
            'path':{'type':'string'},'content':{'type':'string'}},'required':['path','content'],'additionalProperties':False}},
        'delete':{'type':'array','items':{'type':'string'}},
    },'required':['diagnosis','hypothesis','predicted_behavior_change','summary_title','summary','files','delete'],
       'additionalProperties':False}}}]

OPTIMIZE = '''Improve the reusable Minecraft construction guidance from the supplied training evidence.
Submit your complete update through submit_proposal. Do not read or write virtual files.
The existing fixed harness and player are frozen. The constructor will EDIT the previous
retained artifacts, using the task, fixed static checker, and training-only gameplay feedback.
Diagnose the reference and last rejected candidate before proposing a falsifiable change.
Only AGENTS.md, skills/<name>/SKILL.md and harness/<name>.md may change. Prefer one concise
AGENTS.md update. These are reusable procedures, not per-task solutions. Do not include
dataset identifiers, exact case coordinates or copied task descriptions in retained files.
Do not change the model, tools, task goals, player, checker or budgets. Do not pre-supply
the final chopped, smelted or crafted item. Preserve task difficulty and required scene objects.
Explain how your guidance makes reachable resources and valid tasks while preserving passed checks.
The controller requires a genuine nonempty state change. It evaluates a candidate on training
tasks and accepts it only when training gameplay completions and mean static score do not
decrease and at least one strictly improves. Held-out results never enter selection.
Your output must be a submit_proposal call, not a statement that a file has been written.
Make one small actionable update. Keep each diagnostic field under 60 words and
the retained guidance under 1000 words. Do not repeatedly speculate about the player
implementation. Choose a supported construction improvement and submit it promptly.
'''


def metrics(rows):
    return {'cases':len(rows), 'completed':sum(bool(r['play'].get('task_completed')) for r in rows),
            'initially_satisfied':sum(bool(r['play'].get('progress',{}).get('initially_satisfied')) for r in rows),
            'mean_static_score':sum(r['episode']['score'] for r in rows)/len(rows) if rows else 0,
            'static_pass':sum(bool(r['episode']['final_pass']) for r in rows)}


def accepted(reference, candidate):
    if not reference or any(r['case']['split']!='train' for r in reference+candidate):
        raise ValueError('Selection requires training cases only')
    if {r['case']['id'] for r in reference}!={r['case']['id'] for r in candidate}:
        raise ValueError('Selection requires paired case sets')
    a,b=metrics(reference),metrics(candidate)
    return (b['completed']>=a['completed'] and b['mean_static_score']>=a['mean_static_score']
            and (b['completed']>a['completed'] or b['mean_static_score']>a['mean_static_score']))


def feedback(row):
    if row['case']['split']!='train':
        raise ValueError('Held-out gameplay must not enter optimizer/repair feedback')
    return {'task_type':row['case']['task_type'], 'static':row['episode']['attempts'][-1]['evaluation'],
            'gameplay':{k:v for k,v in row['play'].items() if k in ['task_completed','status','progress','error','decisions']},
            'actions':row.get('actions', [])[-8:],
            'artifact_excerpts':{k:v[:1600] for k,v in row['episode']['files'].items()}}


def read_play(directory):
    summary=json.loads((directory/'summary.json').read_text())
    actions=[]
    dbpath=directory/'results.sqlite3'
    if dbpath.exists():
        store=Store(dbpath,readonly=True)
        for _,value in sorted(store.records('decision/'),key=lambda x:int(x[0].split('/')[-1])):
            actions.extend(value.get('outcome',{}).get('results',[]))
        store.close()
    return summary,actions


def baseline(config, build_run, play_run):
    root=Path(config['experiment']['output_root'])/config['model']['id'].split('/')[-1]
    train,heldout,_=dataset(config)
    result=[]
    for case in train+heldout:
        db=root/'step1/fixed_harness'/case['id']/'results.sqlite3'
        key=f"episode/{build_run}/fixed_harness/{case['id']}/{case['split']}/round0/repeat1"
        store=Store(db,readonly=True);episode=store.get(key);store.close()
        if not episode or digest(episode['files'])!=episode['artifact_hash']:
            raise ValueError('Baseline artifact absent or modified: '+case['id'])
        playdir=root/'step2/fixed_harness'/case['id']/play_run
        summary,actions=read_play(playdir)
        store=Store(playdir/'results.sqlite3',readonly=True)
        manifest=store.get('manifest');store.close()
        source=manifest.get('source',{})
        if source and source['episode']['artifact_hash']!=episode['artifact_hash']:
            raise ValueError('Baseline play used a different map')
        result.append({'case':case,'episode':episode,'play':summary,'actions':actions,
                       'source_database':str(db),'source_key':key,'play_directory':str(playdir)})
    return root,result


def optimizer_feedback(row):
    value=feedback(row)
    return {'task_type':value['task_type'],'static_score':row['episode']['score'],
            'gameplay':value['gameplay'],'actions':value['actions'][-3:],
            'artifact_excerpts':{k:v[:800] for k,v in row['episode']['files'].items() if k!='task.json'}}


def propose(client, store, run_id, reference, state, rejected, round_id, all_cases, request_prefix='',
            physical_check=True):
    train=[r for r in reference if r['case']['split']=='train']
    examples={}
    for row in sorted(train,key=lambda r:(bool(r['play'].get('task_completed')),r['episode']['score'])):
        examples.setdefault(row['case']['task_type'],optimizer_feedback(row))
    compact_rejected=None
    if rejected:
        compact_rejected={'train_metrics':rejected['train_metrics'],
            'proposal':{k:rejected['proposal'].get(k) for k in ['hypothesis','predicted_behavior_change','summary']},
            'diagnostics':[{k:d[k] for k in ['task_type','gameplay']} for d in rejected.get('diagnostics',[])]}
    evidence={'reference_state':state,'reference_train_metrics':metrics(train),
              'training_failures':list(examples.values()),
              'evidence_policy':'One lowest-ranked training example per type, last three actions, scene excerpts at most 800 characters; previous rejection summarized',
              'last_rejected_candidate':compact_rejected,
              'selection_policy':'nondecreasing training gameplay completions and static mean, one strictly improved'}
    prompt=optimizer_prompt(OPTIMIZE, 'task_driven_game', physical_check)
    messages=[{'role':'system','content':prompt},{'role':'user','content':encode(evidence)}]
    for attempt in range(3):
        response=client.call(messages,PROPOSAL_TOOL,'harness_rsi',f'{request_prefix}optimizer/round{round_id}/try{attempt}',store,
            {'role':'optimizer','round':round_id,'proposal_attempt':attempt,'request_prefix':request_prefix},
            tool_choice='auto',max_tokens=10240,timeout_seconds=360)
        message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
        try:
            if len(calls)!=1 or calls[0]['function']['name']!='submit_proposal':
                raise ValueError('Exactly one submit_proposal call is required')
            proposal=json.loads(calls[0]['function']['arguments'])
            updated=apply_proposal(proposal,state,[c['id'] for c in all_cases],[r['case']['prompt'] for r in train])
        except (ValueError,KeyError,TypeError) as exc:
            store.put(f'proposal/round{round_id}/{request_prefix}try{attempt}',{'valid':False,'error':str(exc),'message':message})
            invalid={'finish_reason':response['choices'][0].get('finish_reason'),
                     'tool_arguments':[c.get('function',{}).get('arguments','')[:2000] for c in calls]}
            messages=[messages[0],{'role':'user','content':encode(dict(evidence,validation_error=str(exc),invalid_submission=invalid))}]
            continue
        store.put(f'proposal/round{round_id}',{'valid':True,'proposal':proposal,'state':updated,
                   'reference_state_hash':digest(state),'candidate_state_hash':digest(updated)})
        return updated,proposal
    raise RuntimeError(f'Round {round_id}: no valid changed proposal after three attempts; no fake candidate evaluation')


def program_optimization_loop(row,state,round_id,root,run_id,harness,study):
    case=row['case'];method=f'rsi-{round_id}'
    path=root/'step1'/method/case['id']/'results.sqlite3'
    store=Store(path)
    key=f"episode/{run_id}/{method}/{case['id']}/{case['split']}/round{round_id}/repeat1"
    if store.get(key):
        store.close();raise ValueError('Refusing to overwrite a candidate episode')
    outputs=dict(row['episode']['files']);attempts=[];start=time.perf_counter()
    store.put('parent',{'database':row['source_database'],'episode_key':row['source_key'],
              'artifact_hash':row['episode']['artifact_hash'],'state':state})
    try:
        for repair in range(2):
            inputs={'input.json':encode(public_input(case)),**state,
                    'feedback.json':encode(attempts[-1]['evaluation'] if attempts else row['episode']['attempts'][-1]['evaluation'])}
            if case['split']=='train':inputs['gameplay_feedback.json']=encode(feedback(row))
            prompt=CONSTRUCT+'''\nThis is a continuation of supplied artifacts, not a new independent scene.
Revise those artifacts using the retained guidance and feedback. Preserve passing checks
and existing scene structure where possible. Complete missing files when the parent failed.
Write actual edits with write_file and use check_world; a prose promise is not a file edit.
Do not remove required content or give final products to make gameplay easier.
'''
            session=harness.run(prompt=prompt,inputs=inputs,outputs=outputs,case=case,role='constructor',
                method='harness_rsi',session_id=f'{method}/{case["id"]}/repair{repair}',store=store,
                metadata={'round':round_id,'case_id':case['id'],'split':case['split'],'repair':repair,
                          'parent_artifact_hash':row['episode']['artifact_hash'],'state_hash':digest(state)},turns=4)
            outputs=session['files']
            with store.step(run_id,'static_evaluation',round=round_id,repair=repair):
                evaluation=score_files(case,outputs,root/'step1/_scratch')
            attempts.append({'repair':repair,'evaluation':evaluation,'generation_seconds':session['duration_seconds'],
                             'turns':session['turns'],'end_reason':session['end_reason']})
            if evaluation['all_checks_pass']:break
        episode={'method':method,'case_id':case['id'],'task_type':case['task_type'],'phase':case['split'],
                 'split':case['split'],'round':round_id,'repeat':1,'episode_id':key.split(f'episode/{run_id}/')[1],
                 'files':outputs,'artifact_hash':digest(outputs),'state_hash':digest(state),
                 'parent_artifact_hash':row['episode']['artifact_hash'],'parent_episode_key':row['source_key'],
                 'first_pass':attempts[0]['evaluation']['all_checks_pass'],'final_pass':attempts[-1]['evaluation']['all_checks_pass'],
                 'score':attempts[-1]['evaluation']['score'],'attempts':attempts,'wall_seconds':time.perf_counter()-start}
        store.put(key,episode);study.put(key,{k:v for k,v in episode.items() if k!='files'})
        print(f'BUILD r{round_id} {case["id"]} score={episode["score"]:.3f} changed={episode["artifact_hash"]!=row["episode"]["artifact_hash"]}',flush=True)
        return dict(row,episode=episode,source_database=str(path),source_key=key)
    finally:store.close()


def play_candidate(row,round_id,root,run_id,stop_file):
    case=row['case'];method=f'rsi-{round_id}'
    output=root/'step2'/method/case['id']/run_id
    command=[sys.executable,str(HERE.parent/'step2_play/play.py'),'--build-run-id',run_id,'--run-id',run_id,
             '--method',method,'--case-id',case['id'],'--phase',case['split'],'--round',str(round_id),
             '--max-decisions','12','--budget-usd','0.01','--allow-model-calls','--record']
    env=dict(os.environ,MC_BATCH_STOP_FILE=str(stop_file),OMP_NUM_THREADS='4')
    start=time.perf_counter()
    process=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if not (output/'summary.json').exists():
        output.mkdir(parents=True,exist_ok=True)
        summary={'status':'source_or_runner_failed','task_completed':False,'execution_ok':False,
                 'error':process.stdout[-2000:],'video_recorded':False,'wall_seconds':time.perf_counter()-start}
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    summary,actions=read_play(output)
    store=Store(output/'results.sqlite3')
    store.put('continuation_runner',{'returncode':process.returncode,'output':process.stdout,'round':round_id,
                                   'source_key':row['source_key']});store.close()
    print(f'PLAY r{round_id} {case["id"]} success={summary.get("task_completed")} status={summary["status"]}',flush=True)
    return dict(row,play=summary,actions=actions,play_directory=str(output))


def write_report(root,run_id,study,directory):
    calls=[v for _,v in study.records(f'call/{run_id}/')]
    play_calls=[]
    for round_id in range(1,4):
        for path in (root/'step2'/f'rsi-{round_id}').glob(f'*/{run_id}/results.sqlite3'):
            s=Store(path,readonly=True);play_calls.extend(v for _,v in s.records(f'call/{run_id}/'));s.close()
    all_calls=calls+play_calls+study.get('prior_billing',[])
    report={'run_id':run_id,'status':study.get('status'),'round0':'existing fixed_harness artifacts and play results',
            'baseline':study.get('baseline_metrics'),'rounds':dict(study.records('decision/')),
            'selected_round':study.get('selected_round',0),'api_requests':len(all_calls),
            'actual_cost_usd_known':sum(c.get('actual_cost_usd') or 0 for c in all_calls),
            'reserved_or_actual_usd':sum(c['accounted_cost_usd'] for c in all_calls),
            'unknown_usage_requests':sum(c.get('actual_cost_usd') is None for c in all_calls),
            'prompt_tokens':sum(c.get('prompt_tokens') or 0 for c in all_calls),
            'completion_tokens':sum(c.get('completion_tokens') or 0 for c in all_calls),
            'error':study.get('error')}
    temporary=directory/'report.tmp';temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(directory/'report.json')
    return report


def harness_evolution_loop(args):
    component(args.run_id)
    config=configuration(Path(__file__).resolve().parents[3] / 'configs/task_driven_game_gameplay.toml')
    root,reference=baseline(config,args.baseline_build,args.baseline_play)
    if args.inspect:
        print(json.dumps({'baseline':metrics(reference),'train':metrics([r for r in reference if r['case']['split']=='train']),
                          'rounds':3,'build_workers':8,'play_workers':6,'budget_upper_usd':.95},indent=2));return
    if not args.allow_model_calls:raise ValueError('Model calls are disabled; pass --allow-model-calls')
    load_key()
    directory=root/'step1/_continuations'/args.run_id
    directory.mkdir(parents=True,exist_ok=False)
    study=Store(directory/'results.sqlite3')
    stop_file=directory/'STOP.json';os.environ['MC_BATCH_STOP_FILE']=str(stop_file)
    prior_calls=[]
    for previous in args.prior_run:
        component(previous)
        prior=Store(root/'step1/_continuations'/previous/'results.sqlite3',readonly=True)
        if prior.records('decision/') or prior.get('status')!='failed':
            raise ValueError('Only failed pre-round submissions can be included as prior runs')
        prior_calls.extend(v for _,v in prior.records(f'call/{previous}/'))
        prior.close()
    prior_reserved=sum(c['accounted_cost_usd'] for c in prior_calls)
    study.put('prior_billing',prior_calls)
    config['experiment']['max_calls_per_method']=1800
    if prior_reserved>=.5:raise ValueError('Prior attempts exhausted construction budget')
    client=Client(config,study,args.run_id,1.0-2*prior_reserved,authorized=True,sender=batch_transport)
    harness=FileHarness(client,root/'step1/_scratch')
    state={'AGENTS.md':''};rejected=None;selected_round=0
    study.put('manifest',{'run_id':args.run_id,'created_at':utc(),'baseline_build':args.baseline_build,
              'baseline_play':args.baseline_play,'rounds':3,'config':config,'build_effective_allowance_usd':.5-prior_reserved,
              'prior_runs':args.prior_run,'prior_reserved_or_actual_usd':prior_reserved,
              'play_effective_allowance_per_episode_usd':.005,'aggregate_allowance_usd':.95,
              'selection':'Training-only Pareto improvement of gameplay completions and mean static score',
              'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
              'source_hashes':{str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in HERE.parent.glob('*/*.py')},
              'baseline_hashes':{r['case']['id']:r['episode']['artifact_hash'] for r in reference}})
    study.put('reference/0',reference);study.put('state/0',state)
    study.put('baseline_metrics',{'train':metrics([r for r in reference if r['case']['split']=='train']),
                                'heldout':metrics([r for r in reference if r['case']['split']=='heldout']),
                                'all':metrics(reference)})
    study.put('status','running')
    try:
        for round_id in range(1,4):
            print(f'[harness_evolution_loop] round {round_id} parent selected round={selected_round}',flush=True)
            with study.step(args.run_id,'optimizer',round=round_id):
                candidate_state,proposal=propose(client,study,args.run_id,reference,state,rejected,round_id,[r['case'] for r in reference],
                    physical_check=config.get('optimization',{}).get('physical_check',True))
            study.put(f'state/candidate{round_id}',candidate_state)
            (directory/f'proposal-round{round_id}.json').write_text(json.dumps(proposal,indent=2)+'\n')
            with ThreadPoolExecutor(max_workers=8) as pool:
                built=list(pool.map(lambda row:program_optimization_loop(row,candidate_state,round_id,root,args.run_id,harness,study),reference))
            with ThreadPoolExecutor(max_workers=6) as pool:
                candidate=list(pool.map(lambda row:play_candidate(row,round_id,root,args.run_id,stop_file),built))
            train=lambda rows:[r for r in rows if r['case']['split']=='train']
            decision=accepted(train(reference),train(candidate))
            study.put(f'decision/{round_id}',{'valid_proposal':True,'accepted':decision,'parent_round':selected_round,
                       'reference_train':metrics(train(reference)),'candidate_train':metrics(train(candidate)),
                       'candidate_heldout':metrics([r for r in candidate if r['case']['split']=='heldout']),
                       'candidate_all':metrics(candidate),'state_hash':digest(candidate_state),
                       'changed_artifacts':sum(a['episode']['artifact_hash']!=b['episode']['artifact_hash'] for a,b in zip(reference,candidate))})
            study.put(f'candidate/{round_id}',candidate)
            if decision:
                reference,state,selected_round=candidate,candidate_state,round_id;rejected=None
            else:
                rejected={'proposal':proposal,'train_metrics':metrics(train(candidate)),
                          'diagnostics':[feedback(r) for r in train(candidate) if not r['play'].get('task_completed')][:6]}
            study.put(f'reference/{round_id}',reference);study.put(f'state/{round_id}',state)
            study.put('selected_round',selected_round)
            write_report(root,args.run_id,study,directory)
            print(f'[harness_evolution_loop] round {round_id} accepted={decision} selected_round={selected_round}',flush=True)
            if stop_file.exists():raise RuntimeError('Batch account error stop flag set')
        study.put('status','complete')
    except BaseException as exc:
        client.stopped.set();study.put('status','failed');study.put('error',f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result=write_report(root,args.run_id,study,directory);study.close()
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    p.add_argument('--baseline-build',required=True)
    p.add_argument('--baseline-play',default='play-suite-20261108-2230')
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--allow-model-calls',action='store_true')
    p.add_argument('--prior-run',action='append',default=[])
    harness_evolution_loop(p.parse_args())

"""Single-case test-time RSI, following rsi_4dcode's State/Scoreboard harness_evolution_loop."""
import argparse
import json
import time
from pathlib import Path

from bench import Bench
from common import digest, read_json, write_json, source_hash
from configuration import load_cases, load_config
from execution import experiment_lock, locked_work, termination_signals
from harness_client import DeepSeekHarness
from optimizer import Optimizer, apply_proposal
from rsi_state import State, Scoreboard, evaluation_entry, now
from runtime import require_compute
from inputs import prepare_inputs
from layout import round_directory, method_context
from timeline import PREFIX_SECONDS, PREFIX_SCOPE


class Controller:
    def __init__(self, config, case=None, bench=None, optimizer=None, authorized=False):
        self.config = config
        if case is None:
            selected = config.get('benchmark', {}).get('cases', [])
            if len(selected) != 1:
                raise ValueError('Single-case test-time RSI requires exactly one benchmark.cases ID')
            case = next(c for c in load_cases(Path(config['paths']['cases'])) if c['id'] == selected[0])
        self.work = Path(config['paths']['work']) / case['id']
        self.work.mkdir(parents=True, exist_ok=True)
        self.case = prepare_inputs(case, self.work / 'inputs')
        self.cases = [self.case['id']]
        self.state = State(self.work)
        self.board = Scoreboard(self.work / 'scoreboard.yaml')
        self.pending_path = self.work / 'pending.json'
        self.attempts_path = self.work / 'attempts.jsonl'
        self.opt = config['optimization']
        harness = DeepSeekHarness(config, self.work, authorized)
        self.bench = bench or Bench(config, self.work, harness, self.integrity)
        self.optimizer = optimizer or Optimizer(harness)
        self.entry_config = {**config, 'test_agent': {'agent': 'nitro-harness',
                            'model': config['harness']['model'], 'effort': config['harness'].get('effort', 'high')}}

    def fingerprint(self):
        return digest({'config': self.config, 'case': self.case, 'implementation': source_hash()})

    def integrity(self):
        prepare_inputs(self.case, self.work / 'inputs')
        if read_json(self.work / 'experiment.json')['fingerprint'] != self.fingerprint():
            raise RuntimeError('Frozen experiment changed; use a new work directory')

    @locked_work
    def init(self):
        self.state.init()
        write_json(self.work / 'experiment.json', {'fingerprint': self.fingerprint(),
                   'case_id': self.case['id'], 'scope': 'single_case_test_time',
                   'seconds': self.case.get('duration_seconds', PREFIX_SECONDS)})

    def attempts(self):
        return [json.loads(line) for line in self.attempts_path.read_text().splitlines()] if self.attempts_path.exists() else []

    def evaluate(self, version, runs, title, summary):
        before = self.state.files()
        frozen = self.work / round_directory(version) / 'agent_state'
        if frozen.exists():
            stored = {p.relative_to(frozen).as_posix(): p.read_text()
                      for p in frozen.rglob('*') if p.is_file()}
            if stored != before:
                raise RuntimeError('Saved round guidance changed')
        else:
            frozen.mkdir(parents=True)
            for name, content in before.items():
                target = frozen / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        started = time.monotonic()
        result = self.bench.evaluate([self.case], before, version, runs)
        if self.state.files() != before or self.state.version() != version:
            raise RuntimeError('State changed during evaluation')
        self.integrity()
        elapsed = int((time.monotonic() - started) * 1000 / runs)
        rows = [{'score': r['score'], 'cost': None, 'duration_ms': elapsed,
                 'session_id': r['directory']} for r in result['cases'][0]['runs']]
        entry = evaluation_entry(self.entry_config, version, {self.case['id']: rows}, title, summary)
        write_json(self.work / 'evaluations' / f'v{version}.json', result)
        return entry

    @locked_work
    def baseline(self):
        self.integrity()
        if self.board.entries() or self.state.version() != 1 or any(self.state.files().values()):
            raise ValueError('Formal baseline requires an empty v1 state and empty scoreboard')
        entry = self.evaluate(1, 1, 'Formal Baseline (H1)', 'Empty Agent State on this case, first 6.7 seconds')
        if entry['score'] == 0:
            raise RuntimeError('Baseline delivered no valid replay; no reference was recorded')
        self.state.snapshot(1)
        self.board.append(entry)
        return entry

    def evidence(self, reference, attempts):
        records = []
        versions = [reference['version']]
        if attempts and attempts[-1]['decision'] == 'rejected':
            versions.append(attempts[-1]['version'])
        for version in versions:
            value = read_json(self.work / 'evaluations' / f'v{version}.json')
            for run in value['cases'][0]['runs']:
                path = self.work / run['directory'] / 'workspace/world.py'
                source = path.read_text() if path.is_file() else ''
                records.append({'version': version, 'evaluation': run['evaluation'],
                                'artifacts': {'world.py': source[:20000]},
                                'artifact_excerpt': {'world.py': {'total_chars': len(source), 'truncated': len(source) > 20000}}})
        return {'reference': reference, 'state': self.state.files(), 'attempts': attempts,
                'training_tasks': [{'id': self.case['id'], 'prompt': self.case['prompt'],
                                    'scope': 'single_case_test_time_' + PREFIX_SCOPE}],
                'construction_reflection': records}

    @locked_work
    def harness_evolution_loop(self, max_new_rounds=None):
        self.integrity()
        reference = self.board.reference()
        if reference is None:
            raise ValueError('Run baseline first')
        attempts = self.attempts()
        initial = len(attempts)
        while True:
            pending = read_json(self.pending_path) if self.pending_path.exists() else None
            if pending is None:
                if self.state.version() != reference['version']:
                    raise RuntimeError('Active state differs from the retained reference')
                if reference['score'] >= self.opt['target'] or len(attempts) >= self.opt['rounds']:
                    break
                if max_new_rounds and len(attempts) - initial >= max_new_rounds:
                    break
                self.state.snapshot(reference['version'])
                version = max([reference['version']] + [a['version'] for a in attempts]) + 1
                feedback = None
                for trial in range(self.opt['proposal_tries']):
                    try:
                        proposal = self.optimizer.propose({**self.evidence(reference, attempts),
                                  'admissibility_feedback': feedback}, self.work / 'proposals' / f'v{version}' / f'try{trial}')
                        apply_proposal(proposal, self.state.files(), self.cases, [self.case['prompt']])
                        break
                    except ValueError as exc:
                        feedback = str(exc)
                else:
                    raise RuntimeError(f'No admissible candidate: {feedback}')
                pending = {'version': version, 'reference_version': reference['version'],
                           'reference_score': reference['score'], 'proposal': proposal}
                write_json(self.pending_path, pending)
            version = pending['version']
            if any(a['version'] == version for a in attempts):
                reference = self.board.reference()
                self.state.restore(reference['version'])
                self.pending_path.unlink()
                continue
            self.state.restore(pending['reference_version'])
            self.state.apply(pending['proposal'], version)
            proposal = pending['proposal']
            entry = self.evaluate(version, self.opt['runs'], proposal['summary_title'], proposal['summary'])
            accepted = entry['score'] > pending['reference_score']
            if accepted:
                self.state.snapshot(version)
                if self.board.reference()['version'] != version:
                    self.board.append(entry)
                reference = entry
            else:
                self.state.restore(pending['reference_version'])
            attempts.append({'time': now(), **pending, 'score': entry['score'],
                             'decision': 'accepted' if accepted else 'rejected'})
            from execution import atomic_text
            atomic_text(self.attempts_path, ''.join(json.dumps(a, ensure_ascii=False) + '\n' for a in attempts))
            self.pending_path.unlink()
            print(f'[harness_evolution_loop] v{version}: {entry["score"]} — {attempts[-1]["decision"]}', flush=True)
        return reference

    def retained_world(self, version=None):
        entry = self.board.reference() if version is None else next((e for e in self.board.entries() if e['version'] == version), None)
        if entry is None:
            raise ValueError('Requested version is not a retained version')
        return self.work / entry['cases'][0]['runs'][0]['session_id'] / 'workspace/world.py'

    def round_records(self):
        entries = self.board.entries()
        if not entries:
            return []
        baseline = entries[0]
        decisions = [{'version': 1, 'reference_version': None, 'decision': 'base', 'score': baseline['score']},
                     *self.attempts()]
        rows = []
        for decision in decisions:
            version = decision['version']
            evaluation = read_json(self.work / 'evaluations' / f'v{version}.json')
            run = evaluation['cases'][0]['runs'][0]
            retained = version if decision['decision'] != 'rejected' else decision['reference_version']
            rows.append({**method_context(version), 'case_id': self.case['id'],
                         'decision': decision['decision'], 'score': decision['score'],
                         'parent_state_version': decision['reference_version'],
                         'retained_state_version_after_round': retained,
                         'world': str(self.work / run['directory'] / 'workspace/world.py'),
                         'agent_state': str(self.work / round_directory(version) / 'agent_state'),
                         'evaluation': evaluation})
        return rows

    def report(self):
        self.integrity()
        path = self.work / 'report.json'
        write_json(path, {'scope': 'single_case_test_time', 'case_id': self.case['id'],
                         'seconds': self.case.get('duration_seconds', PREFIX_SECONDS),
                         'reference': self.board.reference(), 'attempts': self.attempts(),
                         'rounds': self.round_records()})
        return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3] / 'configs/game_scene.toml')
    p.add_argument('--case-id', required=True)
    p.add_argument('--allow-model-calls', action='store_true')
    p.add_argument('--max-new-rounds', type=int)
    p.add_argument('command', choices=('init', 'baseline', 'run', 'report'))
    args = p.parse_args(argv)
    require_compute()
    cfg = load_config(args.config)
    cfg['benchmark'] = {'cases': [args.case_id]}
    if args.command in {'baseline', 'run'} and not args.allow_model_calls:
        p.error('Model calls are disabled; pass --allow-model-calls')
    controller = Controller(cfg, authorized=args.allow_model_calls)
    with termination_signals(), experiment_lock(controller.work):
        result = controller.harness_evolution_loop(args.max_new_rounds) if args.command == 'run' else getattr(controller, args.command)()
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

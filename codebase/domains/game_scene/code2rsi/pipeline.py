import copy
from pathlib import Path
import shutil

from common import read_json, write_json
from inputs import prepare_inputs
from layout import method_context, round_directory
from timeline import PREFIX_SECONDS


def publish_round(case, row, out, cfg, prepare_fn, *, prepare_outputs=True,
                  max_frames=None, condition_fps=24):
    folder = out / round_directory(row['state_version'])
    folder.mkdir(parents=True, exist_ok=True)
    code = folder / 'step1_code/world.py'
    source = Path(row['world'])
    run = row.get('evaluation', {}).get('cases', [{}])[0].get('runs', [{}])[0]
    invalid = run.get('evaluation', {}).get('execution_ok') is False
    has_world = source.is_file() and not source.is_symlink()
    if not has_world and not invalid:
        raise RuntimeError('Completed runnable round has no source world')
    if code.exists() and (not has_world or code.read_bytes() != source.read_bytes()):
        raise RuntimeError('Refusing to overwrite a previously exported round')
    if has_world and not code.exists():
        code.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, code)
    source_state = Path(row['agent_state'])
    target_state = folder / 'agent_state'
    if not target_state.exists():
        shutil.copytree(source_state, target_state)
    else:
        def state_files(root):
            return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}
        if state_files(target_state) != state_files(source_state):
            raise RuntimeError('Exported round guidance changed')
    metadata = {**row, 'world': 'step1_code/world.py' if has_world else None, 'agent_state': 'agent_state',
                'source_world': str(source), 'source_agent_state': str(source_state),
                'duration_limit_seconds': PREFIX_SECONDS}
    saved = folder / 'round.json'
    if saved.exists() and read_json(saved) != metadata:
        raise RuntimeError('Exported round metadata changed')
    write_json(saved, metadata)
    if prepare_outputs and not (folder / 'prepared.json').exists():
        if not invalid:
            prepare_fn(case, code, folder, config=cfg['evaluation'], max_frames=max_frames,
                       condition_fps=condition_fps)
    return {k: v for k, v in metadata.items() if k != 'evaluation'} | {
        'folder': folder.name, 'prepared': (folder / 'prepared.json').is_file()}


def build_case(case, out, config, prepare_fn, *, authorized=False, variant='harness-rsi',
               world_code=None, prepare_outputs=True, max_frames=None, condition_fps=24):
    out = Path(out).resolve()
    if (out / 'prepared.json').exists() or (out / 'step1_code').exists():
        raise ValueError('Legacy flat output: leave it intact and choose a new run directory')
    if (out / 'rounds.json').exists() and read_json(out / 'rounds.json')['case_id'] != case['id']:
        raise ValueError('Output directory belongs to a different case')
    out.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(config)
    if cfg.get('api_gateway'):
        cfg['api_gateway'].setdefault('budget_root', str(out))
    case = prepare_inputs(case, out / 'inputs')
    rows = []

    def publish(records, retained_version):
        exported = [publish_round(case, row, out, cfg, prepare_fn, prepare_outputs=prepare_outputs,
                    max_frames=max_frames, condition_fps=condition_fps) for row in records]
        write_json(out / 'rounds.json', {'case_id': case['id'], 'layout_version': 2,
                   'scope': 'single_case_test_time', 'seconds': case.get('duration_seconds', PREFIX_SECONDS),
                   'retained_state_version': retained_version,
                   'retained_folder': round_directory(retained_version), 'rounds': exported})
        return exported

    if world_code is not None or variant == 'harness':
        work = out / '_baseline'
        if world_code is None:
            from generate import generate
            world_code = generate(case, work, cfg, authorized)
        state = work / 'agent_state'
        state.mkdir(parents=True, exist_ok=True)
        (state / 'AGENTS.md').write_text('')
        row = {**method_context(1), 'case_id': case['id'], 'decision': 'base',
               'parent_state_version': None, 'retained_state_version_after_round': 1,
               'world': str(Path(world_code).resolve()), 'agent_state': str(state),
               'source_kind': 'provided_world' if not (work / 'generation.json').exists() else 'harness'}
        rows = publish([row], 1)
    else:
        from workflow import Controller
        cfg['paths']['work'] = str(out / '_rsi')
        controller = Controller(cfg, case=case, authorized=authorized)
        if not controller.state.root.exists():
            controller.init()
        if controller.board.reference() is None:
            controller.baseline()
        rows = publish(controller.round_records(), controller.board.reference()['version'])
        while True:
            before = len(controller.attempts())
            controller.harness_evolution_loop(max_new_rounds=1)
            rows = publish(controller.round_records(), controller.board.reference()['version'])
            controller.report()
            if len(controller.attempts()) == before:
                break
    return rows

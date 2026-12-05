from __future__ import annotations
import ast
import math
import subprocess
import shutil
import tempfile
from pathlib import Path
from common import artifact_hash, read_json, write_json
from harness_client import HarnessFailure
from sandbox_blender import run_blender

def result(checks, metric, execution_ok=None):
    return {'score': 100.0 * sum(c['ok'] for c in checks) / len(checks),
            'metric': metric, 'checks': checks, 'execution_ok': execution_ok,
            'physical_correctness': None, 'task_completed': None,
            'all_checks_pass': all(c['ok'] for c in checks)}


def evaluate_static(case, workspace):
    p = workspace / 'scene.py'
    checks = []
    def add(name, ok, detail):
        checks.append({'name': name, 'ok': bool(ok), 'detail': detail})
    valid = p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 200000
    add('scene_file', valid, 'scene.py must be a regular nonempty file <=200k bytes')
    if not valid:
        return result(checks, 'blender_syntax_contract')
    try:
        tree = ast.parse(p.read_text(encoding='utf-8'))
        compile(tree, str(p), 'exec')
    except (SyntaxError, UnicodeError, ValueError) as exc:
        add('python_syntax', False, str(exc))
        r = result(checks, 'blender_syntax_contract'); r['score'] = 0.0
        return r
    add('python_syntax', True, 'Python parses and compiles; code has not been executed')
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'create_scene']
    valid = len(functions) == 1
    if valid:
        args = functions[0].args
        valid = (len(args.posonlyargs) + len(args.args) == len(args.defaults)
                 and all(x is not None for x in args.kw_defaults))
    add('create_scene_contract', valid, 'Exactly one top-level synchronous create_scene callable without arguments')
    r = result(checks, 'blender_syntax_contract')
    if not valid:
        r['score'] = 0.0
    return r


def validate_external(value):
    if not isinstance(value, dict):
        raise ValueError('evaluator must return an object')
    score = value.get('score')
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError('evaluator score must be finite in [0,100]')
    if not isinstance(value.get('metric'), str) or not value['metric']:
        raise ValueError('evaluator must name its metric')
    if not isinstance(value.get('checks'), list) or not value['checks']:
        raise ValueError('evaluator must supply nonempty checks')
    for c in value['checks']:
        if not isinstance(c, dict) or not isinstance(c.get('name'), str) or type(c.get('ok')) is not bool:
            raise ValueError('checks require name and boolean ok')
    if type(value.get('execution_ok')) is not bool:
        raise ValueError('execution_ok must be a boolean')
    if 'all_checks_pass' in value and type(value['all_checks_pass']) is not bool:
        raise ValueError('all_checks_pass must be a boolean')
    if value.get('all_checks_pass') and not all(c['ok'] for c in value['checks']):
        raise ValueError('all_checks_pass conflicts with failed checks')
    return value


def evaluate_blender(case, workspace, directory, config):
    syntax = evaluate_static(case, workspace)
    if not syntax['all_checks_pass']:
        return {**syntax, 'score': 0.0, 'metric': 'blender_execution_contract', 'execution_ok': False}
    output = directory / 'blender-checks.json'
    output.unlink(missing_ok=True)
    probe = Path(__file__).with_name('blender_probe.py')
    render = probe.parents[3] / 'framework/backends/blender_render.py'
    argv = [config['blender_bin'], '--threads', str(config.get('threads', 2)), '--background', '--factory-startup', '--disable-autoexec',
            '--python-exit-code', '3', '--python', str(probe), '--']
    before = artifact_hash(workspace)
    try:
        with tempfile.TemporaryDirectory(prefix='blender-build-') as build_tmp, \
                tempfile.TemporaryDirectory(prefix='blender-score-') as score_tmp:
            build, score = Path(build_tmp), Path(score_tmp)
            scene = (workspace / 'scene.py').resolve()
            blend = build / 'scene.blend'
            timeout = config.get('timeout_sec', 120)
            runtimes = config.get('runtime_ro', [])
            run_blender(argv + ['--scene-code', str(scene), '--output', str(blend)],
                        build, [probe, render, scene], [build], directory / 'blender-check.log',
                        timeout, runtimes)
            if not blend.is_file() or blend.is_symlink() or not 0 < blend.stat().st_size <= 500_000_000:
                raise HarnessFailure('scene did not deliver a regular .blend file')
            delivered = score / 'scene.blend'
            shutil.copyfile(blend, delivered)
            results = score / 'results'
            results.mkdir()
            checks = results / 'blender-checks.json'
            run_blender(argv + ['--blend-file', str(delivered), '--output', str(checks)],
                        results, [probe, render, delivered], [results], directory / 'blender-score.log',
                        timeout, runtimes)
            if checks.is_file() and not checks.is_symlink() and checks.stat().st_size <= 1_000_000:
                value = validate_external(read_json(checks))
                expected = ['create_scene_execution'] + [f'{kind}_frame_{frame}'
                            for frame in (1, 61, 121)
                            for kind in ('mesh_geometry', 'finite_geometry', 'nonzero_surface')]
                if [c['name'] for c in value['checks']] != expected:
                    raise HarnessFailure('unexpected Blender check set')
                write_json(output, result(value['checks'], 'blender_execution_contract', True))
    except (HarnessFailure, subprocess.TimeoutExpired) as exc:
        log = directory / 'blender-check.log'
        detail = ''
        if log.is_file():
            with log.open('rb') as f:
                f.seek(max(0, f.seek(0, 2) - 8000))
                detail = f.read().decode(errors='replace')
        r = result([{'name': 'blender_execution', 'ok': False, 'detail': str(exc) + '\n' + detail}],
                   'blender_execution_contract', False)
    else:
        if not output.is_file() or output.is_symlink() or output.stat().st_size > 1000000:
            r = result([{'name': 'blender_probe_delivery', 'ok': False,
                         'detail': 'Blender exited without a valid probe result; scene may exit prematurely'}],
                       'blender_execution_contract', False)
        else:
            r = validate_external(read_json(output))
    if before != artifact_hash(workspace):
        raise RuntimeError('scene execution modified source artifacts')
    return r

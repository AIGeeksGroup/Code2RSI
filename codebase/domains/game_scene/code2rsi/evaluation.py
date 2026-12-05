import ast
import subprocess
from common import artifact_hash
from replay import run_world
from media import ffmpeg_binary


def result(checks, execution_ok=None):
    return {'score': 100.0 if all(c['ok'] for c in checks) else 0.0,
            'checks': checks, 'metric': 'nitro_world_syntax_contract',
            'execution_ok': execution_ok, 'all_checks_pass': all(c['ok'] for c in checks),
            'physical_correctness': None, 'task_completed': None}


def evaluate_static(case, workspace):
    path = workspace / 'world.py'
    checks = []
    valid = path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 200000
    checks.append({'name': 'world_file', 'ok': valid})
    if not valid:
        return result(checks)
    try:
        tree = ast.parse(path.read_text())
        compile(tree, str(path), 'exec')
    except (SyntaxError, UnicodeError, ValueError) as exc:
        return result(checks + [{'name': 'python_syntax', 'ok': False, 'detail': str(exc)}])
    worlds = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'World']
    methods = {n.name for n in worlds[0].body if isinstance(n, ast.FunctionDef)} if len(worlds) == 1 else set()
    checks.append({'name': 'world_interface', 'ok': {'reset', 'step', 'render'} <= methods})
    return result(checks)


def evaluate_replay(case, workspace, directory, config):
    static = evaluate_static(case, workspace)
    if not static['all_checks_pass']:
        return {**static, 'execution_ok': False}
    before = artifact_hash(workspace)
    try:
        value = run_world(case, workspace / 'world.py', directory / 'replay-check', config=config, probe=True)
        if value['execution_ok']:
            run_world(case, workspace / 'world.py', directory / 'scored-replay', config=config)
            visual = compare_replay(case['reference'], directory / 'scored-replay/replay.mp4',
                                    case['num_frames'] / case['fps'], ffmpeg_binary(config.get('ffmpeg')))
            value['contract_score'] = value['score']
            value['score'] = value['score'] / 100 * visual['score']
            value['metric'] = 'nitro_local_proxy_similarity'
            value['visual_proxy'] = visual
    except (RuntimeError, TimeoutError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        value = result([{'name': 'world_execution', 'ok': False, 'detail': str(exc)}], False)
    if artifact_hash(workspace) != before:
        raise RuntimeError('World execution changed generated source')
    return value


def compare_replay(reference, replay, seconds, ffmpeg):
    import numpy as np
    def frames(path):
        raw = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-i', str(path), '-t', str(seconds),
                              '-vf', 'fps=2,scale=64:36', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                              '-threads', '1', 'pipe:1'], check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36, 64, 3).astype(np.float32) / 255
    a, b = frames(reference), frames(replay)
    if a.shape != b.shape or len(a) < 2:
        raise RuntimeError('Reference and replay timelines differ in local scoring')
    color = float(np.abs(a - b).mean())
    edges = float((np.abs(np.diff(a, axis=1) - np.diff(b, axis=1)).mean() +
                   np.abs(np.diff(a, axis=2) - np.diff(b, axis=2)).mean()) / 4)
    motion = float(np.abs(np.diff(a, axis=0) - np.diff(b, axis=0)).mean() / 2)
    return {'score': 100 * max(0, 1 - (.5 * color + .3 * edges + .2 * motion)),
            'color_mae': color, 'edge_mae': edges, 'motion_mae': motion,
            'seconds': seconds, 'sample_fps': 2, 'resolution': [64, 36],
            'note': 'Low-resolution local appearance/edge/motion proxy, not semantic or physical correctness'}

import os
import sys
from pathlib import Path
from common import read_json
from execution import run_process
from framework.isolation import command, clean_env, runtime_paths
from media import ffmpeg_binary
from runtime import require_compute


def run_world(case, world, output, *, config=None, probe=False, max_frames=None):
    require_compute()
    config = config or {}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    world = Path(world).resolve(strict=True)
    actions = Path(case['actions']).resolve(strict=True)
    core = Path(__file__).resolve().parent
    python = Path(config.get('python', sys.executable)).absolute()
    runtimes = runtime_paths([python.parent.parent.resolve(), python.resolve().parent.parent,
                             *config.get('runtime_ro', [])], private=[world, actions, output])
    argv = [str(python), str(core / 'replay_worker.py'), '--world', str(world),
            '--actions', str(actions), '--output', str(output), '--fps', str(case['fps']),
            '--width', str(case['resolution'][0]), '--height', str(case['resolution'][1]),
            '--expected-frames', str(case['num_frames'])]
    if max_frames is not None:
        if max_frames < 1 or max_frames > case['num_frames']:
            raise ValueError('max_frames must be in [1, num_frames]')
        argv += ['--max-frames', str(max_frames)]
    if probe:
        argv += ['--probe']
    else:
        ffmpeg = ffmpeg_binary(config.get('ffmpeg'))
        runtimes.append(Path(ffmpeg))
        argv += ['--ffmpeg', ffmpeg]
    cmd = command(argv, output, readonly=[core, world, actions, *dict.fromkeys(runtimes)], writable=[output])
    env = clean_env()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    result_path = output / 'result.json'
    result_path.unlink(missing_ok=True)
    code = run_process(cmd, output, env, output / 'worker.log', config.get('timeout_sec', 300))
    if code or not result_path.is_file() or result_path.is_symlink():
        raise RuntimeError(f'World execution failed ({code}); inspect {output / "worker.log"}')
    return read_json(result_path)

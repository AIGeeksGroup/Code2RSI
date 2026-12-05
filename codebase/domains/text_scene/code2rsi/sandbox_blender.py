from pathlib import Path
import shutil

from harness_client import local_process
from framework.isolation import check, clean_env, command, runtime_paths


def run_blender(argv, cwd, readonly, writable, log, timeout, runtime_ro=()):
    check()
    binary = shutil.which(argv[0])
    if binary is None:
        raise RuntimeError(f"Blender executable not found: {argv[0]}")
    binary = Path(binary).resolve()
    runtimes = runtime_paths([binary, *runtime_ro], private=[cwd, *readonly, *writable])
    env = clean_env()
    env['CUDA_VISIBLE_DEVICES'] = ''
    sandbox = command([str(binary), *argv[1:]], cwd,
                      readonly=[*runtimes, *readonly], writable=writable)
    return local_process(sandbox, cwd, env, log, timeout)

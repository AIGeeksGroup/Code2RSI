from __future__ import annotations

import glob
import grp
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache

PROJECT = Path(__file__).resolve().parents[1]
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64")


def clean_env(pass_env=()):
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp/home",
           "LANG": "C.UTF-8", "TMPDIR": "/tmp"}
    for name in pass_env:
        if (not re.fullmatch(r"[A-Z][A-Z0-9_]*", name)
                or name.startswith(("LD_", "PYTHON", "APPTAINER", "SINGULARITY"))
                or name in {"PATH", "HOME", "TMPDIR", "DSH_HOME", "NODE_OPTIONS"}):
            raise ValueError(f"Unsafe inherited environment variable: {name}")
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def runtime_paths(paths, private=()):
    protected = [PROJECT, *(Path(p).resolve() for p in private)]
    result = []
    for value in paths:
        path = Path(value).resolve(strict=True)
        if any(path == p or path in p.parents for p in protected) or PROJECT in path.parents:
            raise ValueError(f"Runtime mount overlaps private files: {path}")
        if path == Path.home() or path in Path.home().parents or str(path) in ("/tmp", "/var", "/run", "/etc"):
            raise ValueError(f"Runtime mount is too broad: {path}")
        result.append(path)
    return result


@lru_cache(maxsize=1)
def _account_files():
    folder = Path(tempfile.mkdtemp(prefix="code2rsi-account-"))
    user, group = pwd.getpwuid(os.getuid()), grp.getgrgid(os.getgid())
    passwd = folder / "passwd"
    passwd.write_text(f"root:x:0:0:root:/root:/bin/sh\n{user.pw_name}:x:{user.pw_uid}:{user.pw_gid}::/tmp/home:/bin/sh\n")
    groups = folder / "group"
    groups.write_text(f"root:x:0:\n{group.gr_name}:x:{group.gr_gid}:{user.pw_name}\n")
    return passwd, groups


def command(argv, cwd, *, readonly=(), writable=(), network=False):
    binary = shutil.which("bwrap")
    if binary is None:
        raise RuntimeError("bubblewrap is required for isolation; refusing unsandboxed execution")
    args = [binary, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    if network:
        args.append("--share-net")
    for name in SYSTEM:
        if Path(name).exists():
            args += ["--ro-bind", name, name]
    args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--dir", "/tmp/home", "--dir", "/var/tmp"]
    for name in ("/etc/ld.so.cache", "/etc/alternatives", "/etc/fonts", "/etc/ssl/certs",
                 "/etc/subuid", "/etc/subgid", "/etc/apptainer", "/etc/localtime", "/var/lib/apptainer"):
        if Path(name).exists():
            args += ["--ro-bind", name, name]
    passwd, group = _account_files()
    args += ["--ro-bind", str(passwd), "/etc/passwd", "--ro-bind", str(group), "/etc/group"]
    for device in ("/dev/fuse", *sorted(glob.glob("/dev/nvidia*"))):
        if Path(device).exists():
            args += ["--dev-bind", device, device]
    if network:
        for name in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"):
            if Path(name).exists():
                args += ["--ro-bind", name, name]
    for option, paths in (("--ro-bind", readonly), ("--bind", writable)):
        for path in paths:
            path = Path(path).absolute()
            if path.is_symlink() or not path.exists():
                raise ValueError(f"Sandbox mount must exist and not be a symlink: {path}")
            args += [option, str(path), str(path)]
    return args + ["--remount-ro", "/", "--chdir", str(Path(cwd).absolute()), "--", *map(str, argv)]


@lru_cache(maxsize=1)
def check():
    probe = command(['/usr/bin/true'], '/tmp')
    done = subprocess.run(probe, env=clean_env(), capture_output=True, text=True, timeout=15)
    if done.returncode:
        raise RuntimeError('Isolation unavailable; refusing host fallback: ' + done.stderr[-500:])


def agent_evaluation(value, mode):
    if mode != "external":
        return value
    return {key: value[key] for key in ("score", "execution_ok", "task_completed", "all_checks_pass")
            if key in value}


def public_evidence(value, mode):
    if isinstance(value, list):
        return [public_evidence(v, mode) for v in value]
    if isinstance(value, dict):
        if "checks" in value and "score" in value:
            return agent_evaluation(value, mode)
        return {k: public_evidence(v, mode) for k, v in value.items()}
    return value

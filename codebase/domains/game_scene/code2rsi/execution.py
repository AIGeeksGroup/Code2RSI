from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
from functools import wraps
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import tempfile
import threading
import time

_guard = threading.Lock()
_locks = {}
_held = {}
_tasks = threading.local()


@contextmanager
def file_lock(path, *, blocking=False):
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (os.getpid(), str(path.parent.resolve() / path.name))
    owner = (key, threading.get_ident())
    with _guard:
        lock = _locks.setdefault(key, threading.RLock())
    if not lock.acquire(blocking=blocking):
        raise RuntimeError(f'Another task owns {path}')
    fd = None
    try:
        if owner in _held:
            yield
            return
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f'Another task owns {path}') from exc
        with _guard:
            _held[owner] = fd
        try:
            yield
        finally:
            with _guard:
                _held.pop(owner, None)
    finally:
        if fd is not None:
            os.close(fd)
        lock.release()


def experiment_lock(work):
    return file_lock(Path(work) / '.lock')


def locked_work(fn):
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        with experiment_lock(self.work):
            return fn(self, *args, **kwargs)
    return wrapped


def atomic_text(path, text, *, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f'Refusing symlink destination: {path}')
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def safe_child(root, relative):
    value = PurePosixPath(str(relative))
    if value.is_absolute() or '..' in value.parts or not value.parts or str(value) != str(relative):
        raise ValueError(f'Unsafe relative path: {relative!r}')
    root = Path(root).absolute()
    path = root / str(value)
    if any(p.is_symlink() for p in [path, *list(path.parents)[:len(value.parts)-1]]):
        raise ValueError(f'Symlink in task path: {relative!r}')
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Task path escapes root: {relative!r}')
    return path


def check_cancelled():
    event = getattr(_tasks, 'cancel', None)
    if event is not None and event.is_set():
        raise RuntimeError('Parallel evaluation cancelled after another task failed')


def bounded_map(fn, items, workers):
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('max_workers must be an integer in [1,32]')
    items = list(items)
    if workers == 1:
        return [fn(item) for item in items]
    cancel = threading.Event()
    def task(item):
        _tasks.cancel = cancel
        try:
            check_cancelled()
            return fn(item)
        except BaseException:
            cancel.set()
            raise
        finally:
            del _tasks.cancel
    results = [None] * len(items)
    pending = {}
    cursor = iter(enumerate(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit_next():
            pair = next(cursor, None)
            if pair is not None and not cancel.is_set():
                index, item = pair
                pending[pool.submit(task, item)] = index
        try:
            for _ in range(min(workers, len(items))):
                submit_next()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    results[pending.pop(future)] = future.result()
                if cancel.is_set():
                    for future in list(pending):
                        future.result()
                    raise RuntimeError('Parallel evaluation cancelled')
                for _ in done:
                    submit_next()
        finally:
            cancel.set()
            for future in pending:
                future.cancel()
    return results


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_process(argv, cwd, env, log, timeout):
    check_cancelled()
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    resolved_cwd = Path(cwd).resolve()
    with log.open('w', encoding='utf-8') as stream:
        with _guard:
            fds = tuple(fd for (key, owner), fd in _held.items()
                        if key[0] == os.getpid() and
                        (owner == threading.get_ident() or
                         (Path(key[1]).name == '.lock' and
                          resolved_cwd.is_relative_to(Path(key[1]).parent))))
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True, pass_fds=fds)
        started = time.monotonic()
        try:
            while True:
                check_cancelled()
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    return process.wait(timeout=min(.2, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            stop_process(process)


@contextmanager
def termination_signals():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Terminated by signal {signum}')
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

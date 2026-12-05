from __future__ import annotations

import os
import json
from pathlib import Path
import shutil
import signal
import subprocess
import time
import sys
from contextlib import ExitStack

from framework.isolation import check, clean_env, command as sandbox_command, runtime_paths

from common import digest, read_json, write_json
from configuration import harness_entry
from execution import file_lock, run_process, check_cancelled


class HarnessFailure(RuntimeError):
    pass


class HarnessOutputLimit(HarnessFailure):
    pass


def settled_output_truncated(work, session):
    ledger = work / 'api_usage.json'
    if not ledger.is_file():
        return False
    rows = [r for r in read_json(ledger)['requests']
            if r['session'] == str(session.relative_to(work))]
    if not rows or rows[-1]['status'] != 'complete':
        return False
    folder = session / 'api' / f'request-{rows[-1]["index"]}'
    for name in ('response.sse', 'response.json'):
        path = folder / name
        if not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            continue
        try:
            text = path.read_text()
            values = ([json.loads(line[5:]) for line in text.splitlines()
                       if line.startswith('data:') and line[5:].strip() != '[DONE]']
                      if name.endswith('.sse') else [json.loads(text)])
            return any(c.get('finish_reason') == 'length'
                       for value in values for c in value.get('choices', []))
        except (ValueError, UnicodeError):
            return False
    return False


def transport_preload(repo: Path, timeout_sec: int) -> str:
    module = repo / 'node_modules' / 'undici'
    if not (module / 'package.json').is_file():
        raise HarnessFailure('Local undici dependency is required for metered transport timeouts')
    timeout_ms = int(timeout_sec * 1000)
    return (f'const {{ Agent, setGlobalDispatcher }} = require({json.dumps(str(module))});\n'
            f'setGlobalDispatcher(new Agent({{ headersTimeout: {timeout_ms}, '
            f'bodyTimeout: {timeout_ms} }}));\n')


def local_process(argv: list[str], cwd: Path, env: dict, log: Path, timeout: int):
    code = run_process(argv, cwd, env, log, timeout)
    if code:
        raise HarnessFailure(f"process exited {code}; inspect {log}. No automatic retry.")
    return code


class DeepSeekHarness:
    def __init__(self, config, work: Path, authorized=False):
        self.config, self.work, self.authorized = config, work, authorized

    def call(self, workspace: Path, prompt: str, role: str, record_dir: Path, *, resume_from: Path | None = None) -> dict:
        from runtime import require_compute
        require_compute()
        if not self.authorized:
            raise HarnessFailure("Model execution is disabled; pass --allow-model-calls.")
        if (self.work / 'API_STOP').exists():
            raise HarnessFailure('API_STOP: external calls are paused by the user')
        with file_lock(record_dir / '.call.lock'):
            return self._call(workspace, prompt, role, record_dir, resume_from=resume_from)

    def _call(self, workspace: Path, prompt: str, role: str, record_dir: Path, *, resume_from: Path | None = None) -> dict:
        if not self.authorized:
            raise HarnessFailure("Model execution is disabled; pass --allow-model-calls.")
        receipt = record_dir / "call.json"
        request_hash = digest({"prompt": prompt, "role": role, **({'resume_from': str(resume_from)} if resume_from else {})})
        if receipt.exists():
            old = read_json(receipt)
            if old["request_hash"] != request_hash:
                raise HarnessFailure("call request changed at an existing session")
            if old["status"] == "complete":
                return old
            raise HarnessFailure(f"unfinished or failed call at {receipt}; not retried automatically")
        check_cancelled()
        check()
        budget_file = self.work / "call_budget.json"
        with file_lock(self.work / '.budget.lock', blocking=True):
            budget = read_json(budget_file) if budget_file.exists() else {"calls": []}
            call_limit = self.config["optimization"]["max_harness_calls"]
            if call_limit and len(budget["calls"]) >= call_limit:
                raise HarnessFailure("experiment harness invocation limit reached")
            if any(c.get("receipt") == str(receipt.relative_to(self.work)) for c in budget["calls"]):
                raise HarnessFailure("reserved call has no complete receipt; not retried automatically")
            budget["calls"].append({"receipt": str(receipt.relative_to(self.work)), "role": role})
            write_json(budget_file, budget)
            record = {"status": "running", "request_hash": request_hash, "role": role}
            write_json(receipt, record)
        home = record_dir / "dsh_home"
        started = time.monotonic()
        contexts = ExitStack()
        try:
            profile = Path(self.config["paths"]["profile_home"]) / "profiles"
            if any(p.is_symlink() for p in [profile, *profile.rglob("*")]):
                raise HarnessFailure("Profile symlinks are not permitted")
            shutil.copytree(profile, home / "profiles")
            resume_args = []
            if resume_from is not None:
                prior_home = resume_from.resolve() / 'dsh_home'
                if not prior_home.is_relative_to(self.work.resolve()):
                    raise HarnessFailure('Cannot resume a session from another case')
                sessions = list((prior_home / 'sessions').glob('*/session-*'))
                if len(sessions) != 1:
                    raise HarnessFailure('Continuation requires one unambiguous persisted session')
                for name in ('sessions', 'storages', 'attachments'):
                    src = prior_home / name
                    if src.exists():
                        if any(p.is_symlink() for p in [src, *src.rglob('*')]):
                            raise HarnessFailure('Symlinks in persisted session')
                        shutil.copytree(src, home / name)
                resume_args = ['--session-id', sessions[0].name]
                record.update(resumed_from=str(resume_from), session_id=sessions[0].name)
            env = clean_env(self.config["harness"].get("pass_env", []))
            if self.config.get('api_gateway'):
                from api_gateway import gateway
                budget_root = Path(self.config['api_gateway'].get('budget_root', self.work))
                url, token = contexts.enter_context(gateway(budget_root, record_dir, self.config['api_gateway']))
                patch_file = home / 'profiles' / self.config['harness']['profile'] / 'cordis.patch.yml'
                template = patch_file.read_text()
                if '__PHYG_GATEWAY_URL__' not in template:
                    raise HarnessFailure('Configured API profile must route through the metered gateway')
                patch_file.write_text(template.replace('__PHYG_GATEWAY_URL__', url))
                env['PHYG_LOCAL_KEY'] = token
            env["DSH_HOME"] = "/dsh-home"
            repo = Path(self.config["paths"]["harness_repo"]).resolve()
            env["TSX_TSCONFIG_PATH"] = str(repo / "tsconfig.json")
            node = str(Path(shutil.which(self.config["harness"]["node"]) or self.config["harness"]["node"]).resolve())
            sandbox_binary = Path(shutil.which("bwrap")).resolve()
            readonly = runtime_paths([repo, node, sandbox_binary, *self.config["harness"].get("runtime_ro", [])],
                                     private=[self.work, self.config["paths"]["cases"]])
            env["PATH"] = os.pathsep.join([str(Path(node).parent), str(sandbox_binary.parent),
                                           *self.config['harness'].get('path_prepend', []), env.get("PATH", "")])
            node_args = []
            if self.config.get('api_gateway'):
                (home / 'transport-timeout.cjs').write_text(
                    transport_preload(repo, self.config['harness']['timeout_sec']), encoding='utf-8')
                node_args = ['--require', '/dsh-home/transport-timeout.cjs']
            argv = [node, *node_args, str(harness_entry(self.config).resolve()), "--profile", self.config["harness"]["profile"],
                    *self.config['harness'].get('args', []), *resume_args, prompt]
            (record_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            argv = sandbox_command(argv, workspace, readonly=readonly,
                                   writable=[workspace, home], network=True)
            at = argv.index('--remount-ro')
            argv[at:at] = ['--bind', str(workspace), '/workspace', '--bind', str(home), '/dsh-home']
            argv[argv.index('--chdir') + 1] = '/workspace'
            try:
                local_process(argv, workspace, env, record_dir / "harness.log",
                              self.config["harness"]["timeout_sec"])
            except HarnessFailure as exc:
                if settled_output_truncated(Path(self.config.get('api_gateway', {}).get('budget_root', self.work)), record_dir):
                    raise HarnessOutputLimit('Billed response reached output cap; inspect local scene before repair') from exc
                raise
            with (record_dir / "harness.log").open("rb") as stream:
                stream.seek(max(0, stream.seek(0, 2) - 16000))
                tail = stream.read().decode(errors="replace").lower()
            if any(token in tail for token in ("insufficient_quota", "insufficient balance",
                                               "insufficient_balance", "payment required",
                                               "credit balance is too low", "http 402")):
                raise HarnessFailure("provider billing error; no retry or model fallback")
            record.update(status="complete", duration_seconds=time.monotonic()-started)
        except BaseException as exc:
            record.update(status="failed", error=type(exc).__name__,
                          duration_seconds=time.monotonic()-started)
            write_json(receipt, record)
            raise
        finally:
            contexts.close()
        write_json(receipt, record)
        return record

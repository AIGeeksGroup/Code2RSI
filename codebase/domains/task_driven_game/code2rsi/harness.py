from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.isolation import check, clean_env, command as sandbox_command, runtime_paths

from common import digest, read_json, write_json
from configuration import harness_entry
from framework.execution import file_lock, run_process, check_cancelled


class HarnessFailure(RuntimeError):
    pass


def local_process(argv: list[str], cwd: Path, env: dict, log: Path, timeout: int):
    code = run_process(argv, cwd, env, log, timeout)
    if code:
        raise HarnessFailure(f"process exited {code}; inspect {log}. No automatic retry.")
    return code


class DeepSeekHarness:
    def __init__(self, config, work: Path, authorized=False):
        self.config, self.work, self.authorized = config, work, authorized

    def call(self, workspace: Path, prompt: str, role: str, record_dir: Path) -> dict:
        if not self.authorized:
            raise HarnessFailure("Model execution is disabled; pass --allow-model-calls.")
        with file_lock(record_dir / '.call.lock'):
            return self._call(workspace, prompt, role, record_dir)

    def _call(self, workspace: Path, prompt: str, role: str, record_dir: Path) -> dict:
        if not self.authorized:
            raise HarnessFailure("Model execution is disabled; pass --allow-model-calls.")
        receipt = record_dir / "call.json"
        request_hash = digest({"prompt": prompt, "role": role})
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
            if len(budget["calls"]) >= self.config["optimization"]["max_harness_calls"]:
                raise HarnessFailure("experiment harness invocation limit reached")
            if any(c.get("receipt") == str(receipt.relative_to(self.work)) for c in budget["calls"]):
                raise HarnessFailure("reserved call has no complete receipt; not retried automatically")
            budget["calls"].append({"receipt": str(receipt.relative_to(self.work)), "role": role})
            write_json(budget_file, budget)
            record = {"status": "running", "request_hash": request_hash, "role": role}
            write_json(receipt, record)
        home = record_dir / "dsh_home"
        started = time.monotonic()
        try:
            profile = Path(self.config["paths"]["profile_home"]) / "profiles"
            if any(p.is_symlink() for p in [profile, *profile.rglob("*")]):
                raise HarnessFailure("Profile symlinks are not permitted")
            shutil.copytree(profile, home / "profiles")
            env = clean_env(self.config["harness"].get("pass_env", []))
            env["DSH_HOME"] = str(home)
            env["PWM_TEXT_PROVIDER"] = "deepseek"
            env["PWM_VISION_PROVIDER"] = "deepseek"
            repo = Path(self.config["paths"]["harness_repo"]).resolve()
            env["TSX_TSCONFIG_PATH"] = str(repo / "tsconfig.json")
            node = str(Path(shutil.which(self.config["harness"]["node"]) or self.config["harness"]["node"]).resolve())
            readonly = runtime_paths([repo, node, *self.config["harness"].get("runtime_ro", [])],
                                     private=[self.work, self.config["paths"]["cases"]])
            env["PATH"] = str(Path(node).parent) + os.pathsep + env.get("PATH", "")
            argv = [node, str(harness_entry(self.config).resolve()), "--profile",
                    self.config["harness"]["profile"], prompt]
            (record_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            argv = sandbox_command(argv, workspace, readonly=readonly,
                                   writable=[workspace, home], network=True)
            local_process(argv, workspace, env, record_dir / "harness.log",
                          self.config["harness"]["timeout_sec"])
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
        write_json(receipt, record)
        return record

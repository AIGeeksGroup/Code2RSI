from __future__ import annotations

import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from rsi_common import digest, read_json, write_json
from framework.isolation import clean_env
from framework.utils import providers


HERE = Path(__file__).resolve().parent


def check_api_budget():
    path = os.environ.get('CODE2RSI_VERIFIER_API_AUDIT_FILE')
    if path:
        audit = read_json(path)
        if not audit or audit.get('stopped') or any(row['status'] == 'uncertain' for row in audit['requests']):
            raise RuntimeError('API gateway stopped; inspect its audit before resuming. No further cases started.')


class Bench:
    def __init__(self, config, work, authorized=False, integrity=lambda: None):
        self.config = config
        self.work = Path(work)
        self.authorized = authorized
        self.integrity = integrity

    def _attempt(self, case, version, repeat, scope):
        check_api_budget()
        root = self.work if scope == "runs" else self.work / scope
        cell = root / f"rsi_{version:04d}" / case["id"]
        if self.config["optimization"]["runs"] > 1:
            cell /= f"repeat_{repeat:02d}"
        cell.mkdir(parents=True, exist_ok=True)
        ledger = read_json(cell / "cell.json", {"attempts": []})
        identity = digest({"case": case, "version": version, "repeat": repeat,
                           "model": self.config["model"]["id"],
                           "harness_rounds": self.config["optimization"]["harness_rounds"]})
        for row in ledger["attempts"]:
            result = self.work / row["directory"] / "result.json"
            if row.get("identity") == identity and result.is_file():
                return self._record(result, row["directory"], cached=True)
        name = f"attempt_{time.strftime('%Y%m%dT%H%M%SZ')}_{len(ledger['attempts']) + 1:02d}"
        out = cell / name
        relative = str(out.relative_to(self.work))
        row = {"identity": identity, "directory": relative, "started_at": time.time()}
        ledger["attempts"].append(row)
        write_json(cell / "cell.json", ledger)
        command = [sys.executable, str(HERE / "run_harness.py"),
                   "--agent-state", str(self.work / "versions" / f"v{version:04d}" / "files"),
                   "--out", str(out), "--model", self.config["model"]["id"],
                   "--task-id", case["id"], "--run-id", self.config["experiment"]["run_id"],
                   "--rsi-round", str(version), "--harness-rounds",
                   str(self.config["optimization"]["harness_rounds"]), "--allow-model-calls",
                   case["mode"], "--", *case["args"]]
        log = cell / (name + ".log")
        self.integrity()
        endpoint = providers.provider_for_model(self.config["model"]["id"])
        pass_env = [*endpoint.api_key_env, *endpoint.base_url_env, "CODE2RSI_VERIFIER_API_AUDIT_FILE",
                    "CODE2RSI_NUM_THREADS", "FFMPEG", "SLURM_JOB_ID", "SLURM_JOB_GPUS",
                    "SLURM_STEP_GPUS", "SLURM_GPUS_ON_NODE"]
        env = clean_env([key for key in pass_env if key and key in os.environ])
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=HERE.parent, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                returncode = process.wait(
                    timeout=self.config["optimization"].get("case_timeout_sec", 7200))
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
        self.integrity()
        result = out / "result.json"
        check_api_budget()
        if not result.is_file():
            raise RuntimeError(f"reconstruction case exited {returncode} without result.json: {case['id']}")
        row.update(completed_at=time.time(), returncode=returncode)
        write_json(cell / "cell.json", ledger)
        return self._record(result, relative, cached=False)

    @staticmethod
    def _record(result_file, directory, cached):
        result = read_json(result_file)
        value = result.get("score", {}).get("value")
        valid = (result.get('status') == 'completed' and result.get('delivered') is True
                 and type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 10)
        score = float(value) if valid else 0.0
        return {"score": score, "directory": directory, "cached": cached,
                "status": result.get("status"), "delivered": bool(result.get("delivered")),
                "native_score": result.get("score"), "error": result.get("error")}

    def evaluate(self, cases, version, runs, scope="runs"):
        if not self.authorized:
            raise RuntimeError("model calls are disabled; pass --allow-model-calls")
        if not cases or type(runs) is not int or runs < 1:
            raise ValueError("evaluation requires cases and positive runs")
        rows = []
        for case in cases:
            values = [self._attempt(case, version, repeat, scope)
                      for repeat in range(1, runs + 1)]
            rows.append({"id": case["id"], "mode": case["mode"], "split": case["split"],
                         "score": sum(item["score"] for item in values) / len(values),
                         "runs": values})
        return {"version": version, "metric": "verifier_self_score",
                "score": sum(row["score"] for row in rows) / len(rows),
                "runs_per_case": runs, "cases": rows}

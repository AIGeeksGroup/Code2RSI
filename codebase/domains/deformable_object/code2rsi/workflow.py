#!/usr/bin/env python3
"""Three-round retained-state RSI around the fixed verifier program_optimization_loop."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench import Bench
from rsi_common import digest, export_state, read_json, validate_state, write_json
from configuration import fingerprint, load_cases, load_config
from optimizer import Optimizer, apply_proposal


@contextmanager
def experiment_lock(work):
    path = Path(work) / ".experiment.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"experiment is already running: {path}") from exc
        yield


class Controller:
    def __init__(self, config, bench=None, optimizer=None, authorized=False):
        self.config = config
        self.work = Path(config["paths"]["work"])
        self.cases = load_cases(config["paths"]["cases"])
        self.train = [case for case in self.cases if case["split"] == "train"]
        self.bench = bench or Bench(config, self.work, authorized, self.integrity)
        self.optimizer = optimizer or Optimizer(config, authorized)
        self.control_file = self.work / "control.json"

    def integrity(self):
        frozen = read_json(self.work / "experiment.json")
        if frozen and frozen["fingerprint"] != fingerprint(self.config, self.cases):
            raise RuntimeError("frozen config, cases or RSI implementation changed; use a new run-id")

    def save_version(self, version, files):
        validate_state(files)
        root = self.work / "versions" / f"v{version:04d}"
        state_file = root / "state.json"
        record = {"version": version, "digest": digest(files), "files": files}
        if state_file.exists():
            if read_json(state_file) != record:
                raise RuntimeError("immutable version conflict")
            return
        root.mkdir(parents=True, exist_ok=False)
        write_json(state_file, record)
        export_state(root / "files", files, version)
        write_json(self.work / f"rsi_{version:04d}" / "state.json", record)

    def version(self, version):
        record = read_json(self.work / "versions" / f"v{version:04d}" / "state.json")
        if not record or record["digest"] != digest(record["files"]):
            raise RuntimeError(f"invalid version snapshot: {version}")
        return validate_state(record["files"])

    def activate(self, version):
        destination = self.work / "agent_state"
        temporary = self.work / "agent_state.partial"
        shutil.rmtree(temporary, ignore_errors=True)
        shutil.copytree(self.work / "versions" / f"v{version:04d}" / "files", temporary)
        shutil.rmtree(destination, ignore_errors=True)
        os.replace(temporary, destination)

    def init(self):
        if self.control_file.exists() or (self.work / "versions").exists():
            raise RuntimeError("experiment already initialized")
        self.work.mkdir(parents=True, exist_ok=True)
        write_json(self.work / "experiment.json", {
            "fingerprint": fingerprint(self.config, self.cases),
            "model": self.config["model"]["id"],
            "metric": "verifier_self_score",
            "candidate_rsi_rounds": self.config["optimization"]["rounds"],
            "training_cases": [case["id"] for case in self.train],
            "heldout_cases": [case["id"] for case in self.cases if case["split"] == "heldout"],
        })
        self.save_version(0, {"AGENTS.md": ""})
        write_json(self.control_file, {"reference": None, "baseline": None,
                                      "attempts": [], "pending": None, "next_round": 1})
        self.activate(0)
        return self.work

    def baseline(self):
        self.integrity()
        control = read_json(self.control_file)
        if control["reference"] is not None:
            return control["reference"]
        result = self.bench.evaluate(self.train, 0, self.config["optimization"]["runs"])
        self.integrity()
        control["reference"] = control["baseline"] = result
        write_json(self.work / "rsi_0000" / "evaluation.json", result)
        write_json(self.work / "rsi_0000" / "decision.json",
                   {"baseline": True, "accepted": True})
        write_json(self.control_file, control)
        self.activate(0)
        return result

    def evidence(self, control):
        evaluations = [control["reference"]]
        if control["attempts"] and not control["attempts"][-1]["accepted"]:
            evaluations.append(control["attempts"][-1]["evaluation"])
        records = []
        for evaluation in evaluations:
            for case in evaluation["cases"]:
                for run in case["runs"]:
                    attempt = self.work / run["directory"]
                    result = read_json(attempt / "result.json", {})
                    selected = result.get("selected_round")
                    folder = attempt / f"round_{selected:02d}" if isinstance(selected, int) else attempt
                    if not isinstance(selected, int):
                        failed_rounds = sorted(path for path in attempt.glob('round_[0-9][0-9]')
                                               if path.is_dir())
                        if failed_rounds:
                            folder = failed_rounds[-1]
                    feedback = folder / "feedback.json"
                    if not feedback.is_file():
                        feedback = folder / "feedback.txt"
                    scene = folder / "scene.py"
                    records.append({
                        "version": evaluation["version"], "case": case["id"],
                        "score": run["score"], "status": run["status"],
                        "delivered": run["delivered"], "error": run["error"],
                        "feedback": feedback.read_text(errors="replace")[-6000:] if feedback.is_file() else "",
                        "scene_excerpt": scene.read_text(errors="replace")[:6000] if scene.is_file() else "",
                    })
        return {
            "reference": control["reference"],
            "retained_state": self.version(control["reference"]["version"]),
            "training_tasks": [{"id": case["id"], "prompt": case["prompt"],
                                "mode": case["mode"]} for case in self.train],
            "completed_candidates": [{"version": item["version"], "accepted": item["accepted"],
                                      "score": item["evaluation"]["score"]}
                                     for item in control["attempts"]],
            "construction_evidence": records,
            "score_warning": "verifier self-score only; not independent physical validation.",
        }

    def harness_evolution_loop(self, max_new_rounds=None):
        if max_new_rounds is not None and (type(max_new_rounds) is not int or max_new_rounds < 1):
            raise ValueError("max_new_rounds must be positive")
        self.integrity()
        control = read_json(self.control_file)
        if control["reference"] is None:
            raise RuntimeError("run baseline first")
        completed_at_start = len(control["attempts"])
        self.activate(control["reference"]["version"])
        opt = self.config["optimization"]
        while len(control["attempts"]) < opt["rounds"]:
            if max_new_rounds is not None and len(control["attempts"]) - completed_at_start >= max_new_rounds:
                break
            reference = control["reference"]
            if control["pending"] is None:
                version = control["next_round"]
                feedback, proposal, state = None, None, None
                for attempt in range(opt["proposal_tries"]):
                    directory = self.work / "proposals" / f"v{version:04d}" / f"try_{attempt + 1:02d}"
                    try:
                        proposal = self.optimizer.propose(
                            {**self.evidence(control), "admissibility_feedback": feedback}, directory)
                        self.integrity()
                        state = apply_proposal(proposal, self.version(reference["version"]),
                                               [case["id"] for case in self.cases],
                                               [case["prompt"] for case in self.train])
                        break
                    except ValueError as exc:
                        feedback = str(exc)
                        write_json(directory / "invalid.json", {"error": feedback})
                if state is None:
                    raise RuntimeError(f"no admissible candidate: {feedback}")
                self.save_version(version, state)
                control["pending"] = {"version": version,
                                      "reference_version": reference["version"],
                                      "proposal": proposal}
                control["next_round"] = version + 1
                write_json(self.control_file, control)
            pending = control["pending"]
            version = pending["version"]
            result = self.bench.evaluate(self.train, version, opt["runs"])
            self.integrity()
            accepted = result["score"] > reference["score"]
            decision = {"accepted": accepted, "reference_version": reference["version"],
                        "score": result["score"], "reference_score": reference["score"]}
            write_json(self.work / f"rsi_{version:04d}" / "evaluation.json", result)
            write_json(self.work / f"rsi_{version:04d}" / "decision.json", decision)
            control["attempts"].append({**pending, "accepted": accepted, "evaluation": result})
            if accepted:
                control["reference"] = result
            control["pending"] = None
            write_json(self.control_file, control)
            self.activate(control["reference"]["version"])
            print(f"[harness_evolution_loop] rsi_{version:04d}: {result['score']:.3f} vs {reference['score']:.3f} "
                  f"{'accepted' if accepted else 'rejected'}", flush=True)
        return control["reference"]

    def measure(self, version):
        self.integrity()
        control = read_json(self.control_file)
        accepted = {0} | {row["version"] for row in control["attempts"] if row["accepted"]}
        if version not in accepted:
            raise ValueError("measure requires baseline or an accepted RSI version")
        heldout = [case for case in self.cases if case["split"] == "heldout"]
        if not heldout:
            raise ValueError("no heldout cases configured")
        result = self.bench.evaluate(heldout, version, self.config["optimization"]["runs"], "measure")
        write_json(self.work / "measure" / f"v{version:04d}.json", result)
        return result

    def report(self):
        self.integrity()
        control = read_json(self.control_file)
        report = {**control,
                  "configured_candidate_rounds": self.config["optimization"]["rounds"],
                  "completed_candidate_rounds": len(control["attempts"]),
                  "metric_warning": "Scores are verifier self-evaluation, not independent task success.",
                  "work": str(self.work)}
        write_json(self.work / "report.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / 'configs/deformable_object.toml')
    parser.add_argument("--run-id")
    parser.add_argument("command", choices=("check", "init", "baseline", "run", "measure", "report", "all"))
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--max-new-rounds", type=int)
    parser.add_argument("--version", type=int)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.run_id)
        cases = load_cases(config["paths"]["cases"])
        if args.command == "check":
            print(f"PASS: {sum(c['split'] == 'train' for c in cases)} train, "
                  f"{sum(c['split'] == 'heldout' for c in cases)} heldout; "
                  "3 candidate RSI rounds. No API calls made.")
            return 0
        if args.command in {"baseline", "run", "measure", "all"} and not args.allow_model_calls:
            raise RuntimeError("model calls are disabled; pass --allow-model-calls")
        controller = Controller(config, authorized=args.allow_model_calls)
        with experiment_lock(controller.work):
            if args.command == "init":
                result = str(controller.init())
            elif args.command == "all":
                if not controller.control_file.exists():
                    controller.init()
                if read_json(controller.control_file)["reference"] is None:
                    controller.baseline()
                controller.harness_evolution_loop(args.max_new_rounds)
                result = controller.report()
            elif args.command == "measure":
                if args.version is None:
                    raise ValueError("measure requires --version")
                result = controller.measure(args.version)
            elif args.command == "run":
                result = controller.harness_evolution_loop(args.max_new_rounds)
            else:
                result = getattr(controller, args.command)()
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

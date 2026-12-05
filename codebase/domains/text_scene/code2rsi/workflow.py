#!/usr/bin/env python3
"""DeepSeek Harness + retained-state Default RSI for Blender scene construction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from bench import Bench
from common import ARTIFACTS, digest, read_json, source_hash, tree_hash, write_json
from configuration import dependency_errors, harness_entry, load_cases, load_config
from evaluation import evaluate_static
from harness_client import DeepSeekHarness
from optimizer import Optimizer, apply_proposal
from layout import round_directory, method_context


from framework.execution import experiment_lock, locked_work, termination_signals


class Controller:
    def __init__(self, config, bench=None, optimizer=None, authorized=False):
        self.config = config
        self.work = Path(config["paths"]["work"])
        self.cases = load_cases(Path(config["paths"]["cases"]))
        self.train = [case for case in self.cases if case["split"] == "train"]
        if not self.train:
            raise ValueError("no training cases")
        harness = DeepSeekHarness(config, self.work, authorized)
        self.bench = bench or Bench(config, self.work, harness, self.integrity)
        self.optimizer = optimizer or Optimizer(harness)
        self.control_file = self.work / "control.json"

    def fingerprint(self):
        home = self.config["paths"]["profile_home"]
        repo = self.config["paths"]["harness_repo"]
        engine = harness_entry(self.config)
        external_files = {}
        for name in self.config.get("evaluation", {}).get("command", []):
            p = Path(name)
            if p.is_file():
                external_files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        return digest({"config": self.config, "cases": load_cases(Path(self.config["paths"]["cases"])),
                       "recovery_seeds": tree_hash(self.work / 'recovery_seeds') if (self.work / 'recovery_seeds').is_dir() else None,
                       "implementation": source_hash(include_downstream=False),
                       "profile": tree_hash(Path(home)) if home and Path(home).is_dir() else None,
                       "harness_entry": hashlib.sha256(engine.read_bytes()).hexdigest() if engine.is_file() else None,
                       "external_evaluator_files": external_files})

    def integrity(self):
        frozen = read_json(self.work / "experiment.json")
        try:
            current = self.fingerprint()
        except (ValueError, OSError) as exc:
            raise RuntimeError("frozen experiment inputs are no longer readable/valid") from exc
        if frozen["fingerprint"] != current:
            raise RuntimeError("frozen cases, config, profile or implementation changed; use a new experiment")

    @locked_work
    def init(self):
        if self.control_file.exists() or (self.work / "versions").exists():
            raise RuntimeError("experiment already initialized")
        self.work.mkdir(parents=True, exist_ok=True)
        write_json(self.work / "experiment.json", {"fingerprint": self.fingerprint(),
                   "metric": self.config.get("evaluation", {}).get("mode", "static"),
                   "training_cases": [c["id"] for c in self.train]})
        state = {"AGENTS.md": ""}
        self.save_version(1, state)
        write_json(self.control_file, {"reference": None, "attempts": [], "pending": None,
                                      "next_version": 2})
        self.activate(1)

    @locked_work
    def save_version(self, version, files):
        path = self.work / "versions" / f"v{version}" / "state.json"
        if path.exists():
            if read_json(path)["files"] != files:
                raise RuntimeError("immutable version conflict")
            return
        write_json(path, {"files": files, "digest": digest(files)})
        write_json(self.work / round_directory(version) / "state.json",
                   {**method_context(version), "version": version, "files": files, "digest": digest(files)})

    def version(self, number):
        saved = read_json(self.work / "versions" / f"v{number}" / "state.json")
        if saved["digest"] != digest(saved["files"]):
            raise RuntimeError("version snapshot changed")
        return saved["files"]

    @locked_work
    def activate(self, version):
        root = self.work / "agent_state"
        temporary = self.work / "agent_state.partial"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir()
        for name, content in self.version(version).items():
            path = temporary / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        write_json(temporary / "system_config.json", {"version": version})
        if root.exists():
            shutil.rmtree(root)
        temporary.rename(root)

    @locked_work
    def baseline(self):
        self.integrity()
        control = read_json(self.control_file)
        if control["reference"] is not None:
            raise RuntimeError("baseline already exists")
        state = self.version(1)
        if state != {"AGENTS.md": ""}:
            raise RuntimeError("baseline must have empty retained state")
        result = self.bench.evaluate(self.train, state, 1, self.config["optimization"]["runs"])
        self.integrity()
        control["reference"] = result
        control["baseline"] = result
        write_json(self.work / round_directory(1) / "evaluation.json", result)
        write_json(self.work / round_directory(1) / "decision.json", {"baseline": True, "accepted": True})
        write_json(self.control_file, control)
        self.activate(1)
        return result

    def evidence(self, control):
        reference = control["reference"]
        records = []
        evaluations = [reference]
        if control["attempts"] and not control["attempts"][-1]["accepted"]:
            evaluations.append(control["attempts"][-1]["evaluation"])
        for evaluation in evaluations:
            for case in evaluation["cases"]:
                for run in case["runs"]:
                    directory = self.work / run["directory"]
                    artifacts = {}
                    excerpt = {}
                    for name in ARTIFACTS:
                        p = directory / "workspace" / name
                        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 200000:
                            source = p.read_text(errors="replace")
                            artifacts[name] = source[:12000]
                            excerpt[name] = {"total_chars": len(source),
                                             "included_chars": len(artifacts[name]),
                                             "truncated": len(source) > 12000}
                        elif p.exists():
                            excerpt[name] = {"omitted": True,
                                             "reason": "not a bounded regular source file"}
                    log = directory / "harness.log"
                    trace = ""
                    if log.is_file():
                        with log.open("rb") as stream:
                            stream.seek(max(0, stream.seek(0, 2)-12000))
                            trace = stream.read().decode(errors="replace")
                    records.append({"version": evaluation["version"], "case": case["id"],
                                    "evaluation": run["evaluation"], "artifacts": artifacts,
                                    "artifact_excerpt": excerpt,
                                    "trace_excerpt": trace})
        return {"reference": reference, "state": self.version(reference["version"]),
                "training_tasks": [{"id": c["id"], "prompt": c["prompt"], "split": c["split"]} for c in self.train], "attempts": control["attempts"],
                "construction_reflection": records,
                "note": "Review code against training tasks in the existing optimizer session. "
                        "Code critique is qualitative feedback, not a measured physics score. "
                        "Fixed Blender construction diagnostics; not PhyGenEval or physical-law verification."}

    @locked_work
    def harness_evolution_loop(self, max_new_rounds=None):
        if max_new_rounds is not None and (type(max_new_rounds) is not int or max_new_rounds < 1):
            raise ValueError("max_new_rounds must be a positive integer")
        self.integrity()
        control = read_json(self.control_file)
        if control["reference"] is None:
            raise RuntimeError("run baseline first")
        opt = self.config["optimization"]
        completed_at_start = len(control["attempts"])
        self.activate(control["reference"]["version"])
        while True:
            reference = control["reference"]
            if max_new_rounds is not None and len(control["attempts"]) - completed_at_start >= max_new_rounds:
                return reference
            if control["pending"] is None:
                if (opt.get("stop_on_target", True) and reference.get("task_completed") is True
                        and reference["score"] >= opt["target"]) or len(control["attempts"]) >= opt["rounds"]:
                    return reference
                version = control["next_version"]
                write_json(self.work / round_directory(version) / "run_status.json",
                           {**method_context(version), "status": "running", "stage": "proposal"})
                evidence, feedback = self.evidence(control), None
                for attempt in range(opt["proposal_tries"]):
                    directory = self.work / "proposals" / f"v{version}" / f"try{attempt}"
                    try:
                        proposal = self.optimizer.propose({**evidence, "admissibility_feedback": feedback}, directory)
                        self.integrity()
                        state = apply_proposal(proposal, self.version(reference["version"]),
                                               [c["id"] for c in self.cases],
                                               [c["prompt"] for c in self.train])
                        break
                    except ValueError as exc:
                        feedback = str(exc)
                        write_json(directory / "invalid.json", {"error": feedback})
                else:
                    write_json(self.work / round_directory(version) / "run_status.json",
                               {**method_context(version), "status": "failed", "stage": "proposal",
                                "error": feedback, "proposal_attempts": opt["proposal_tries"]})
                    raise RuntimeError(f"no admissible candidate: {feedback}")
                self.save_version(version, state)
                control["pending"] = {"version": version, "reference_version": reference["version"],
                                      "proposal": proposal}
                control["next_version"] = version + 1
                write_json(self.control_file, control)
            pending = control["pending"]
            version = pending["version"]
            write_json(self.work / round_directory(version) / "run_status.json",
                       {**method_context(version), "status": "running", "stage": "step1"})
            state = self.version(version)
            self.integrity()
            result = self.bench.evaluate(self.train, state, version, opt["runs"])
            self.integrity()
            accepted = result["score"] > reference["score"]
            write_json(self.work / round_directory(version) / "evaluation.json", result)
            write_json(self.work / round_directory(version) / "decision.json",
                       {"accepted": accepted, "reference_version": reference["version"],
                        "acceptance": "score",
                        "score": result["score"], "reference_score": reference["score"]})
            control["attempts"].append({"version": version, "reference_version": reference["version"],
                        "accepted": accepted, "proposal": pending["proposal"], "evaluation": result})
            if accepted:
                control["reference"] = result
            control["pending"] = None
            write_json(self.control_file, control)
            write_json(self.work / round_directory(version) / "run_status.json",
                       {**method_context(version), "status": "code_complete", "accepted": accepted,
                        "score": result["score"], "reference_state_version": reference["version"]})
            self.activate(control["reference"]["version"])
            print(f"[harness_evolution_loop] v{version}: {result['score']:.3f} vs "
                  f"{reference['score']:.3f}, "
                  + ("accepted" if accepted else "rejected"), flush=True)

    @locked_work
    def measure(self, version, selected):
        self.integrity()
        control = read_json(self.control_file)
        if not control["reference"]:
            raise ValueError("baseline required")
        accepted = {1} | {a["version"] for a in control["attempts"] if a["accepted"]}
        if version not in accepted:
            raise ValueError("measure accepts only baseline or retained versions")
        cases = [c for c in self.cases if c["id"] in selected]
        if not cases or set(selected) != {c["id"] for c in cases} or any(c["split"] != "heldout" for c in cases):
            raise ValueError("measure needs known, exclusively heldout cases")
        result = self.bench.evaluate(cases, self.version(version), version,
                                     self.config["optimization"]["runs"], "measure")
        self.integrity()
        write_json(self.work / "measure" / f"v{version}-{digest(selected)[:12]}.json", result)
        return result

    @locked_work
    def report(self):
        self.integrity()
        control = read_json(self.control_file)
        path = self.work / "report.json"
        budget = self.work / "call_budget.json"
        from api_gateway import summarize
        usage = summarize(self.work)
        write_json(path, {**control, "metric_scope": self.config.get("evaluation", {}).get("mode", "static"),
                         "reserved_harness_calls": len(read_json(budget)["calls"]) if budget.exists() else 0,
                         "cost_usd": (usage['known_cost_usd'] if self.config.get('api_gateway') and not usage['incomplete_requests'] else None),
                         "api_usage": usage,
                         "note": "Costs come from provider usage.cost; unresolved requests are not treated as free. Construction scores do not establish physical or visual fidelity."})
        return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / 'configs/text_scene.toml')
    parser.add_argument("command", choices=["check", "init", "baseline", "run", "measure", "report", "inspect"])
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--max-new-rounds", type=int, help="Pause after N candidate decisions; preserves resumability")
    parser.add_argument("--version", type=int)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args(argv)
    if args.max_new_rounds is not None and (args.max_new_rounds < 1 or args.command != "run"):
        parser.error("--max-new-rounds must be positive and is only valid with run")
    try:
        config = load_config(args.config)
        cases = load_cases(Path(config["paths"]["cases"]))
        if args.command == "check":
            errors = dependency_errors(config)
            print(f"Dataset valid: {sum(c['split'] == 'train' for c in cases)} train, "
                  f"{sum(c['split'] == 'heldout' for c in cases)} heldout. No API calls or installs.")
            for error in errors:
                print(error)
            return int(bool(errors))
        if args.command == "inspect":
            if not args.cases or len(args.cases) != 1 or args.artifacts is None:
                raise ValueError("inspect requires --cases ONE_ID --artifacts PATH")
            matches = [c for c in cases if c["id"] == args.cases[0]]
            if not matches:
                raise ValueError("unknown case id")
            print(json.dumps(evaluate_static(matches[0], args.artifacts), ensure_ascii=False, indent=2))
            return 0
        if args.command in {"baseline", "run", "measure"}:
            if not args.allow_model_calls:
                raise RuntimeError("Model calls disabled. Explicit external API consent is required before --allow-model-calls.")
            errors = dependency_errors(config)
            if errors:
                raise RuntimeError("\n".join(errors))
        if args.command == "init" and not config["harness"].get("model"):
            raise ValueError("Set harness.model before initializing the model-specific output directory")
        controller = Controller(config, authorized=args.allow_model_calls)
        with termination_signals(), experiment_lock(controller.work):
            if args.command == "measure":
                if args.version is None or not args.cases:
                    raise ValueError("measure requires --version and --cases")
                result = controller.measure(args.version, args.cases)
            elif args.command == "run":
                result = controller.harness_evolution_loop(max_new_rounds=args.max_new_rounds)
            else:
                result = getattr(controller, args.command)()
            if result is not None:
                print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

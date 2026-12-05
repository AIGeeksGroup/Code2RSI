#!/usr/bin/env python3
"""Compact fixed-harness vs retained-RSI experiment. Python 3.11+, stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
import tomllib

from common import ARTIFACTS, digest, source_hash
from configuration import load_cases, public_input
from framework.execution import bounded_map, file_lock, safe_child, termination_signals
from experiment_store import Store, encode, finite_number, utc
from api_harness import Client, FileHarness, score_files
from framework.utils import providers
from optimizer import apply_proposal
from prompts import CONSTRUCT, OPTIMIZE
from framework.rsi import optimizer_prompt

HERE = Path(__file__).resolve().parent
METHODS = ("fixed_harness", "harness_rsi")


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,179}", value):
        raise ValueError(f"Invalid path component {value!r}")
    return value


def configuration(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    exp, model = config["experiment"], config["model"]
    for key in ("output_root", "cases", "lineage"):
        exp[key] = str((path.parent / exp[key]).resolve())
    for key in ("rounds", "repeats", "turns_per_attempt", "optimizer_turns", "max_calls_per_method"):
        if type(exp[key]) is not int or exp[key] < 1:
            raise ValueError(f"experiment.{key} must be a positive integer")
    if type(exp["repairs"]) is not int or exp["repairs"] < 0:
        raise ValueError("repairs must be a nonnegative integer")
    if model["id"] != "deepseek-v4.1-flash":
        raise ValueError("This experiment requires DeepSeek V4.1 Flash")
    model.setdefault("endpoint", "deepseek")
    model.setdefault("api_key_env", providers.credentials(model).key_name())
    if type(exp.get("max_workers", 1)) is not int or not 1 <= exp.get("max_workers", 1) <= 32:
        raise ValueError("max_workers must be in [1,32]")
    for key in ("max_tokens", "timeout_seconds", "max_request_bytes"):
        if type(model[key]) is not int or model[key] < 1:
            raise ValueError(f"model.{key} must be positive")
    if type(model.get("max_transient_retries", 0)) is not int or not 0 <= model.get("max_transient_retries", 0) <= 10:
        raise ValueError("max_transient_retries must be an integer in [0,10]")
    for key in ("retry_initial_seconds", "retry_max_seconds"):
        if not finite_number(model.get(key, 5)) or not 0 < model.get(key, 5) <= 60:
            raise ValueError(f"{key} must be in (0,60]")
    if not finite_number(model["temperature"]) or model["temperature"] > 2:
        raise ValueError("Invalid temperature")
    for key in ("input_usd_per_million", "output_usd_per_million", "cache_read_usd_per_million",
                "max_input_usd_per_million", "max_output_usd_per_million"):
        if not finite_number(model[key]):
            raise ValueError(f"Invalid {key}")
    return config


def dataset(config):
    exp = config["experiment"]
    cases = load_cases(Path(exp["cases"]))
    lineage = json.loads(Path(exp["lineage"]).read_text())
    sources = {row["id"]: row for row in lineage}
    if len(sources) != len(lineage) or set(sources) != {c["id"] for c in cases}:
        raise ValueError("Case lineage does not exactly match the dataset")
    train, heldout = [], []
    for original in cases:
        case = copy.deepcopy(original)
        component(case["id"])
        is_test = sources[case["id"]]["scene_id"] in exp["heldout_scenes"]
        case["split"] = "heldout" if is_test else "train"
        (heldout if is_test else train).append(case)
    if not train or not heldout or {c["task_type"] for c in train} != {c["task_type"] for c in heldout}:
        raise ValueError("Both splits must be nonempty and cover the same task families")
    return train, heldout, sources


def plan(config):
    train, heldout, _ = dataset(config)
    exp, model = config["experiment"], config["model"]
    episodes = ((exp["rounds"]+1)*len(train)+len(heldout))*exp["repeats"]
    fixed = episodes*(exp["repairs"]+1)*exp["turns_per_attempt"]
    rsi = fixed + exp["rounds"]*exp["optimizer_turns"]
    calls = min(fixed, exp["max_calls_per_method"])+min(rsi, exp["max_calls_per_method"])
    conservative = ((model["max_request_bytes"]+8192)*model["max_input_usd_per_million"] +
                    model["max_tokens"]*model["max_output_usd_per_million"])/1e6
    return {"train_cases": len(train), "heldout_cases": len(heldout),
            "train_by_type": dict(Counter(c["task_type"] for c in train)),
            "heldout_by_type": dict(Counter(c["task_type"] for c in heldout)),
            "harness_implementation": "restricted_file_tools_v1",
            "max_parallel_cases": exp.get("max_workers", 1),
            "model": model, "generation_episodes_per_method_max": episodes,
            "model_requests_max": {METHODS[0]: fixed, METHODS[1]: rsi},
            "configured_call_cap_per_method": exp["max_calls_per_method"],
            "transport_attempts_cap_total": 2*exp["max_calls_per_method"],
            "max_transient_retries_per_request": model.get("max_transient_retries", 0),
            "planning_allowance_usd_max": calls*conservative,
            "illustrative_cost_usd_at_4k_input_2k_output_per_call":
                calls*(4000*model["input_usd_per_million"]+2000*model["output_usd_per_million"])/1e6,
            "cost_note": "Illustrative token assumption, not a measured forecast. Cached input may cost less. "
                         "Run requires an explicit total USD cap; half is reserved for each method.",
            "comparison": "Same per-episode turn/repair limits and paired training rounds. "
                          "RSI optimizer overhead is charged and reported separately. Equal method spending "
                          "caps do not mean equal realized compute. Test outputs never select retained state.",
            "metric": "static construction compliance; no Minecraft loading, rendering or task completion",
            "output_layout": str(Path(exp["output_root"])/model["id"].split("/")[-1]/"step1"/
                                 "{method}/{data-task-id}/results.sqlite3")}


def metrics(episodes):
    n = len(episodes)
    return {"episodes": n, "first_pass_count": sum(e["first_pass"] for e in episodes),
            "final_pass_count": sum(e["final_pass"] for e in episodes),
            "first_pass_rate": sum(e["first_pass"] for e in episodes)/n if n else None,
            "final_pass_rate": sum(e["final_pass"] for e in episodes)/n if n else None,
            "mean_static_score": sum(e["score"] for e in episodes)/n if n else None,
            "generation_session_seconds": sum(e["generation_seconds"] for e in episodes),
            "evaluation_seconds": sum(e["evaluation_seconds"] for e in episodes),
            "execution_ok": None, "task_completed": None}


class Experiment:
    def __init__(self, config, run_id, budget_usd, authorized=False, client_factory=Client):
        if not finite_number(budget_usd) or budget_usd <= 0:
            raise ValueError("An explicit positive USD budget is required")
        self.config, self.run_id, self.budget = config, component(run_id), budget_usd
        self.train, self.heldout, self.sources = dataset(config)
        self.root = Path(config["experiment"]["output_root"])/config["model"]["id"].split("/")[-1]/"step1"
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = Store(safe_child(self.root, f"_studies/{self.run_id}.sqlite3"))
        self.client = client_factory(config, self.store, self.run_id, budget_usd, authorized)
        self.harness = FileHarness(self.client, self.root/"_scratch")
        self.identity = digest({"config": config, "train": self.train, "heldout": self.heldout,
                                "sources": self.sources, "source_hash": source_hash(), "budget": budget_usd})
        existing = self.store.get("manifest")
        if existing and existing["identity"] != self.identity:
            self.store.close()
            raise ValueError("Config, data, code or budget changed. Use a new run ID.")
        if not existing:
            self.store.put("manifest", {"identity": self.identity, "run_id": self.run_id, "created_at": utc(),
                "config": config, "train_ids": [c["id"] for c in self.train],
                "heldout_ids": [c["id"] for c in self.heldout], "sources": self.sources,
                "dataset_snapshot": self.train+self.heldout, "source_hash": source_hash(),
                "harness_implementation": "restricted_file_tools_v1", "plan": plan(config),
                "budget_usd": budget_usd, "python": sys.version, "platform": platform.platform(),
                "hostname": platform.node(), "pid": os.getpid(), "metric": "static_construction_compliance",
                "slurm": {name: os.environ.get(name) for name in (
                    "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT",
                    "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_GPUS")},
                "seed": None, "seed_note": "Endpoint does not advertise seed support; repeat IDs are labels, not seeds."})
        self.store.event(self.run_id, "process_start", {"time_utc": utc(), "pid": os.getpid(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "hostname": platform.node(),
            "source_hash": source_hash(), "identity": self.identity})

    def program_optimization_loop(self, method, case, state, phase, round_id, repeat):
        exp = self.config["experiment"]
        episode_id = f"{method}/{case['id']}/{phase}/round{round_id}/repeat{repeat}"
        key = f"episode/{self.run_id}/{episode_id}"
        store = Store(safe_child(self.root, f"{method}/{case['id']}/results.sqlite3"))
        identity = digest({"experiment": self.identity, "case": case, "state": state, "episode_id": episode_id})
        try:
            saved = store.get(key)
            if saved:
                if saved["identity"] != identity or digest(saved["files"]) != saved["artifact_hash"]:
                    raise ValueError("Cached episode changed")
                self.store.put(key, {k: v for k, v in saved.items() if k != "files"})
                return saved
            start, clock = utc(), time.perf_counter()
            outputs, attempts = {}, []
            for repair in range(exp["repairs"]+1):
                inputs = {"input.json": encode(public_input(case)), **state}
                prompt = CONSTRUCT
                if attempts:
                    inputs["feedback.json"] = encode(attempts[-1]["evaluation"])
                    prompt += "\nRepair the existing artifacts using feedback.json. Preserve passing checks."
                metadata = {"case_id": case["id"], "task_type": case["task_type"], "split": case["split"],
                            "phase": phase, "round": round_id, "repeat": repeat, "repair": repair,
                            "state_hash": digest(state)}
                session = self.harness.run(prompt=prompt, inputs=inputs, outputs=outputs, case=case,
                    role="constructor", method=method, session_id=f"{episode_id}/repair{repair}",
                    store=store, metadata=metadata, turns=exp["turns_per_attempt"])
                outputs = session["files"]
                check_start = time.perf_counter()
                with store.step(self.run_id, "final_static_evaluation", **metadata):
                    evaluation = score_files(case, outputs, self.root/"_scratch")
                attempts.append({"repair": repair, "evaluation": evaluation,
                                 "evaluation_seconds": time.perf_counter()-check_start,
                                 "generation_seconds": session["duration_seconds"],
                                 "turns": session["turns"], "tool_calls": session["tool_calls"],
                                 "end_reason": session["end_reason"]})
                if evaluation["all_checks_pass"]:
                    break
            record = {"identity": identity, "episode_id": episode_id, "method": method,
                      "case_id": case["id"], "task_type": case["task_type"], "split": case["split"],
                      "phase": phase, "round": round_id, "repeat": repeat,
                      "first_pass": attempts[0]["evaluation"]["all_checks_pass"],
                      "final_pass": attempts[-1]["evaluation"]["all_checks_pass"],
                      "score": attempts[-1]["evaluation"]["score"], "attempts": attempts,
                      "files": outputs, "artifact_hash": digest(outputs), "state_hash": digest(state),
                      "repairs_used": len(attempts)-1, "started_at": start, "ended_at": utc(),
                      "wall_seconds": time.perf_counter()-clock,
                      "generation_seconds": sum(a["generation_seconds"] for a in attempts),
                      "evaluation_seconds": sum(a["evaluation_seconds"] for a in attempts)}
            store.put(key, record)
            self.store.put(key, {k: v for k, v in record.items() if k != "files"})
            print(f"{method} {phase} r{round_id} {case['id']} repeat{repeat} score={record['score']:.2f}", flush=True)
            return record
        finally:
            store.close()

    def evaluate(self, method, cases, state, phase, round_id):
        with self.store.step(self.run_id, "evaluation_batch", method=method, phase=phase, round=round_id):
            jobs = [(case, repeat) for case in cases
                    for repeat in range(1, self.config["experiment"]["repeats"]+1)]
            rows = bounded_map(lambda job: self.program_optimization_loop(method, job[0], state, phase, round_id, job[1]),
                               jobs, self.config["experiment"].get("max_workers", 1))
        return rows

    def evaluate_pair(self, cases, states, phase, rounds):
        jobs = [(method, case, repeat) for case in cases for method in METHODS
                for repeat in range(1, self.config["experiment"]["repeats"]+1)]
        with self.store.step(self.run_id, "paired_evaluation", phase=phase, rounds=rounds,
                             max_workers=self.config["experiment"].get("max_workers", 1)):
            rows = bounded_map(lambda job: self.program_optimization_loop(job[0], job[1], states[job[0]], phase,
                                rounds[job[0]], job[2]), jobs, self.config["experiment"].get("max_workers", 1))
        return {method: [row for row in rows if row["method"] == method] for method in METHODS}

    def propose(self, state, reference, round_id):
        selected = sorted(reference, key=lambda e: (e["score"], e["episode_id"]))[:6]
        evidence = {"state": state, "training_tasks": [public_input(c) for c in self.train],
                    "reference_metrics": metrics(reference),
                    "evidence_policy": "Six lowest-scoring training episodes. Artifact excerpts capped at 2000 characters each.",
                    "construction_reflection": [{"case": e["case_id"], "score": e["score"],
                        "checks": e["attempts"][-1]["evaluation"]["checks"],
                        "artifacts": {k: v[:2000] for k, v in e["files"].items()}} for e in selected]}
        key = f"proposal/{round_id}"
        saved = self.store.get(key)
        if saved:
            return saved
        with self.store.step(self.run_id, "optimizer", round=round_id):
            prompt = optimizer_prompt(OPTIMIZE, "task_driven_game",
                                      self.config.get("optimization", {}).get("physical_check", True))
            output = self.harness.run(prompt=prompt, inputs={"evidence.json": encode(evidence)}, outputs={},
                case=None, role="optimizer", method="harness_rsi", session_id=f"harness_rsi/_optimizer/round{round_id}",
                store=self.store, metadata={"phase": "optimization", "round": round_id},
                turns=self.config["experiment"]["optimizer_turns"])
            try:
                proposal = json.loads(output["files"].get("proposal.json", ""))
                updated = apply_proposal(proposal, state, [c["id"] for c in self.train+self.heldout],
                                         [c["prompt"] for c in self.train])
                result = {"valid": True, "proposal": proposal, "state": updated}
            except (ValueError, TypeError, KeyError) as exc:
                result = {"valid": False, "error": str(exc), "state": state}
            self.store.put(key, result)
            return result

    def harness_evolution_loop(self):
        if self.store.get("removed_methods"):
            raise ValueError("This historical study had results deleted and cannot be resumed; use a new run ID")
        if self.store.get("status") == "complete":
            return self.report()
        self.store.put("status", "running")
        empty = {"AGENTS.md": ""}
        self.store.put("state/0", empty)
        try:
            with self.store.step(self.run_id, "study_execution"):
                reference = self.evaluate_pair(self.train, dict.fromkeys(METHODS, empty), "train",
                                               dict.fromkeys(METHODS, 0))["harness_rsi"]
                state, selected_round = empty, 0
                for round_id in range(1, self.config["experiment"]["rounds"]+1):
                    if metrics(reference)["mean_static_score"] >= 100:
                        self.store.event(self.run_id, "training_ceiling", {"round": round_id, "score": 100})
                        break
                    proposal = self.propose(state, reference, round_id)
                    candidate = self.evaluate_pair(self.train, {"fixed_harness": empty, "harness_rsi": proposal["state"]},
                                                   "train", dict.fromkeys(METHODS, round_id))["harness_rsi"]
                    gain = metrics(candidate)["mean_static_score"]-metrics(reference)["mean_static_score"]
                    accepted = proposal["valid"] and gain > 0
                    self.store.put(f"decision/{round_id}", {"accepted": accepted, "gain": gain,
                        "candidate_state": proposal["state"], "reference_state": state,
                        "candidate_metrics": metrics(candidate), "reference_metrics": metrics(reference)})
                    if accepted:
                        state, reference, selected_round = proposal["state"], candidate, round_id
                    self.store.put(f"state/{round_id}", state)
                self.store.put("selected", {"round": selected_round, "state": state, "state_hash": digest(state)})
                self.evaluate_pair(self.heldout, {"fixed_harness": empty, "harness_rsi": state}, "heldout",
                                   {"fixed_harness": 0, "harness_rsi": selected_round})
            self.store.put("status", "complete")
        except BaseException as exc:
            self.store.put("status", "interrupted")
            self.store.event(self.run_id, "study_stopped", {"error_type": type(exc).__name__})
            raise
        finally:
            self.store.put("summary", self.report())
        return self.report()

    def report(self):
        return report(self.store, self.run_id)


def report(store, run_id):
    episodes = [r for _, r in store.records(f"episode/{run_id}/")]
    calls = [r for _, r in store.records(f"call/{run_id}/")]
    result = {"run_id": run_id, "status": store.get("status", "initialized"),
              "metric": "static construction compliance", "methods": {},
              "note": "No gameplay success measurement. Reported train rounds are not independent test tasks. "
                      "First/final-pass denominators are completed episodes; incomplete studies must not be treated as full-suite results."}
    removed = store.get("removed_methods", [])
    if removed:
        result["removed_methods"] = removed
    for method in METHODS:
        if method in removed:
            continue
        rows = [e for e in episodes if e["method"] == method]
        requests = [r for r in calls if r["method"] == method]
        heldout = [e for e in rows if e["phase"] == "heldout"]
        totals = {field: sum(r.get(field) or 0 for r in requests) for field in
                  ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")}
        totals["missing_usage_requests"] = sum(r.get("total_tokens") is None for r in requests)
        costs = {"actual_cost_usd_known": sum(r.get("actual_cost_usd") or 0 for r in requests),
                 "unknown_cost_requests": sum(r.get("actual_cost_usd") is None for r in requests),
                 "reserved_or_actual_usd": sum(r["accounted_cost_usd"] for r in requests),
                 "optimizer_actual_cost_usd_known": sum(r.get("actual_cost_usd") or 0 for r in requests if r.get("role") == "optimizer"),
                 "heldout_actual_cost_usd_known": sum(r.get("actual_cost_usd") or 0 for r in requests if r.get("phase") == "heldout")}
        result["methods"][method] = {"heldout": metrics(heldout),
            "heldout_by_task_type": {t: metrics([e for e in heldout if e["task_type"] == t]) for t in sorted({e['task_type'] for e in heldout})},
            "training_by_round": {str(i): metrics([e for e in rows if e["phase"] == "train" and e["round"] == i])
                                  for i in sorted({e['round'] for e in rows if e['phase'] == 'train'})},
            "api_requests": len(requests), "api_seconds": sum(r.get("duration_seconds", 0) for r in requests),
            "tokens": totals, "cost": costs}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "report", "export"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / 'configs/task_driven_game_gameplay.toml')
    parser.add_argument("--run-id")
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--case-id")
    args = parser.parse_args()
    config = configuration(args.config)
    if args.command == "plan":
        print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        return
    if not args.run_id:
        parser.error("--run-id is required")
    component(args.run_id)
    root = Path(config["experiment"]["output_root"])/config["model"]["id"].split("/")[-1]/"step1"
    if args.command == "run":
        if not args.allow_model_calls or not finite_number(args.budget_usd) or args.budget_usd <= 0:
            parser.error("run requires --allow-model-calls and a positive --budget-usd")
        if not providers.credentials(config["model"]).api_key:
            parser.error(f"Set {config['model']['api_key_env']} in the environment (or configs/providers.local.toml); "
                         "never put a key in an experiment config")
        with file_lock(root/".experiment.lock"), termination_signals():
            experiment = Experiment(config, args.run_id, args.budget_usd, authorized=True)
            try:
                print(json.dumps(experiment.harness_evolution_loop(), ensure_ascii=False, indent=2))
            finally:
                experiment.store.close()
    elif args.command == "report":
        store = Store(safe_child(root, f"_studies/{args.run_id}.sqlite3"), readonly=True)
        try:
            print(json.dumps(report(store, args.run_id), ensure_ascii=False, indent=2))
        finally:
            store.close()
    else:
        if not args.case_id or not args.method:
            parser.error("export requires --method and --case-id")
        component(args.case_id)
        store = Store(safe_child(root, f"{args.method}/{args.case_id}/results.sqlite3"), readonly=True)
        try:
            for _, row in store.records(f"episode/{args.run_id}/{args.method}/{args.case_id}/"):
                target = safe_child(root, f"_exports/{args.run_id}/{row['episode_id']}")
                target.mkdir(parents=True, exist_ok=True)
                for name, content in row["files"].items():
                    if name not in ARTIFACTS:
                        raise ValueError("Unexpected archived artifact name")
                    destination = safe_child(target, name)
                    destination.write_text(content)
                print(target)
        finally:
            store.close()


if __name__ == "__main__":
    main()

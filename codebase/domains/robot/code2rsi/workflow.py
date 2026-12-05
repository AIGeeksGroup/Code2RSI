#!/usr/bin/env python3
"""Minimal Default RSI on top of the fixed PyBullet harness.

    python workflow.py --config config.toml init       # v1: empty AGENTS.md
    python workflow.py --config config.toml baseline --allow-model-calls
    python workflow.py --config config.toml run --allow-model-calls
    python workflow.py --config config.toml measure --version N --allow-model-calls
    python workflow.py --config config.toml report

State = work/agent_state/AGENTS.md, appended to every prompt by harness.py
--guidance. Each round: evaluate the Reference on the training tasks
(dataset train_tasks; the fixed harness with its single repair is the
program_optimization_loop), let the Optimizer diagnose the failures and write one Candidate AGENTS.md,
evaluate it the same way, accept it only when its success rate is strictly
higher, otherwise restore the Reference from its snapshot. `measure` scores a
snapshot on the held-out eval_tasks (same task names, the fixed benchmark scenes).
Same contract as domains/dynamic_scene/code2rsi/workflow.py, reduced to one state file and a
JSON scoreboard; no yaml, no tar, no container.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[2]))
from optimizer import Optimizer, render_evidence
from framework.utils import providers


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_config(path):
    path = Path(path).resolve()
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    paths = cfg.setdefault("paths", {})
    paths["work"] = (base / paths.get("work", "work")).resolve()
    paths["output_root"] = (base / (paths.get("output_root") or os.environ.get(
        "PYBULLET_ROBOT_OUT", str(HERE.parents[2] / "outputs/robot")))).resolve()
    paths["harness"] = (base / paths.get("harness", "../harness/harness.py")).resolve()
    paths["python"] = paths.get("python") or sys.executable
    model = cfg.setdefault("model", {})
    model.setdefault("id", "deepseek-v4.1-flash")
    model.setdefault("dir_name", model["id"].split("/")[-1])
    model.setdefault("optimizer_id", model["id"])
    model.setdefault("provider", None)
    model.setdefault("endpoint", "deepseek")
    endpoint = providers.credentials(model)
    model.setdefault("api_key_env", endpoint.key_name())
    model.setdefault("base_url_env", endpoint.url_name() or "")
    model.setdefault("base_url", endpoint.base_url)
    model.setdefault("optimizer_max_tokens", 10240)
    model.setdefault("timeout_sec", 600)
    model.setdefault("temperature", None)
    opt = cfg.setdefault("optimization", {})
    all_tasks = ["pick_and_place", "manipulation_rearrangement", "navigation", "push", "pull", "packing", "assembly", "open_drawer"]
    opt.setdefault("train_tasks", list(all_tasks))
    opt.setdefault("heldout_tasks", list(all_tasks))
    opt.setdefault("rounds", 3)
    opt.setdefault("runs", 1)
    opt.setdefault("repairs", 1)
    opt.setdefault("proposal_tries", 2)
    opt.setdefault("run_timeout_sec", 180)
    opt.setdefault("jobs", 3)
    opt.setdefault("acceptance", "success")
    if opt["acceptance"] not in ("success", "success,progress"):
        raise SystemExit("optimization.acceptance must be 'success' or 'success,progress'")
    return cfg


def rank(evaluation, acceptance):
    key = (round(evaluation["score"], 6),)
    if acceptance == "success,progress":
        key += (round(evaluation.get("progress", 0.0), 6),)
    return key


TASK_SET_FOR_LABEL = {"train": "train", "heldout": "eval"}



class State:

    def __init__(self, work):
        self.work = Path(work)
        self.root = self.work / "agent_state"
        self.snapshots = self.work / "snapshots"

    @property
    def agents_md(self):
        return self.root / "AGENTS.md"

    def version(self):
        return int(read_json(self.root / "version.json", {"version": 1})["version"])

    def text(self):
        return self.agents_md.read_text(encoding="utf-8") if self.agents_md.is_file() else ""

    def init(self):
        if self.root.exists():
            raise SystemExit(f"{self.root} exists already")
        self.root.mkdir(parents=True)
        self.agents_md.write_text("", encoding="utf-8")
        write_json(self.root / "version.json", {"version": 1})
        self.snapshot(1)

    def write(self, version, text):
        self.agents_md.write_text(text, encoding="utf-8")
        write_json(self.root / "version.json", {"version": version})
        self.snapshot(version)

    def snapshot(self, version):
        target = self.snapshots / f"v{version}"
        if target.exists():
            return target
        target.mkdir(parents=True)
        shutil.copy2(self.agents_md, target / "AGENTS.md")
        return target

    def snapshot_text(self, version):
        return (self.snapshots / f"v{version}" / "AGENTS.md").read_text(encoding="utf-8")

    def restore(self, version):
        self.agents_md.write_text(self.snapshot_text(version), encoding="utf-8")
        write_json(self.root / "version.json", {"version": version})



class Controller:
    def __init__(self, cfg, allow_model_calls=False):
        self.cfg = cfg
        self.work = cfg["paths"]["work"]
        self.state = State(self.work)
        self.allow = allow_model_calls
        self.scoreboard_path = self.work / "scoreboard.json"
        self.attempts_path = self.work / "attempts.jsonl"

    def evaluation_fingerprint(self, version, tasks, label):
        paths, model = self.cfg['paths'], self.cfg['model']
        harness = paths['harness'].parent
        dataset = Path(os.environ.get('PYBULLET_ROBOT_DATASET', harness.parents[2] / 'data/robot'))
        task_set = self.cfg['optimization'].get('task_set', 'train') if label == 'train' else TASK_SET_FOR_LABEL[label]
        sources = [dataset / 'examples.json'] if task_set == 'examples' else sorted(
            (dataset / {'train': 'train_tasks', 'eval': 'eval_tasks', 'ext': 'eval_ext_tasks'}[task_set]).glob('*/task.json'))
        if not sources:
            raise ValueError(f'No task specifications for {task_set} in {dataset}')
        payload = dict(config=self.cfg, tasks=tasks, label=label, version=version,
                       guidance=self.state.snapshot_text(version),
                       base_url=os.environ.get(model['base_url_env'], model['base_url']))
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str, allow_nan=False).encode())
        for source in [Path(__file__), *sorted(harness.glob('*.py')), *sorted((harness / 'env').glob('*.py')), *sources]:
            digest.update(str(source).encode())
            digest.update(source.read_bytes())
        return digest.hexdigest()

    def run_tag(self, version, run, label="train"):
        return f"{label}-v{version}-r{run}"

    def evaluate(self, version, tasks, label="train", tag=None):
        opt, model, paths = self.cfg["optimization"], self.cfg["model"], self.cfg["paths"]
        if not tasks:
            raise ValueError("No cases configured for this evaluation")
        fingerprint = self.evaluation_fingerprint(version, tasks, label)
        guidance = self.state.snapshots / f"v{version}" / "AGENTS.md"
        model_dir = paths["output_root"] / model["dir_name"]
        per_task = {t: [] for t in tasks}
        progress = {t: [] for t in tasks}
        run_dirs = []
        for run in range(opt["runs"]):
            run_tag = tag if tag and opt["runs"] == 1 else (f"{tag}-r{run}" if tag else self.run_tag(version, run, label))
            run_dir = model_dir / run_tag
            run_dirs.append(run_dir)
            summary = read_json(run_dir / "summary.json")
            if summary is not None and (summary.get('evaluation_fingerprint') != fingerprint
                                        or set(summary.get('tasks', {})) != set(tasks) or summary.get('dry_run')):
                raise ValueError(f'Cached evaluation changed or lacks an identity: {run_dir}; use a new output directory')
            if summary is None:
                if not self.allow:
                    raise SystemExit(f"{run_dir / 'summary.json'} is missing; pass --allow-model-calls to run the harness")
                task_set = opt.get("task_set", "train") if label == "train" else TASK_SET_FOR_LABEL[label]
                cmd = [paths["python"], str(paths["harness"]), "--task-set", task_set,
                       "--task", ",".join(tasks), "--guidance", str(guidance),
                       "--run-tag", run_tag, "--model", model["id"], "--model-dir", model["dir_name"],
                       "--base-url", os.environ.get(model["base_url_env"], model["base_url"]),
                       "--api-key-env", model["api_key_env"], "--output-root", str(paths["output_root"]),
                       "--repairs", str(opt["repairs"]), "--run-timeout", str(opt["run_timeout_sec"]), "--jobs", str(opt["jobs"])]
                if model["provider"]:
                    cmd += ["--provider", model["provider"]]
                if model["temperature"] is not None:
                    cmd += ["--temperature", str(model["temperature"])]
                (self.work / "logs").mkdir(parents=True, exist_ok=True)
                with (self.work / "logs" / f"{run_tag}.log").open("a", encoding="utf-8") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                summary = read_json(run_dir / "summary.json")
                if summary is None:
                    raise SystemExit(f"harness produced no summary for {run_tag}; see {self.work / 'logs' / (run_tag + '.log')}")
                if set(summary.get('tasks', {})) != set(tasks) or summary.get('dry_run'):
                    raise ValueError(f'Harness returned an invalid evaluation: {run_dir}')
                summary['evaluation_fingerprint'] = fingerprint
                write_json(run_dir / 'summary.json', summary)
            for t in tasks:
                per_task[t].append(1.0 if summary["tasks"][t]["success"] else 0.0)
                progress[t].append(float(summary["tasks"][t].get("progress", 1.0 if summary["tasks"][t]["success"] else 0.0)))
        score = sum(sum(v) for v in per_task.values()) / (len(tasks) * opt["runs"])
        mean_progress = sum(sum(v) for v in progress.values()) / (len(tasks) * opt["runs"])
        return dict(version=version, label=label, tag=tag, fingerprint=fingerprint, score=score, progress=mean_progress,
                    per_task={t: sum(v) / len(v) for t, v in per_task.items()},
                    per_task_progress={t: round(sum(v) / len(v), 4) for t, v in progress.items()},
                    run_dirs=[str(d) for d in run_dirs], evaluated=now())

    def evidence_cases(self, evaluation):
        cases = []
        for run_dir in map(Path, evaluation["run_dirs"]):
            for task, score in evaluation["per_task"].items():
                folder = run_dir / task
                manifest = read_json(folder / "generation.json", {})
                attempts = []
                for a in manifest.get("attempts", []):
                    code_path = folder / a["directory"] / "generated.py"
                    code = code_path.read_text(encoding="utf-8") if code_path.is_file() else "(no code: " + str(a.get("error", "model reply unusable")) + ")"
                    lines = code.splitlines()
                    attempts.append(dict(attempt=a["attempt"], success=bool(a.get("success")),
                                         execution_error=bool(a.get("execution_error") or a.get("error")),
                                         feedback=read_json(code_path.with_name("feedback.json"), a.get("error")),
                                         code="\n".join(lines[:120]) + ("\n# ... truncated" if len(lines) > 120 else "")))
                prompt_path = folder / "prompt.txt"
                prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else ""
                prompt = prompt.split("\n## Agent notes\n")[0]
                cases.append(dict(task=task, success=bool(manifest.get("success")), prompt=prompt, attempts=attempts))
        return cases

    def scoreboard(self):
        board = read_json(self.scoreboard_path, {"reference": None, "evaluations": [], "heldout": []})
        for evaluation in board['evaluations'] + board['heldout']:
            expected = self.evaluation_fingerprint(evaluation['version'], list(evaluation['per_task']), evaluation['label'])
            if evaluation.get('fingerprint') != expected:
                raise ValueError('Scoreboard experiment or guidance changed; use a new work directory')
        return board

    def record_evaluation(self, board, evaluation):
        board["evaluations"] = [e for e in board["evaluations"] if not (e["version"] == evaluation["version"] and e["label"] == evaluation["label"])]
        board["evaluations"].append(evaluation)
        write_json(self.scoreboard_path, board)

    def attempts(self):
        if not self.attempts_path.is_file():
            return []
        return [json.loads(line) for line in self.attempts_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append_attempt(self, row):
        with self.attempts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def optimizer(self):
        model = self.cfg["model"]
        key = providers.credentials(model).api_key
        if not key:
            raise SystemExit(f"Missing {model['api_key_env']} in the environment (or configs/providers.local.toml)")
        return Optimizer(model["optimizer_id"], os.environ.get(model["base_url_env"], model["base_url"]), key,
                         max_tokens=model["optimizer_max_tokens"], timeout=model["timeout_sec"], provider=model["provider"],
                         physical_check=self.cfg["optimization"].get("physical_check", True))

    def measure_method(self, version, tag):
        board = self.scoreboard()
        if any(e.get("tag") == tag for e in board["heldout"]):
            cached = next(e for e in board['heldout'] if e.get('tag') == tag)
            if cached['version'] != version:
                raise ValueError('Held-out tag already belongs to another version')
            return cached
        evaluation = self.evaluate(version, self.cfg["optimization"]["heldout_tasks"], label="heldout", tag=tag)
        board = self.scoreboard()
        board["heldout"].append(evaluation)
        write_json(self.scoreboard_path, board)
        print(f"test {tag} (v{version}) success rate {evaluation['score']:.3f} {evaluation['per_task']}")
        return evaluation

    def baseline(self, measure_each=False):
        board = self.scoreboard()
        if board["reference"] is None:
            evaluation = self.evaluate(1, self.cfg["optimization"]["train_tasks"])
            board["reference"] = dict(version=1, score=evaluation["score"], progress=evaluation["progress"])
            self.record_evaluation(board, evaluation)
            print(f"baseline v1 train success rate {evaluation['score']:.3f} progress {evaluation['progress']:.3f} {evaluation['per_task']}")
        elif not measure_each:
            raise SystemExit("baseline exists already")
        if measure_each:
            self.measure_method(1, "fixed_harness")

    def reject_proposal(self, round_number, reason):
        if any(a['round'] == round_number for a in self.attempts()):
            raise ValueError(f'Round {round_number} already recorded')
        ref = self.scoreboard()['reference']
        self.append_attempt(dict(round=round_number, candidate_version=None, score=None, progress=None,
            reference_score=ref['score'], reference_progress=ref.get('progress'), accepted=False,
            reference_after=ref['version'], hypothesis=None, summary=reason, per_task={},
            failure_type='inadmissible_proposal', time=now()))
        print(f'[harness_evolution_loop] round {round_number}: reject invalid proposal; retain v{ref["version"]}: {reason}')

    def harness_evolution_loop(self, optimizer=None, measure_each=False):
        board = self.scoreboard()
        if board["reference"] is None:
            raise SystemExit("run `baseline` first")
        optimizer = optimizer or self.optimizer()
        done = len(self.attempts())
        if measure_each:
            for a in self.attempts():
                self.measure_method(a["reference_after"], f"rsi-{a['round']}")
        for round_index in range(done, self.cfg["optimization"]["rounds"]):
            board = self.scoreboard()
            ref = board["reference"]
            ref_eval = next(e for e in board["evaluations"] if e["version"] == ref["version"] and e["label"] == "train")
            evidence = render_evidence(self.state.snapshot_text(ref["version"]), ref["score"], self.evidence_cases(ref_eval), self.attempts())
            (self.work / "evidence").mkdir(parents=True, exist_ok=True)
            candidate_version = max(int(p.name[1:]) for p in self.state.snapshots.glob("v*")) + 1
            pending = list((self.work / 'evidence').glob(f'round{round_index+1}-v*.proposal.json'))
            if len(pending) == 1:
                candidate_version = int(pending[0].name.split('-v')[1].split('.')[0])
            (self.work / "evidence" / f"round{round_index + 1}-v{candidate_version}.md").write_text(evidence, encoding="utf-8")
            if pending:
                if len(pending) != 1:
                    raise ValueError('Ambiguous interrupted round proposals')
                proposal = read_json(pending[0])
                if self.state.snapshot_text(candidate_version) != proposal['agents_md']:
                    raise ValueError('Interrupted proposal differs from its snapshot')
                self.state.restore(candidate_version)
                print(f'[harness_evolution_loop] resume round {round_index+1}: reuse candidate v{candidate_version}', flush=True)
            else:
                try:
                    proposal = optimizer.propose(evidence, tries=self.cfg["optimization"]["proposal_tries"])
                except RuntimeError as exc:
                    if not str(exc).startswith('No admissible candidate after '):
                        raise
                    self.reject_proposal(round_index+1, str(exc))
                    if measure_each:
                        self.measure_method(ref['version'], f'rsi-{round_index+1}')
                    continue
                self.state.write(candidate_version, proposal["agents_md"])
                write_json(self.work / "evidence" / f"round{round_index + 1}-v{candidate_version}.proposal.json",
                           {k: v for k, v in proposal.items() if k != "raw"})
            evaluation = self.evaluate(candidate_version, self.cfg["optimization"]["train_tasks"])
            rule = self.cfg["optimization"]["acceptance"]
            accepted = rank(evaluation, rule) > rank(ref, rule)
            self.record_evaluation(board, evaluation)
            if accepted:
                board["reference"] = dict(version=candidate_version, score=evaluation["score"], progress=evaluation["progress"])
            else:
                self.state.restore(ref["version"])
            write_json(self.scoreboard_path, board)
            self.append_attempt(dict(round=round_index + 1, candidate_version=candidate_version, score=evaluation["score"],
                                     progress=evaluation["progress"], reference_score=ref["score"], reference_progress=ref.get("progress"),
                                     accepted=accepted, reference_after=board["reference"]["version"],
                                     hypothesis=proposal.get("hypothesis"), summary=proposal.get("summary"),
                                     per_task=evaluation["per_task"], time=now()))
            print(f"[harness_evolution_loop] round {round_index + 1}: v{candidate_version} {evaluation['score']:.3f}/{evaluation['progress']:.3f} vs "
                  f"v{ref['version']} {ref['score']:.3f}/{ref.get('progress', 0):.3f} -> {'ACCEPT' if accepted else 'reject'}")
            if measure_each:
                self.measure_method(board["reference"]["version"], f"rsi-{round_index + 1}")

    def measure(self, version):
        tasks = self.cfg["optimization"]["heldout_tasks"]
        if not (self.state.snapshots / f"v{version}").is_dir():
            raise SystemExit(f"no snapshot v{version}")
        evaluation = self.evaluate(version, tasks, label="heldout")
        board = self.scoreboard()
        board["heldout"] = [e for e in board["heldout"] if e["version"] != version] + [evaluation]
        write_json(self.scoreboard_path, board)
        print(f"held-out v{version} success rate {evaluation['score']:.3f} {evaluation['per_task']}")

    def report(self):
        board = self.scoreboard()
        lines = ["# PyBullet Default RSI report", "", f"Work: `{self.work}`", ""]
        if board["reference"]:
            lines += [f"Reference: v{board['reference']['version']} (train success rate {board['reference']['score']:.3f})", ""]
        lines += [f"Acceptance rule: {self.cfg['optimization']['acceptance']}; policy temperature: {self.cfg['model']['temperature']}", "",
                  "| round | candidate | train score / progress | reference | accepted | summary |", "|---|---|---|---|---|---|"]
        for a in self.attempts():
            candidate = f"v{a['candidate_version']}" if a['candidate_version'] is not None else 'invalid proposal'
            score = f"{a['score']:.3f} / {a.get('progress', 0):.3f}" if a['score'] is not None else 'not evaluated'
            lines.append(f"| {a['round']} | {candidate} | {score} | "
                         f"{a['reference_score']:.3f} / {a.get('reference_progress') or 0:.3f} | "
                         f"{'yes' if a['accepted'] else 'no'} | {(a.get('summary') or '').replace('|', '/')} |")
        lines += ["", "| version | label | results folder | score | progress | per task |", "|---|---|---|---|---|---|"]
        for e in board["evaluations"] + board["heldout"]:
            lines.append(f"| v{e['version']} | {e['label']} | {e.get('tag') or '-'} | {e['score']:.3f} | {e.get('progress', 0):.3f} | {json.dumps(e['per_task'])} |")
        text = "\n".join(lines) + "\n"
        (self.work / "report.md").write_text(text, encoding="utf-8")
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-model-calls", action="store_true", help="required by baseline/run/measure")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "baseline", "run", "report", "check"):
        sub.add_parser(name)
    sub.add_parser("pipeline", help="init if needed -> baseline -> rounds -> report, measuring the state on the test "
                                    "tasks after the baseline (fixed_harness) and after every round (rsi-<k>); resumable")
    m = sub.add_parser("measure")
    m.add_argument("--version", type=int, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctl = Controller(cfg, allow_model_calls=args.allow_model_calls)
    if args.command == "check":
        missing = [str(p) for p in (cfg["paths"]["harness"], Path(cfg["paths"]["python"])) if not Path(p).exists()]
        print(json.dumps(dict(work=str(cfg["paths"]["work"]), output_root=str(cfg["paths"]["output_root"]),
                              harness=str(cfg["paths"]["harness"]), python=cfg["paths"]["python"], missing=missing,
                              train=cfg["optimization"]["train_tasks"], heldout=cfg["optimization"]["heldout_tasks"]), indent=2))
        return 1 if missing else 0
    if args.command == "init":
        ctl.state.init(); print(f"initialised {ctl.state.root} at v1")
    elif args.command == "baseline":
        ctl.baseline()
    elif args.command == "run":
        ctl.harness_evolution_loop()
    elif args.command == "measure":
        ctl.measure(args.version)
    elif args.command == "pipeline":
        if not ctl.state.root.exists():
            ctl.state.init()
        ctl.baseline(measure_each=True)
        ctl.harness_evolution_loop(measure_each=True)
        ctl.report()
    elif args.command == "report":
        ctl.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

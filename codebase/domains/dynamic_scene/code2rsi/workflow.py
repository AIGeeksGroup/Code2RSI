#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime
import json
import hashlib
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

from bench import Bench, BenchmarkInvalid, EvaluationFailed, rendered_statement, trace_excerpt
from configuration import dependency_errors, load_config
from optimizer import Optimizer, inadmissible, probes_inadmissible
from physics import Probes, inventory, pass_rate, summarize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from framework.execution import atomic_text, experiment_lock, locked_work, safe_child, termination_signals
from framework.utils import providers


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None



class State:

    def __init__(self, work: Path):
        self.work = work
        self.root = work / "agent_state"
        self.snapshots = work / "snapshots"

    def version(self) -> int:
        config = yaml.safe_load((self.root / "system_config.yaml").read_text(encoding="utf-8")) or {}
        return int(config.get("version", 1))

    @locked_work
    def set_version(self, version: int) -> None:
        if type(version) is not int or version < 1:
            raise ValueError('Version must be a positive integer')
        atomic_text(self.root / "system_config.yaml", yaml.safe_dump({"version": version}))

    def files(self) -> dict[str, str]:

        found = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_symlink():
                raise ValueError("Symlink in Agent State")
            relative = path.relative_to(self.root).as_posix()
            if path.is_file() and (relative == "AGENTS.md" or relative.startswith("skills/")):
                found[relative] = path.read_text(encoding="utf-8", errors="replace")
        return found

    @locked_work
    def init(self) -> None:
        if self.root.exists():
            raise SystemExit(f"{self.root} exists already")
        (self.root / "skills").mkdir(parents=True)
        (self.root / "AGENTS.md").write_text("", encoding="utf-8")
        self.set_version(1)

    @locked_work
    def snapshot(self, version: int) -> Path:

        path = self.snapshots / f"v{version}.tar.gz"
        if path.is_file():
            return path
        if self.version() != version:
            raise SystemExit(f"cannot snapshot v{version}: the State is at v{self.version()}")
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self.files()
        partial = path.with_suffix(".partial")
        with tarfile.open(partial, "w:gz") as archive:
            archive.add(self.root, arcname="agent_state")
        with tarfile.open(partial) as archive:
            archive.getmembers()
        partial.rename(path)
        return path

    def extract(self, version: int, target: Path) -> Path:
        with tarfile.open(self.snapshots / f"v{version}.tar.gz") as archive:
            if any(m.issym() or m.islnk() for m in archive.getmembers()):
                raise ValueError("Links are not permitted in state snapshots")
            archive.extractall(target, filter="data")
        return target / "agent_state"

    @locked_work
    def restore(self, version: int) -> None:

        with tempfile.TemporaryDirectory(dir=self.root.parent) as temporary:
            restored = self.extract(version, Path(temporary))
            if self.root.exists():
                shutil.rmtree(self.root)
            shutil.move(str(restored), self.root)
        if self.version() != version:
            raise SystemExit(f"restoring v{version} failed")

    @locked_work
    def apply(self, proposal: dict, version: int) -> None:
        if type(version) is not int or version < 1:
            raise ValueError('Version must be a positive integer')
        for name in [item['path'] for item in proposal['files']] + proposal['delete']:
            safe_child(self.root, name)
            if name != 'AGENTS.md' and not name.startswith('skills/'):
                raise ValueError('Only AGENTS.md and skills may be changed')
        for item in proposal["files"]:
            path = safe_child(self.root, item["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_text(path, item["content"])
        for relative in proposal["delete"]:
            safe_child(self.root, relative).unlink(missing_ok=True)
        for directory in sorted((self.root / "skills").glob("**/"), reverse=True):
            if directory != self.root / "skills" and not any(directory.iterdir()):
                directory.rmdir()
        self.set_version(version)



class Scoreboard:

    def __init__(self, path: Path):
        self.path = path
        self.work = path.parent

    def entries(self) -> list[dict]:
        return (yaml.safe_load(self.path.read_text(encoding="utf-8")) or []) if self.path.is_file() else []

    def reference(self) -> dict | None:
        entries = self.entries()
        return entries[-1] if entries else None

    @locked_work
    def append(self, entry: dict) -> None:
        entries = self.entries()
        existing = [e for e in entries if e['version'] == entry['version']]
        if existing:
            if existing != [entry]:
                raise RuntimeError('Conflicting scoreboard version; refusing overwrite')
            return
        if entries and entry['version'] <= entries[-1]['version']:
            raise RuntimeError('Scoreboard versions must increase')
        entries.append(entry)
        atomic_text(self.path, yaml.safe_dump(entries, sort_keys=False, allow_unicode=True))
        stored = self.reference()
        if (stored["agent_id"], stored["version"], stored["score"]) != (
                entry["agent_id"], entry["version"], entry["score"]):
            raise SystemExit("the appended Evaluation does not read back")


def evaluation_entry(config: dict, version: int, results: dict[str, list[dict]],
                     title: str, summary: str) -> dict:

    def averages(rows: list[dict]) -> tuple[float, float | None, int]:
        costs = [row["cost"] for row in rows if row["cost"] is not None]
        return (round(mean([row["score"] for row in rows]), 2),
                round(mean(costs), 6) if costs else None,
                int(round(mean([row["duration_ms"] for row in rows]))))

    cases = []
    for case, runs in results.items():
        score, cost, duration = averages(runs)
        cases.append({"case": case, "score": score, "cost": cost, "duration_ms": duration,
                      "runs": [{key: run[key] for key in ("score", "cost", "duration_ms", "session_id")}
                               for run in runs]})
    score, cost, duration = averages(cases)
    agent = config["test_agent"]
    return {"time": now(), "agent_id": agent["agent"], "version": version,
            "provider": agent.get("provider", "openai-compatible"), "model_id": agent["model"],
            "thinking_level": agent["effort"], "summary_title": title, "summary": summary,
            "score": score, "cost": cost, "duration_ms": duration, "cases": cases}



class Controller:
    def __init__(self, config: dict, bench=None, optimizer=None):
        self.config = config
        self.work = (HERE / config["paths"].get("work", "work")).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.cases = list(config["benchmark"]["cases"])
        self.opt = config["optimization"]
        self.bench = bench or Bench(config, self.work)
        self.optimizer = optimizer or Optimizer(config["optimizer"])
        self.state = State(self.work)
        self.board = Scoreboard(self.work / "scoreboard.yaml")
        self.attempts_path = self.work / "attempts.jsonl"
        self.pending_path = self.work / "pending.json"
        self.physics = config.get("physics", {})
        self._probes = None

    @property
    def probes(self):
        if self._probes is None and self.physics.get("enabled"):
            self._probes = Probes(self.config, self.work)
        return self._probes

    @locked_work
    def frozen(self, runs: int | None = None) -> None:
        agent = self.config["test_agent"]
        current = {"cases": self.cases, "agent": agent["agent"], "model": agent["model"],
                   "effort": agent["effort"], "score_keys": list(self.config["benchmark"]["score_keys"])}
        current['runtime'] = {k: v for k, v in self.config.items() if k in ('paths', 'test_agent', 'physics', 'evaluation')}
        source = hashlib.sha256()
        for module in sorted(HERE.glob('*.py')) + [HERE.parents[2] / 'framework/execution.py', HERE.parents[2] / 'framework/isolation.py']:
            source.update(module.name.encode())
            source.update(module.read_bytes())
        repo = Path(self.config['paths']['benchmark_repo'])
        for relative in ('harness/runtime/infer.py', 'harness/runtime/common.py', 'harness/runtime/score.py',
                         'harness/stirrup/runner.py', 'harness/agent_context/TASK.md',
                         self.config['paths'].get('runtime_template', '.local/runtime.template.toml')):
            file = repo / relative
            source.update(str(relative).encode())
            source.update(file.read_bytes() if file.is_file() else b'<missing>')
        current['implementation'] = source.hexdigest()
        path = self.work / "experiment.json"
        stored = json.loads(path.read_text()) if path.is_file() else {}
        if stored and 'implementation' not in stored:
            raise SystemExit('Legacy experiment has no isolation fingerprint; use a fresh work directory')
        for key, value in current.items():
            if key in stored and stored[key] != value:
                raise SystemExit(f"config {key} = {value!r} differs from the frozen experiment ({stored[key]!r})")
        if runs is not None:
            if stored.get("runs", runs) != runs:
                raise SystemExit(f"runs = {runs} differs from the frozen runs = {stored['runs']}")
            current["runs"] = runs
        atomic_text(path, json.dumps(stored | current, indent=2) + "\n")

    def attempts(self) -> list[dict]:
        if not self.attempts_path.is_file():
            return []
        return [json.loads(line) for line in self.attempts_path.read_text().splitlines() if line.strip()]

    @locked_work
    def write_attempts(self, attempts: list[dict]) -> None:
        atomic_text(self.attempts_path, "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in attempts))

    @locked_work
    def status(self, reason: str) -> None:
        reference = self.board.reference()
        atomic_text(self.work / "status.json", json.dumps({
            "time": now(), "stop_reason": reason,
            "retained_version": reference and reference["version"],
            "retained_score": reference and reference["score"]}, indent=2) + "\n")
        print(f"[stop] {reason}", flush=True)

    @locked_work
    def baseline(self) -> None:
        if self.board.entries():
            raise SystemExit("the Formal Baseline exists already")
        if self.state.version() != 1 or any(self.state.files().values()):
            raise SystemExit("the Formal Baseline is measured on H1, the empty State at version 1")
        self.frozen()
        before = self.state.files()
        results = self.bench.evaluate(self.state.root, 1, self.cases, 1)
        if self.state.files() != before or self.state.version() != 1:
            raise SystemExit("the State changed during the Formal Baseline")
        if all(run["score"] == 0.0 for runs in results.values() for run in runs):
            endpoint = providers.credentials(self.config["test_agent"], "gpt")
            raise SystemExit(
                "every Formal Baseline run scored 0: nothing was delivered. Check the endpoint and key "
                f"({endpoint.url_name()} / {endpoint.key_name()}) "
                f"and the newest log under {self.work / 'logs' / 'v1'}; no Baseline was recorded")
        self.board.append(evaluation_entry(self.config, 1, results, "Formal Baseline (H1)",
                                           "The empty Agent State: the official 4DCodeBench task."))
        print(f"[baseline] score {self.board.reference()['score']}", flush=True)

    @locked_work
    def harness_evolution_loop(self) -> None:
        runs, rounds = int(self.opt["runs"]), int(self.opt["rounds"])
        target, tries = float(self.opt["target"]), int(self.opt.get("proposal_tries", 3))
        self.frozen(runs)
        self._recover_commit()
        reference = self.board.reference()
        if reference is None:
            raise SystemExit("no Formal Baseline: run `baseline` first")
        attempts = self.attempts()
        while True:
            pending = json.loads(self.pending_path.read_text()) if self.pending_path.is_file() else None
            if pending is None and self.state.version() != reference["version"]:
                return self.status(f"the State is at v{self.state.version()}, the Reference at "
                                   f"v{reference['version']}: changed outside the harness_evolution_loop")
            done = sum(1 for a in attempts if a.get("decision") in ("accepted", "rejected"))
            if pending is None and reference["score"] >= target:
                return self.status(f"the Reference reached the target {target}")
            if pending is None and done >= rounds:
                return self.status(f"round limit {rounds} reached")

            if pending is None:
                self.state.snapshot(reference["version"])
                physics, physics_record = self.physical_reflection(reference, attempts)
                evidence = self.evidence(reference, attempts) + physics
                proposal, usage, feedback = None, [], None
                for _ in range(tries):
                    try:
                        candidate, used = self.optimizer.propose(evidence, feedback)
                    except ValueError as exc:
                        feedback = [f"the reply could not be read: {exc}"]
                        continue
                    usage.append(used)
                    feedback = inadmissible(candidate, self.state.files(), self.cases)
                    if not feedback:
                        proposal = candidate
                        break
                    print(f"[harness_evolution_loop] inadmissible: {feedback}", flush=True)
                if proposal is None:
                    return self.status("no admissible Candidate could be constructed")
                if attempts and "hypothesis_supported" not in attempts[-1]:
                    attempts[-1]["hypothesis_supported"] = proposal.get("previous_hypothesis_supported")
                    attempts[-1]["hypothesis_note"] = proposal.get("previous_hypothesis_note")
                    self.write_attempts(attempts)
                version = max([reference["version"]] + [a["version"] for a in attempts]) + 1
                pending = {"version": version, "reference_version": reference["version"],
                           "reference_score": reference["score"], "proposal": proposal,
                           "optimizer_usage": usage, "files": sorted(self.state.files()),
                           "physics": physics_record}
                atomic_text(self.pending_path, json.dumps(pending, ensure_ascii=False, indent=2))
                print(f"[harness_evolution_loop] v{version}: {proposal['summary_title']}", flush=True)

            self._activate_pending(pending)
            version, proposal = pending["version"], pending["proposal"]
            before = self.state.files()
            try:
                results = self.bench.evaluate(self.state.root, version, self.cases, runs)
            except (EvaluationFailed, BenchmarkInvalid) as exc:
                return self.status(f"evaluation of v{version} incomplete ({exc}); `run` resumes it")
            if self.state.files() != before or self.state.version() != version:
                return self.status(f"the State changed while v{version} was evaluated")
            entry = evaluation_entry(self.config, version, results,
                                     proposal["summary_title"], proposal["summary"])
            accepted = entry["score"] > reference["score"]
            attempts.append({
                "time": now(), "version": version, "reference_version": pending["reference_version"],
                "reference_score": pending["reference_score"], "score": entry["score"], "runs": runs,
                "decision": "accepted" if accepted else "rejected",
                "summary_title": proposal["summary_title"], "summary": proposal["summary"],
                "diagnosis": proposal.get("diagnosis"), "hypothesis": proposal["hypothesis"],
                "predicted_behavior_change": proposal["predicted_behavior_change"],
                "changed": [item["path"] for item in proposal["files"]], "deleted": proposal["delete"],
                "cases": [{key: case[key] for key in ("case", "score", "runs")} for case in entry["cases"]],
                "physical_reflection": proposal.get("physical_reflection"),
                "physics": pending.get("physics", {}),
                "optimizer_usage": pending["optimizer_usage"]})
            commit = {'entry': entry, 'accepted': accepted, 'attempts': attempts, 'pending': pending}
            atomic_text(self.work / 'round-commit.json', json.dumps(commit, ensure_ascii=False))
            self._recover_commit()
            reference = self.board.reference()
            print(f"[harness_evolution_loop] v{version} {entry['score']} vs v{pending['reference_version']} "
                  f"{pending['reference_score']}: {attempts[-1]['decision']}", flush=True)

    @locked_work
    def measure(self, version: int, cases: list[str], runs: int) -> None:

        if type(version) is not int or version < 1 or type(runs) is not int or runs < 1 or not cases or len(set(cases)) != len(cases):
            raise ValueError('Measurement needs a positive version/runs and unique cases')
        overlap = sorted(set(cases) & set(self.cases))
        if overlap:
            raise SystemExit(f"{overlap} are training Cases")
        self.frozen()
        self._recover_commit()
        if version not in {entry['version'] for entry in self.board.entries()}:
            raise ValueError('Measurement requires a retained version')
        key = hashlib.sha256(json.dumps([sorted(cases), runs]).encode()).hexdigest()[:16]
        destination = self.work / 'measure' / f'v{version}-{key}.yaml'
        if destination.exists():
            print(f'[measure] reusing {destination}', flush=True)
            return
        with tempfile.TemporaryDirectory(dir=self.work) as temporary:
            if version == self.state.version() and not self.pending_path.is_file():
                state_dir = self.state.root
            else:
                state_dir = self.state.extract(version, Path(temporary))
            results = self.bench.evaluate(state_dir, version, cases, runs)
        entry = evaluation_entry(self.config, version, results, f"held-out v{version}", "")
        out = self.work / "measure"
        out.mkdir(exist_ok=True)
        atomic_text(destination, yaml.safe_dump(entry, sort_keys=False))
        print(f"[measure] v{version} on {len(cases)} held-out Cases: {entry['score']}", flush=True)

    @locked_work
    def _activate_pending(self, pending):
        self.state.restore(pending['reference_version'])
        self.state.apply(pending['proposal'], pending['version'])

    @locked_work
    def _recover_commit(self):
        path = self.work / 'round-commit.json'
        if not path.exists():
            return
        commit = json.loads(path.read_text())
        pending = commit['pending']
        current = self.board.reference()
        allowed = {pending['reference_version']}
        if commit['accepted']:
            allowed.add(pending['version'])
        if current is None or current['version'] not in allowed:
            raise RuntimeError('Decision journal conflicts with Reference; refusing overwrite')
        if commit['entry']['version'] != pending['version']:
            raise RuntimeError('Decision journal has a mismatched candidate version')
        existing = [e for e in self.board.entries() if e['version'] == pending['version']]
        if existing and existing != [commit['entry']]:
            raise RuntimeError('Decision journal conflicts with recorded evaluation')
        if commit['accepted']:
            self._activate_pending(pending)
            self.board.append(commit['entry'])
        else:
            self.state.restore(pending['reference_version'])
        self.write_attempts(commit['attempts'])
        self.pending_path.unlink(missing_ok=True)
        path.unlink()

    def worlds(self, reference: dict, attempts: list[dict]) -> list[tuple[str, Path]]:

        sources = [(reference["version"], reference["cases"])]
        if attempts and attempts[-1]["decision"] == "rejected":
            sources.append((attempts[-1]["version"], attempts[-1]["cases"]))
        found = []
        for version, cases in sources:
            for case in cases:
                for index, run in enumerate(case["runs"], 1):
                    world = self.work / run["session_id"] / "workspace" / "world"
                    if world.is_dir():
                        found.append((f"v{version} {case['case']} run {index} (score {run['score']})", world))
        return found

    def physical_reflection(self, reference: dict, attempts: list[dict]) -> tuple[str, dict]:

        if self.probes is None:
            return "", {}
        out = self.work / "physics"
        out.mkdir(exist_ok=True)
        previous = sorted(out.glob("round*.json"))
        last = json.loads(previous[-1].read_text()) if previous else None
        worlds = self.worlds(reference, attempts)
        limit = int(self.physics.get("result_chars", 12000))
        statement = rendered_statement(self.bench.repo, self.bench.context(reference["version"])) \
            if hasattr(self.bench, "repo") else {}
        parts = ["# Format docs"] + [f"## {name}\n\n{text}" for name, text in statement.items()]
        parts.append("# Current probes")
        parts += [f"## {name}\n\n{text}" for name, text in self.probes.files().items()] or ["(none yet)"]
        if last:
            parts.append(f"# Results of the current probes in round {last['round']}\n\n"
                         + summarize(last["results"], limit))
        parts.append("# Worlds the probes will run on")
        parts += [f"## {label}\n{inventory(world)}" for label, world in worlds] or ["(no delivered world)"]
        evidence = "\n\n".join(parts)

        reply, feedback, usage, results = None, None, [], {}
        for _ in range(int(self.physics.get("probe_tries", 2))):
            try:
                candidate, used = self.optimizer.reflect_physics(evidence, feedback)
            except ValueError as exc:
                feedback = [f"the reply could not be read: {exc}"]
                continue
            usage.append(used)
            feedback = probes_inadmissible(candidate, self.cases)
            if feedback:
                continue
            reply = candidate
            self.probes.apply(reply)
            results = self.probes.run(worlds)
            feedback = [f"{name} on {label}: {report['error'][:400]}"
                        for label, reports in results.items() for name, report in reports.items()
                        if "error" in report]
            if not feedback:
                break
            print(f"[physics] probe errors: {len(feedback)}", flush=True)
        if reply is None:
            results = self.probes.run(worlds)
        record = {"round": len(attempts) + 1, "note": reply and reply.get("note"),
                  "probes": [p.name for p in self.probes.probes()], "pass_rate": pass_rate(results),
                  "worlds": [label for label, _ in worlds], "usage": usage, "results": results}
        (out / f"round{record['round']:03d}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
        print(f"[physics] round {record['round']}: probes {record['probes']}, pass rate {record['pass_rate']}",
              flush=True)
        section = ["", "# Physical reflection",
                   f"Your physics probes ({', '.join(record['probes']) or 'none'}) ran on the delivered worlds. "
                   f"Your note when writing them: {record['note'] or '(no admissible revision this round)'}",
                   summarize(results, limit)]
        return "\n\n".join(section), {key: record[key] for key in ("round", "note", "probes", "pass_rate")}

    def evidence(self, reference: dict, attempts: list[dict]) -> str:
        limit = int(self.config["optimizer"].get("trace_chars", 20000))
        statement = rendered_statement(self.bench.repo, self.bench.prepare_context(
            self.state.root, reference["version"])) if hasattr(self.bench, "repo") else {}
        parts = ["# Statement (what the Test Agent is given under /task)"]
        parts += [f"## {name}\n\n{text}" for name, text in statement.items()]
        files = self.state.files()
        parts.append(f"# Reference Agent State (v{reference['version']})")
        parts += [f"## {path}\n\n{text}" for path, text in files.items()] or ["(empty: H1)"]
        parts.append(f"# Reference Evaluation: score {reference['score']} over {len(reference['cases'])} Cases")
        for case in reference["cases"]:
            parts.append(f"## Case {case['case']}: score {case['score']}")
            for index, run in enumerate(case["runs"], 1):
                parts.append(f"### Run {index}: score {run['score']}\n\n"
                             + trace_excerpt(self.work / run["session_id"], limit))
        if attempts:
            parts.append("# Prior attempts in this optimization (oldest first)")
            for attempt in attempts:
                scores = ", ".join(f"{c['case']} {c['score']}" for c in attempt["cases"])
                parts.append(
                    f"## v{attempt['version']} ({attempt['decision']}): {attempt['summary_title']}\n"
                    f"score {attempt['score']} vs Reference v{attempt['reference_version']} "
                    f"{attempt['reference_score']}; per Case: {scores}\n"
                    f"hypothesis: {attempt['hypothesis']}\nchanged: {attempt['changed']} deleted: {attempt['deleted']}")
            last = attempts[-1]
            if last["decision"] == "rejected":
                parts.append(f"# Traces of the last rejected Candidate v{last['version']}")
                for case in last["cases"]:
                    for index, run in enumerate(case["runs"], 1):
                        parts.append(f"## {case['case']} Run {index}: score {run['score']}\n\n"
                                     + trace_excerpt(self.work / run["session_id"], limit // 2))
        return "\n\n".join(parts)

    def costs(self) -> dict:

        sys.path.insert(0, str(Path(self.config["paths"]["benchmark_repo"]) / "harness" / "runtime"))
        from cost import _price

        reused_path = self.work / "reused.json"
        reused = set(json.loads(reused_path.read_text())) if reused_path.is_file() else set()
        agent = {"new": 0.0, "reused": 0.0, "runs": 0, "reused_runs": 0, "unpriced": 0}
        for path in sorted((self.work / "runs").glob("v*/*/*/*/*/run.json")):
            cost = json.loads(path.read_text()).get("cost_usd")
            key = "reused" if str(path.parent.relative_to(self.work)) in reused else "new"
            agent["unpriced"] += cost is None
            agent[key] += cost or 0.0
            agent["runs" if key == "new" else "reused_runs"] += 1
        usages = [u for a in self.attempts() for u in a.get("optimizer_usage", [])]
        if self.pending_path.is_file():
            usages += json.loads(self.pending_path.read_text()).get("optimizer_usage", [])
        for path in sorted((self.work / "physics").glob("round*.json")):
            usages += json.loads(path.read_text()).get("usage", [])
        optimizer = {"calls": len(usages), "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
        for usage in usages:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            prompt, completion = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            priced = _price({"input_tokens": prompt - cached, "cached_input_tokens": cached,
                             "cache_write_tokens": 0, "output_tokens": completion,
                             "reasoning_output_tokens": 0}, "optimizer", self.config["optimizer"]["model"])
            optimizer["input_tokens"] += prompt
            optimizer["output_tokens"] += completion
            optimizer["usd"] += priced["cost_usd"] or 0.0
        return {"agent": agent, "optimizer": optimizer,
                "total_new_usd": round(agent["new"] + optimizer["usd"], 4)}

    @locked_work
    def report(self) -> Path:
        lines = ["# Default RSI on 4DCodeBench", ""]
        status = self.work / "status.json"
        if status.is_file():
            info = json.loads(status.read_text())
            lines += [f"- stop reason: {info['stop_reason']}",
                      f"- retained: v{info['retained_version']} (score {info['retained_score']})", ""]
        lines += ["| version | score | Runs/Case | Reference | Reference physics ok | decision "
                  "| hypothesis supported | change |",
                  "|---|---|---|---|---|---|---|---|"]
        base = self.board.entries()[:1]
        for entry in base:
            lines.append(f"| v{entry['version']} | {entry['score']} | 1 | — | — | Formal Baseline | — | H1 |")
        for a in self.attempts():
            physics = a.get("physics") or {}
            lines.append(f"| v{a['version']} | {a['score']} | {a['runs']} | v{a['reference_version']} "
                         f"{a['reference_score']} | {physics.get('pass_rate', '—')} | {a['decision']} "
                         f"| {a.get('hypothesis_supported', '—')} | {a['summary_title']} |")
        lines += ["", "Reference physics ok: share of passed checks of that round's probes on the Reference "
                  "(and last rejected) worlds; probes change between rounds. Details in `work/physics/`."]
        lines += ["", "Test Sessions are the run directories under `work/runs/v<version>/`."]
        spend = self.costs()
        agent, optimizer = spend["agent"], spend["optimizer"]
        lines += ["", "## Cost (USD)", "",
                  f"- Test Agent: {agent['runs']} new runs ${agent['new']:.2f}"
                  + (f"; {agent['reused_runs']} reused runs ${agent['reused']:.2f} (paid earlier)"
                     if agent["reused_runs"] else "")
                  + (f"; {agent['unpriced']} runs without a price" if agent["unpriced"] else ""),
                  f"- Optimizer: {optimizer['calls']} calls, {optimizer['input_tokens']} input + "
                  f"{optimizer['output_tokens']} output tokens, ${optimizer['usd']:.2f}",
                  f"- **Spent in this experiment: ${spend['total_new_usd']:.2f}**"]
        path = self.work / "report.md"
        atomic_text(path, "\n".join(lines) + "\n")
        return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RSI on 4DCodeBench")
    parser.add_argument("--config", type=Path, default=HERE.parents[2] / 'configs/dynamic_scene.toml')
    parser.add_argument("command", choices=("check", "init", "baseline", "run", "measure", "report"))
    parser.add_argument("--version", type=int)
    parser.add_argument("--cases", default="")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--allow-model-calls", action="store_true", help="Allow Test Agent and Optimizer API calls")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.command == "measure" and (args.version is None or not args.cases or args.runs < 1):
        parser.error("measure needs --version, --cases and --runs >= 1")
    if args.command in ('baseline', 'run', 'measure') and not args.allow_model_calls:
        parser.error('Model execution is disabled; pass --allow-model-calls')
    if args.command in ("check", "baseline", "run", "measure"):
        errors = dependency_errors(config)
        if errors:
            print("Local dependency check failed:\n- " + "\n- ".join(errors), file=sys.stderr)
            return 1
        if args.command == "check":
            print("Local framework files are present. No API, container or GPU job was started.")
            return 0
    with termination_signals(), experiment_lock(Path(config['paths']['work'])):
        controller = Controller(config)
        if args.command == "init":
            controller.state.init()
        elif args.command == "baseline":
            controller.baseline()
        elif args.command == "run":
            controller.harness_evolution_loop()
            print(controller.report())
        elif args.command == "measure":
            controller.measure(args.version, [c for c in args.cases.split(",") if c], args.runs)
        else:
            print(controller.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

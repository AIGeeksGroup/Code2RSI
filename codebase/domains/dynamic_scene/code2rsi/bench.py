from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from framework.execution import atomic_text, bounded_map, file_lock, locked_work, run_process, safe_child
from framework.isolation import check, clean_env, command as sandbox_command, runtime_paths
from framework.utils import providers
TASK_MOUNT = "/task"
SKIPPED = ("not_applicable", "excluded")


class EvaluationFailed(Exception):
    pass


class BenchmarkInvalid(Exception):
    pass


@dataclass(frozen=True)
class Cell:
    case: str
    run: int
    run_dir: Path



def skill_description(skill_md: Path) -> str:
    match = re.search(r"^description:\s*(.+)$", skill_md.read_text(encoding="utf-8"), re.M)
    return match.group(1).strip() if match else ""


def render_context(repo: Path, state_dir: Path, out: Path) -> None:

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(repo / "harness" / "agent_context", out)
    notes_path = state_dir / "AGENTS.md"
    notes = notes_path.read_text(encoding="utf-8").strip() if notes_path.is_file() else ""
    skills_dir = state_dir / "skills"
    skills = sorted(p for p in skills_dir.iterdir() if p.is_dir()) if skills_dir.is_dir() else []
    if skills:
        shutil.copytree(skills_dir, out / "skills")
    if not notes and not skills:
        return
    extra = []
    if notes:
        extra += ["", "## Agent notes", "", notes]
    if skills:
        extra += ["", "## Skills", "",
                  f"Read-only skills are in `{TASK_MOUNT}/skills/`. "
                  "Each folder's `SKILL.md` says when and how to use it."]
        for skill in skills:
            md = skill / "SKILL.md"
            description = skill_description(md) if md.is_file() else ""
            extra.append(f"- `{TASK_MOUNT}/skills/{skill.name}`" + (f": {description}" if description else ""))
    task = out / "TASK.md"
    task.write_text(task.read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(extra) + "\n",
                    encoding="utf-8")


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def rendered_statement(repo: Path, context: Path) -> dict[str, str]:

    sys.path.insert(0, str(repo / "harness" / "runtime"))
    import infer

    with tempfile.TemporaryDirectory(prefix="default-rsi-statement-") as temporary:
        target = Path(temporary) / "task"
        saved = infer.TASK_CONTEXT
        infer.TASK_CONTEXT = context
        try:
            infer.prepare_agent_context(target)
        finally:
            infer.TASK_CONTEXT = saved
        return {p.name: p.read_text(encoding="utf-8") for p in sorted(target.glob("*.md"))}



def cell_score(record: dict, reward: dict | None, keys: list[str]) -> float:

    if record.get("agent_exit") != 0 or not record.get("delivered") or reward is None:
        return 0.0
    values = []
    for key in keys:
        reading = reward.get(key, "uncomputable")
        if reading in SKIPPED:
            continue
        if isinstance(reading, (int, float)) and not isinstance(reading, bool):
            if not 0.0 <= reading <= 1.0:
                raise EvaluationFailed(f"{key} = {reading} is outside 0..1")
            values.append(float(reading))
        else:
            values.append(0.0)
    if not values:
        raise BenchmarkInvalid(f"none of {keys} applies to this case")
    return round(100.0 * sum(values) / len(values), 2)



def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " …"


def trace_excerpt(run_dir: Path, limit: int) -> str:

    lines = []
    record_path = run_dir / "run.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        lines.append("run: " + json.dumps({key: record.get(key) for key in
                     ("agent_exit", "delivered", "agent_seconds", "steps", "tool_calls", "cost_usd")}))
    sessions = sorted((run_dir / "session").glob("**/session/*.jsonl"))
    for path in sessions:
        for raw in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "assistant":
                turn = event.get("turn")
                for block in event["message"].get("blocks", []):
                    if block.get("kind") == "tool_call":
                        try:
                            arguments = json.loads(block.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            arguments = {"raw": block.get("arguments")}
                        shown = arguments.get("cmd") or arguments.get("path") or arguments.get("reason") or arguments
                        lines.append(f"[{turn}] {block.get('name')}: {_clip(shown, 500)}")
                    elif block.get("content"):
                        lines.append(f"[{turn}] {block.get('kind')}: {_clip(block['content'], 300)}")
            elif kind == "tool":
                content = str(event["message"].get("content", ""))
                code = re.search(r"<exit_code>(-?\d+)</exit_code>", content)
                tail = re.sub(r"</?(shell_results|exit_code|stdout|stderr)>", " ", content)
                lines.append(f"    -> {'exit ' + code.group(1) if code else 'ok'}: {_clip(tail[-600:], 300)}")
            elif kind == "info":
                lines.append(f"[info] {_clip(event.get('text', ''), 400)}")
            elif kind and kind.startswith("summarization"):
                lines.append(f"[{kind}]")
    text = "\n".join(lines) if lines else "(no trace)"
    if len(text) > limit:
        head = limit // 3
        text = text[:head] + f"\n… {len(text) - limit} characters omitted …\n" + text[-(limit - head):]
    return text



class Bench:

    def __init__(self, config: dict, work: Path):
        paths, agent, bench = config["paths"], config["test_agent"], config["benchmark"]
        self.repo = Path(paths["benchmark_repo"]).resolve()
        self.cases_root = Path(paths["cases_root"]).resolve() if paths.get("cases_root") else None
        self.data_root = Path(paths["data_root"]).resolve() if paths.get("data_root") else None
        self.python = paths.get("python") or sys.executable
        self.runtime_ro = paths.get("runtime_ro", [])
        self.worker_isolation = paths.get("worker_isolation", "bubblewrap")
        self.template = self.repo / paths.get("runtime_template", ".local/runtime.template.toml")
        self.agent, self.model, self.effort = agent["agent"], agent["model"], agent["effort"]
        self.api_model = agent.get("api_model")
        self.max_turns = agent.get("max_turns")
        self.timeout = int(agent.get("timeout_sec", 14400))
        self.agent_section = agent
        endpoint = providers.credentials(agent, "gpt")
        self.base_url_env, self.api_key_env = endpoint.url_name(), endpoint.key_name()
        self.api_key = endpoint.api_key
        self.keys = list(bench["score_keys"])
        self.work = Path(work)
        self.max_workers = config.get("evaluation", {}).get("max_workers", 4)

    def worker_command(self, argv, *, readonly=(), writable=(), network=False):
        check()
        executable = Path(shutil.which(self.python) or self.python).absolute()
        roots = list(self.runtime_ro)
        if executable == Path(sys.executable).absolute():
            roots += [sys.prefix, sys.base_prefix]
        runtime = runtime_paths([executable.resolve(), *roots], private=[self.work])
        inputs = [self.cases_root] if self.cases_root else []
        return sandbox_command(argv, self.repo,
                               readonly=[self.repo, HERE, *runtime, *inputs, *readonly],
                               writable=writable, network=network)

    @locked_work
    def private_data(self, source: Path, cases: list[str]) -> Path:
        destination = safe_child(self.work, 'data')
        destination.mkdir(parents=True, exist_ok=True)
        origin = destination / '.source.json'
        identity = {'source': str(source.resolve())}
        if origin.exists() and json.loads(origin.read_text()) != identity:
            raise EvaluationFailed('Reference dataset changed for this experiment')
        atomic_text(origin, json.dumps(identity))
        for case in cases:
            src = safe_child(source, case)
            dst = safe_child(destination, case)
            stamp = destination / (hashlib.sha256(case.encode()).hexdigest() + '.ready')
            if dst.exists():
                if not stamp.exists():
                    raise EvaluationFailed(f'Incomplete private dataset copy: {dst}')
                continue
            if not src.is_dir():
                raise EvaluationFailed(f'Missing case data: {src}')
            if any(p.is_symlink() for p in src.rglob('*')):
                raise EvaluationFailed(f'Symlinks in reference case are not allowed: {src}')
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, symlinks=False)
            atomic_text(stamp, 'complete\n')
        return destination

    def runs_root(self, version: int) -> Path:
        return self.work / "runs" / f"v{version}"

    def cell(self, version: int, case: str, run: int) -> Cell:
        if type(version) is not int or version < 1 or type(run) is not int or run < 1:
            raise ValueError('Versions and run numbers must be positive integers')
        if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', case):
            raise ValueError('Case must be a safe kind/name identifier')
        for label in (self.agent, self.model, self.effort):
            if not re.fullmatch(r'[A-Za-z0-9_.:-]+', label) or label in ('.', '..'):
                raise ValueError('Agent/model/effort labels must be safe path components')
        system = f"{self.agent}-{self.model}-{self.effort}"
        return Cell(case, run, safe_child(self.work, f"runs/v{version}/{case}/{system}/{run}"))

    def context(self, version: int) -> Path:
        return self.work / "contexts" / f"v{version}"

    @locked_work
    def runtime_file(self, version: int, cases=None) -> Path:
        endpoint = providers.credentials(self.agent_section, "gpt")
        base_url, api_key = endpoint.base_url, endpoint.api_key
        if not base_url or not api_key:
            raise EvaluationFailed(f"set {self.base_url_env} and {self.api_key_env} for the Test Agent")
        text = self.template.read_text(encoding="utf-8")
        text = text.replace("@@BASE_URL@@", base_url)
        if self.api_model:
            text = re.sub(r'^(OPENAI_API_KEY = .*)$', lambda m: m.group(1) + f'\nFDCB_API_MODEL = "{self.api_model}"',
                          text, count=1, flags=re.M)
        if self.max_turns:
            text = re.sub(r"^(OPENAI_API_KEY = .*)$", lambda m: m.group(1) + f'\nFDCB_MAX_TURNS = "{int(self.max_turns)}"',
                          text, count=1, flags=re.M)
        text = re.sub(r"^\s*runs_root\s*=.*$", lambda _: 'runs_root = ' + json.dumps(str(self.runs_root(version))), text, flags=re.M)
        text = re.sub(r"^timeout_sec\s*=.*$", f"timeout_sec = {self.timeout}", text, flags=re.M)
        if self.cases_root:
            text = re.sub(r'^\s*cases_root\s*=.*$',
                          lambda _: 'cases_root = ' + json.dumps(str(self.cases_root)), text, flags=re.M)
        settings = tomllib.loads(text)
        if 'data_root' in settings:
            source = self.data_root or (self.repo / settings['data_root']).resolve()
            data = self.private_data(source, cases or [])
            text = re.sub(r'^\s*data_root\s*=.*$', lambda _: 'data_root = ' + json.dumps(str(data)), text, flags=re.M)
        verified = tomllib.loads(text)
        if verified.get('runs_root') != str(self.runs_root(version)):
            raise EvaluationFailed('Runtime must use the private experiment runs_root')
        if 'data_root' in verified and verified['data_root'] != str(self.work / 'data'):
            raise EvaluationFailed('Runtime must use the private experiment data_root')
        directory = self.work / "runtime"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"v{version}.toml"
        atomic_text(path, text, mode=0o600)
        return path

    @locked_work
    def prepare_context(self, state_dir: Path, version: int) -> Path:

        context = self.context(version)
        stamp = context.with_suffix(".sha256")
        fresh = Path(tempfile.mkdtemp(prefix="ctx-", dir=self.work))
        try:
            render_context(self.repo, state_dir, fresh / "task")
            digest = tree_hash(fresh / "task")
            if stamp.is_file() and stamp.read_text().strip() != digest:
                raise EvaluationFailed(f"version {version} already ran with a different Agent State")
            if context.exists():
                shutil.rmtree(context)
            context.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fresh / "task"), context)
            atomic_text(stamp, digest + "\n")
        finally:
            shutil.rmtree(fresh, ignore_errors=True)
        return context

    @staticmethod
    def validate_outputs(cells):
        for cell in cells:
            for path in cell.run_dir.rglob('*'):
                mode = path.lstat().st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    raise EvaluationFailed(f'Unsupported link or special file in cell outputs: {path}')

    @staticmethod
    def finished(cell: Cell) -> bool:
        path = safe_child(cell.run_dir, "run.json")
        return path.is_file() and "agent_exit" in json.loads(path.read_text(encoding="utf-8"))

    @locked_work
    def evaluate(self, state_dir: Path, version: int, cases: list[str], runs: int) -> dict[str, list[dict]]:

        if not cases or len(set(cases)) != len(cases) or type(runs) is not int or runs < 1:
            raise ValueError('Evaluation requires unique cases and positive runs')
        cells = [self.cell(version, case, run) for case in cases for run in range(1, runs + 1)]
        context = self.prepare_context(state_dir, version)
        runtime = self.runtime_file(version, cases)
        try:
            self.infer(cells, context, runtime, version)
            self.score(cells, runtime, version)
            self.validate_outputs(cells)
        finally:
            runtime.unlink(missing_ok=True)
        return {case: [self.result(cell) for cell in cells if cell.case == case] for case in cases}

    @locked_work
    def infer(self, cells: list[Cell], context: Path, runtime: Path, version: int) -> None:
        logs = self.work / 'logs' / f'v{version}'
        logs.mkdir(parents=True, exist_ok=True)
        def one(cell):
            token = hashlib.sha256(f'{cell.case}:{cell.run}'.encode()).hexdigest()[:20]
            receipt = logs / f'infer.{token}.json'
            old = json.loads(receipt.read_text()) if receipt.exists() else None
            if old and old.get('status') == 'failed':
                raise EvaluationFailed(f'Failed cell {cell.case}#{cell.run}; inspect {receipt}; no automatic retry')
            if self.finished(cell):
                return
            if old:
                raise EvaluationFailed(f'Interrupted cell {cell.case}#{cell.run}; inspect {receipt}; no automatic retry')
            scratch = self.work / 'tmp' / f'v{version}-{token}'
            scratch.mkdir(parents=True, exist_ok=True)
            command = [self.python, str(HERE / 'run_cell.py'), '--repo', str(self.repo),
                       '--runtime', str(runtime), '--context', str(context), '--case', cell.case,
                       '--agent', self.agent, '--model', self.model, '--effort', self.effort,
                       '--trial', str(cell.run)]
            cell.run_dir.parent.mkdir(parents=True, exist_ok=True)
            env = clean_env() | {'TMPDIR': str(scratch), 'PYTHONDONTWRITEBYTECODE': '1',
                                 'CODE2RSI_DYNAMIC_API_KEY': self.api_key}
            if self.worker_isolation == "container":
                env |= {'PATH': os.environ.get('PATH', env['PATH']), 'HOME': str(scratch),
                        'CODE2RSI_WORKER_ISOLATION': 'container'}
            else:
                command = self.worker_command(command, readonly=[context, runtime, self.work / 'data'],
                                              writable=[cell.run_dir.parent, scratch], network=True)
            atomic_text(receipt, json.dumps({'status': 'started', 'case': cell.case, 'run': cell.run}))
            try:
                code = run_process(command, self.repo, env, logs / f'infer.{token}.log', self.timeout)
                if code != 0 or not self.finished(cell):
                    raise EvaluationFailed(f'Inference exited {code} without a valid completed cell: {cell.case}')
            except BaseException:
                atomic_text(receipt, json.dumps({'status': 'failed', 'case': cell.case, 'run': cell.run}))
                raise
            atomic_text(receipt, json.dumps({'status': 'complete', 'case': cell.case, 'run': cell.run}))
        bounded_map(one, cells, self.max_workers)

    @locked_work
    def score(self, cells: list[Cell], runtime: Path, version: int) -> None:

        self.validate_outputs(cells)
        score_marker = self.work / 'jobs' / f'v{version}.scoring.json'
        if score_marker.exists():
            raise EvaluationFailed(f'Incomplete scoring: {score_marker}; inspect before reusing rewards')
        todo = [cell for cell in cells
                if (cell.run_dir / "workspace" / "world" / "render.mp4").is_file()
                and not (cell.run_dir / "results" / "reward.json").is_file()]
        if not todo:
            return
        data_root = self.repo / tomllib.loads(runtime.read_text(encoding="utf-8"))["data_root"]
        data_root = data_root.resolve()
        if data_root != (self.work / 'data').resolve():
            raise EvaluationFailed('Scorer data_root must be the private experiment data directory')
        with file_lock(data_root / '.rsi-score.lock'):
            self._score_locked(cells, todo, runtime, version, data_root)

    def _score_locked(self, cells, todo, runtime, version, data_root):
        jobs = self.work / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)

        def job_file(name: str, items: list[tuple[str, int]]) -> Path:
            path = jobs / f"v{version}.{name}.toml"
            atomic_text(path, "trials = 1\n" + "".join(
                f'[[job]]\ncase = "{case}"\nagent = "{self.agent}"\nmodel = "{self.model}"\n'
                f'effort = "{self.effort}"\ntrial = {trial}\n' for case, trial in items))
            return path

        marker = data_root / '.rsi-preparation.json'
        if marker.exists():
            raise EvaluationFailed(f'Unfinished private reference preparation: {marker}; inspect before resuming')
        unprepared = sorted({cell.case for cell in todo if not safe_child(data_root, cell.case + "/estimates").is_dir()})
        stages = []
        if unprepared:
            stages.append(("prepare", job_file("prepare", [(case, 1) for case in unprepared])))
        stages.append(("score", job_file("score", [(cell.case, cell.run) for cell in todo])))
        for stage, path in stages:
            log = self.work / "logs" / f"v{version}" / f"{stage}.log"
            if stage == 'score':
                atomic_text(self.work / 'jobs' / f'v{version}.scoring.json', json.dumps({'cells': [[c.case, c.run] for c in todo]}))
            if stage == 'prepare':
                atomic_text(marker, json.dumps({'work': str(self.work.resolve()), 'cases': unprepared}))
            command = [self.python, 'harness/runtime/score.py', '--jobs', str(path),
                       '--runtime', str(runtime), '--stage', stage]
            env = clean_env() | {'PYTHONDONTWRITEBYTECODE': '1'}
            if self.worker_isolation == "container":
                env |= {'PATH': os.environ.get('PATH', env['PATH']), 'HOME': str(self.work / 'tmp' / 'scorer-home'),
                        'CODE2RSI_WORKER_ISOLATION': 'container'}
                Path(env['HOME']).mkdir(parents=True, exist_ok=True)
            else:
                command = self.worker_command(command, readonly=[path, runtime],
                                              writable=[data_root, self.runs_root(version), *(cell.run_dir for cell in todo)])
            code = run_process(command, self.repo, env, log, self.timeout)
            if code != 0:
                raise EvaluationFailed(f'Scorer {stage} exited {code}; inspect {log}')
            if stage == 'prepare':
                if any(not (data_root / case / 'estimates').is_dir() for case in unprepared):
                    raise EvaluationFailed('Reference preparation did not complete; marker retained')
                marker.unlink()
        missing = [f"{cell.case}#{cell.run}" for cell in todo
                   if not (cell.run_dir / "results" / "reward.json").is_file()]
        if missing:
            raise EvaluationFailed(f"the scorer wrote no reward for {missing}")
        (self.work / "jobs" / f"v{version}.scoring.json").unlink()

    def result(self, cell: Cell) -> dict:
        self.validate_outputs([cell])
        record = json.loads((cell.run_dir / "run.json").read_text(encoding="utf-8"))
        ran = (record.get("agent"), record.get("model"), record.get("effort"))
        if ran != (self.agent, self.model, self.effort):
            raise EvaluationFailed(f"{cell.run_dir} ran {ran}, not the Reference runtime")
        reward_path = cell.run_dir / "results" / "reward.json"
        reward = json.loads(reward_path.read_text(encoding="utf-8")) if reward_path.is_file() else None
        seconds = record.get("agent_seconds")
        return {
            "score": cell_score(record, reward, self.keys),
            "cost": record.get("cost_usd"),
            "duration_ms": int(round(seconds * 1000)) if seconds is not None else 0,
            "session_id": str(cell.run_dir.relative_to(self.work)),
        }

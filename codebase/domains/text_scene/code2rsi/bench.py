from __future__ import annotations

import os
from pathlib import Path
import shutil

from common import ARTIFACTS, artifact_hash, digest, read_json, write_json
from evaluation import evaluate_static, evaluate_blender, validate_external
from configuration import public_input
from layout import data_directory, round_directory, method_context
from harness_client import local_process, HarnessOutputLimit
from prompts import CONSTRUCT
from framework.isolation import agent_evaluation
from framework.execution import bounded_map, locked_work, file_lock, safe_child


def context_text(state):
    return "\n\n".join(f"## Retained {name}\n{content}" for name, content in sorted(state.items()) if content)


class Bench:
    def __init__(self, config, work, harness, integrity=lambda: None, layout="rsi"):
        self.config, self.work, self.harness, self.integrity = config, work, harness, integrity
        self.layout = layout

    def score(self, case, workspace, directory):
        if self.config.get("evaluation", {}).get("mode", "static") == "static":
            return evaluate_static(case, workspace)
        if self.config["evaluation"].get("mode", "blender") == "blender":
            return evaluate_blender(case, workspace, directory, self.config["evaluation"])
        output = directory / "external-result.json"
        output.unlink(missing_ok=True)
        case_file = directory / "evaluation-case.json"
        write_json(case_file, case)
        argv = self.config["evaluation"]["command"] + ["--case", str(case_file),
                "--artifacts", str(workspace), "--output", str(output)]
        before = artifact_hash(workspace)
        local_process(argv, directory, os.environ.copy(), directory / "evaluator.log",
                      self.config["evaluation"].get("timeout_sec", 600))
        if before != artifact_hash(workspace):
            raise RuntimeError("trusted evaluator changed generated artifacts")
        if not output.is_file() or output.is_symlink() or output.stat().st_size > 1000000:
            raise RuntimeError("external evaluator produced no valid result file")
        return validate_external(read_json(output))

    def cell(self, case, state, version, repeat, scope):
        if type(version) is not int or version < 1 or type(repeat) is not int or repeat < 1:
            raise ValueError('Version and repeat must be positive integers')
        safe_child(self.work, scope)
        key = digest({'case': case['id'], 'version': version, 'repeat': repeat, 'scope': scope})
        with file_lock(self.work / '.cells' / (key + '.lock')):
            return self.program_optimization_loop(case, state, version, repeat, scope)

    def program_optimization_loop(self, case, state, version, repeat, scope):
        if self.layout == "single":
            base = self.work
        else:
            root = self.work if scope == "runs" else self.work / scope
            base = root / round_directory(version) / "step1" / data_directory(case)
        if self.config["optimization"]["runs"] > 1 or repeat > 1:
            base = base / f"repeat-{repeat}"
        if base != self.work:
            base = safe_child(self.work, base.relative_to(self.work).as_posix())
        base.mkdir(parents=True, exist_ok=True)
        write_json(base / "case.json", {"id": case["id"], "source_index": case.get("source_index"),
                                       "data_index": case.get("data_index"), "split": case.get("split"),
                                       "prompt": case["prompt"], "task_prompt": case["prompt"],
                                       **method_context(version)})
        previous = None
        rows = []
        for repair in range(self.config["optimization"]["repairs"] + 1):
            self.integrity()
            directory = base / f"attempt-{repair}"
            workspace = directory / "workspace"
            result_file = directory / "result.json"
            identity = digest({"case": case, "state": state, "version": version,
                               "repeat": repeat, "repair": repair})
            if result_file.exists():
                record = read_json(result_file)
                if record["identity"] != identity or record["artifact_hash"] != artifact_hash(workspace):
                    raise RuntimeError(f"cached cell changed: {directory}")
            else:
                workspace.mkdir(parents=True, exist_ok=True)
                if previous and not (directory / "call.json").exists():
                    for name in ARTIFACTS:
                        p = previous / "workspace" / name
                        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 200000:
                            shutil.copy2(p, workspace / name)
                write_json(workspace / "input.json", public_input(case))
                for name, content in state.items():
                    p = safe_child(workspace, name)
                    if p.is_symlink():
                        raise RuntimeError("symlink in agent guidance")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")
                prompt = CONSTRUCT + "\n\n" + context_text(state)
                if rows:
                    feedback = agent_evaluation(rows[-1]["evaluation"], self.config.get("evaluation", {}).get("mode", "static"))
                    write_json(workspace / "feedback.json", feedback)
                    prompt += "\nRepair the existing artifacts using feedback.json. Preserve checks that passed.\n"
                generation_issue = None
                seed = self.work / 'recovery_seeds' / case['id'] / 'scene.py'
                if version == 1 and scope == 'runs' and repair == 0 and seed.is_file():
                    metadata = read_json(seed.with_name('provenance.json'))
                    if metadata['case_digest'] != digest(case) or seed.is_symlink():
                        raise RuntimeError('Recovery seed does not match this training case')
                    shutil.copy2(seed, workspace / 'scene.py')
                    write_json(directory / 'recovery.json', metadata)
                else:
                    try:
                        self.harness.call(workspace, prompt, "constructor", directory)
                    except HarnessOutputLimit as exc:
                        generation_issue = str(exc)
                self.integrity()
                if read_json(workspace / "input.json") != public_input(case) or any(
                        (workspace / p).is_symlink() or (workspace / p).read_text() != content
                        for p, content in state.items()):
                    raise RuntimeError("agent modified frozen input or retained guidance")
                result = self.score(case, workspace, directory)
                if generation_issue:
                    result['generation_issue'] = generation_issue
                self.integrity()
                record = {"identity": identity, "artifact_hash": artifact_hash(workspace),
                          "evaluation": result, "directory": str(directory.relative_to(self.work))}
                write_json(result_file, record)
            rows.append(record)
            previous = directory
            if record["evaluation"].get("all_checks_pass", False):
                break
        final = rows[-1]
        source = self.work / final["directory"] / "workspace" / "scene.py"
        if source.is_file() and not source.is_symlink() and source.stat().st_size <= 200000:
            shutil.copy2(source, base / "scene.py")
        (base / "prompt.txt").write_text(case["prompt"], encoding="utf-8")
        write_json(base / "selection.json", {"selected_attempt": len(rows)-1, "version": version,
                                             "case_id": case["id"], "task_prompt": case["prompt"],
                                             **method_context(version), "evaluation": final["evaluation"],
                                             "attempt_directories": [x["directory"] for x in rows]})
        return {"score": final["evaluation"]["score"], "evaluation": final["evaluation"],
                "directory": final["directory"], "repairs_used": len(rows)-1}

    @locked_work
    def evaluate(self, cases, state, version, runs, scope="runs"):
        if not cases or len({c['id'] for c in cases}) != len(cases) or type(runs) is not int or runs < 1:
            raise ValueError('Evaluation needs unique cases and positive runs')
        if getattr(self, 'layout', 'rsi') == 'single' and (len(cases) != 1 or runs != 1):
            raise ValueError('Single layout cannot share its output across cells')
        names = [data_directory(case) for case in cases]
        if len(set(names)) != len(names):
            raise ValueError('Cases map to the same output directory')
        jobs = [(case, repeat) for case in cases for repeat in range(1, runs + 1)]
        workers = self.config.get('evaluation', {}).get('max_workers', 1)
        cells = bounded_map(lambda job: self.cell(job[0], state, version, job[1], scope), jobs, workers)
        results = []
        for index, case in enumerate(cases):
            rows = cells[index * runs:(index + 1) * runs]
            results.append({'id': case['id'], 'task_prompt': case.get('prompt'), 'task_type': case['task_type'], 'runs': rows,
                            'score': sum(x['score'] for x in rows) / len(rows)})
        completed = [cell['evaluation'].get('task_completed') for cell in cells]
        return {**method_context(version), 'version': version, 'score': sum(c['score'] for c in results) / len(results),
                'score_scope': ('construction_checks' if self.config.get('evaluation', {}).get('mode', 'blender')
                                in {'static', 'blender'} else 'external'),
                'task_completed': all(completed) if all(type(value) is bool for value in completed) else None,
                'runs_per_case': runs, 'cases': results}

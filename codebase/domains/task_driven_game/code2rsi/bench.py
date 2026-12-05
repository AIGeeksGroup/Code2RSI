from __future__ import annotations

import os
from pathlib import Path
import shutil

from common import ARTIFACTS, artifact_hash, digest, read_json, write_json
from evaluation import evaluate_static, validate_external
from configuration import public_input
from harness import local_process
from prompts import CONSTRUCT
from framework.isolation import agent_evaluation
from framework.execution import bounded_map, locked_work, file_lock, safe_child


def context_text(state):
    return "\n\n".join(f"## Retained {name}\n{content}" for name, content in sorted(state.items()) if content)


class Bench:
    def __init__(self, config, work, harness, integrity=lambda: None):
        self.config, self.work, self.harness, self.integrity = config, work, harness, integrity

    def score(self, case, workspace, directory):
        if self.config.get("evaluation", {}).get("mode", "static") == "static":
            return evaluate_static(case, workspace)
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
        case_key = digest(case)[:20]
        base = self.work / scope / f"v{version}" / case_key / f"run{repeat}"
        base = safe_child(self.work, base.relative_to(self.work).as_posix())
        previous = None
        rows = []
        for repair in range(self.config["optimization"]["repairs"] + 1):
            self.integrity()
            directory = base / f"repair{repair}"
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
                self.harness.call(workspace, prompt, "constructor", directory)
                self.integrity()
                if read_json(workspace / "input.json") != public_input(case) or any(
                        (workspace / p).is_symlink() or (workspace / p).read_text() != content
                        for p, content in state.items()):
                    raise RuntimeError("agent modified frozen input or retained guidance")
                result = self.score(case, workspace, directory)
                self.integrity()
                record = {"identity": identity, "artifact_hash": artifact_hash(workspace),
                          "evaluation": result, "directory": str(directory.relative_to(self.work))}
                write_json(result_file, record)
            rows.append(record)
            previous = directory
            if record["evaluation"].get("all_checks_pass", False):
                break
        final = rows[-1]
        return {"score": final["evaluation"]["score"], "evaluation": final["evaluation"],
                "directory": final["directory"], "repairs_used": len(rows)-1}

    @locked_work
    def evaluate(self, cases, state, version, runs, scope="runs"):
        if not cases or len({c['id'] for c in cases}) != len(cases) or type(runs) is not int or runs < 1:
            raise ValueError('Evaluation needs unique cases and positive runs')
        if getattr(self, 'layout', 'rsi') == 'single' and (len(cases) != 1 or runs != 1):
            raise ValueError('Single layout cannot share its output across cells')
        jobs = [(case, repeat) for case in cases for repeat in range(1, runs + 1)]
        workers = self.config.get('evaluation', {}).get('max_workers', 1)
        cells = bounded_map(lambda job: self.cell(job[0], state, version, job[1], scope), jobs, workers)
        results = []
        for index, case in enumerate(cases):
            rows = cells[index * runs:(index + 1) * runs]
            results.append({'id': case['id'], 'task_type': case['task_type'], 'runs': rows,
                            'score': sum(x['score'] for x in rows) / len(rows)})
        return {'version': version, 'score': sum(c['score'] for c in results) / len(results),
                'runs_per_case': runs, 'cases': results}

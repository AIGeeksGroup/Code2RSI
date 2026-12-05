from __future__ import annotations

import math
from pathlib import Path
import shutil
import sys
import tomllib

sys.path.append(str(Path(__file__).resolve().parents[3]))
from framework.utils import providers


def load_config(path: Path) -> dict:
    path = path.expanduser().resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    for section in ("paths", "test_agent", "benchmark", "optimization", "optimizer"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"missing [{section}] section")
    for section in ("test_agent", "optimizer"):
        config[section].setdefault("effort", "high")
        endpoint = providers.credentials(config[section], "gpt")
        config[section].setdefault("base_url_env", endpoint.url_name() or "")
        config[section].setdefault("api_key_env", endpoint.key_name())
    paths = config["paths"]
    for key in ("benchmark_repo", "work"):
        value = paths.get(key, "work" if key == "work" else "")
        if not value:
            raise ValueError(f"paths.{key} must not be empty")
        paths[key] = str((path.parent / Path(value).expanduser()).resolve())
    for key in ("cases_root", "data_root"):
        if paths.get(key):
            paths[key] = str((path.parent / Path(paths[key]).expanduser()).resolve())
    executable = paths.get("python")
    if not executable:
        paths["python"] = sys.executable
    elif "/" in executable or executable.startswith("~"):
        paths["python"] = str((path.parent / Path(executable).expanduser()).resolve())
    paths["runtime_ro"] = [str((path.parent / Path(p).expanduser()).resolve()) for p in paths.get("runtime_ro", [])]
    paths.setdefault("worker_isolation", "bubblewrap")
    if paths["worker_isolation"] not in ("bubblewrap", "container"):
        raise ValueError('paths.worker_isolation must be "bubblewrap" or "container"')
    cases = config["benchmark"].get("cases", [])
    if not isinstance(cases, list) or not cases or not all(isinstance(c, str) and c for c in cases):
        raise ValueError("benchmark.cases must be a nonempty list of case names")
    if len(cases) != len(set(cases)):
        raise ValueError("benchmark.cases contains duplicates")
    if not config["benchmark"].get("score_keys"):
        raise ValueError("benchmark.score_keys must not be empty")
    for key, minimum in (("runs", 1), ("rounds", 0), ("proposal_tries", 1)):
        value = config["optimization"].get(key, 3 if key == "proposal_tries" else None)
        if type(value) is not int or value < minimum:
            raise ValueError(f"optimization.{key} must be an integer >= {minimum}")
    target = config["optimization"].get("target")
    if not isinstance(target, (int, float)) or not math.isfinite(target) or not 0 <= target <= 100:
        raise ValueError("optimization.target must be between 0 and 100")
    if config.get("physics", {}).get("runner", "sif") not in ("sif", "host"):
        raise ValueError("physics.runner must be 'sif' or 'host'")
    physics = config.get("physics", {})
    physics["runtime_ro"] = [str((path.parent / Path(p).expanduser()).resolve())
                             for p in physics.get("runtime_ro", [])]
    workers = config.get('evaluation', {}).get('max_workers', 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('evaluation.max_workers must be an integer in [1,32]')
    return config


def dependency_errors(config: dict) -> list[str]:
    paths = config["paths"]
    repo = Path(paths["benchmark_repo"])
    required = ["harness/runtime/infer.py", "harness/runtime/common.py", "harness/runtime/score.py",
                "harness/runtime/cost.py", "harness/stirrup/runner.py", "harness/agent_context/TASK.md",
                "harness/agent_context/world-format.md", "harness/agent_context/render-settings.md"]
    errors = [f"missing benchmark file: {repo / name}" for name in required if not (repo / name).is_file()]
    template = repo / paths.get("runtime_template", ".local/runtime.template.toml")
    if not template.is_file():
        errors.append(f"missing runtime template: {template}")
    else:
        try:
            with template.open("rb") as stream:
                tomllib.load(stream)
        except (OSError, ValueError) as exc:
            errors.append(f"invalid runtime template: {exc}")
    if shutil.which(paths["python"]) is None:
        errors.append(f"Python executable unavailable: {paths['python']}")
    return errors

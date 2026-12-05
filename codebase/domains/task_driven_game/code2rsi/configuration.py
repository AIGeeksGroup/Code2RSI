from __future__ import annotations

import shutil
import math
import re
import tomllib
from pathlib import Path

from common import read_json

TASK_TYPES = {"navigate", "chop", "obtain", "smelt", "craft", "craft_use"}


def task_goal(case):
    kind, goal = case.get("task_type"), case.get("goal")
    if kind not in TASK_TYPES or not isinstance(goal, dict):
        raise ValueError("task_type and an explicit goal object are required")
    if kind == "navigate":
        radius = goal.get("arrival_radius")
        if type(radius) not in (int, float) or not math.isfinite(radius) or not 0 < radius <= 2:
            raise ValueError("goal.arrival_radius must be finite and in (0, 2]")
        return {"task_type": kind, "arrival_radius": radius}
    fields = ("item", "block") if kind == "chop" else ("item",)
    if any(not isinstance(goal.get(key), str) or not re.fullmatch(r"[a-z0-9_]+", goal[key]) for key in fields):
        raise ValueError("goal requires item IDs, and a block ID for chop")
    if type(goal.get("count")) is not int or goal["count"] < 1:
        raise ValueError("goal.count must be a positive integer")
    result = {"task_type": kind, "count": goal["count"], **{key: goal[key] for key in fields}}
    if kind == "craft_use":
        if goal.get("use") != "place":
            raise ValueError("craft_use currently supports only goal.use = place")
        result["use"] = goal["use"]
    return result


def load_config(path: Path) -> dict:
    path = path.resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    for key in ("work", "cases", "harness_repo", "profile_home", "harness_entry"):
        value = config["paths"].get(key, "")
        config["paths"][key] = str((path.parent / value).resolve()) if value else ""
    node = config["harness"].get("node", "node")
    config["harness"]["node"] = (str((path.parent / node).resolve()) if "/" in node
                                else shutil.which(node) or node)
    for section in ("harness", "evaluation"):
        options = config.setdefault(section, {})
        options["runtime_ro"] = [str((path.parent / Path(p).expanduser()).resolve())
                                 for p in options.get("runtime_ro", [])]
    for key in ("runs", "rounds", "proposal_tries", "max_harness_calls"):
        value = config["optimization"][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"optimization.{key} must be a positive integer")
    repairs = config["optimization"]["repairs"]
    if type(repairs) is not int or repairs < 0:
        raise ValueError("optimization.repairs must be a nonnegative integer")
    target = config["optimization"]["target"]
    if not isinstance(target, (float, int)) or not 0 <= target <= 100:
        raise ValueError("optimization.target must be in [0, 100]")
    if config["harness"]["timeout_sec"] <= 0:
        raise ValueError("harness.timeout_sec must be positive")
    mode = config.get("evaluation", {}).get("mode", "static")
    if mode not in {"static", "external"}:
        raise ValueError("evaluation.mode must be static or external")
    if mode == "external":
        command = config["evaluation"].get("command", [])
        if not command or not all(isinstance(x, str) and x for x in command):
            raise ValueError("external evaluation needs an explicit local command argv")
        config["evaluation"]["command"] = [str((path.parent / x).resolve())
                                                if x.startswith(".") else x for x in command]
    workers = config.get('evaluation', {}).get('max_workers', 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('evaluation.max_workers must be an integer in [1,32]')
    return config


def load_cases(path: Path) -> list[dict]:
    cases = read_json(path)
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty JSON list")
    seen = set()
    for case in cases:
        name = case.get("id")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("case ids must be nonempty and unique")
        seen.add(name)
        if case.get("task_type") not in TASK_TYPES or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"invalid task type or prompt in {name}")
        task_goal(case)
        case.setdefault("split", "train")
        if case["split"] not in {"train", "heldout"}:
            raise ValueError(f"invalid split for {name}")
        rubric = case.get("rubric", {})
        if not isinstance(rubric, dict) or not rubric.get("blocks"):
            raise ValueError(f"nonempty block requirements needed for {name}")
        for field in ("blocks", "items", "starting_inventory"):
            values = rubric.get(field, {})
            if not isinstance(values, dict) or any(type(n) is not int or n <= 0
                                                  for n in values.values()):
                raise ValueError(f"{name}: {field} must contain positive integer quantities")
        if case["task_type"] == "navigate" and not rubric.get("target_blocks"):
            raise ValueError(f"{name}: ordered target_blocks required")
    return cases


def harness_entry(config: dict) -> Path:
    return Path(config["paths"].get("harness_entry") or Path(config["paths"]["harness_repo"]) / "apps/cli/lib/bin.js")


def dependency_errors(config: dict) -> list[str]:
    errors = []
    repo = config["paths"]["harness_repo"]
    entry = harness_entry(config)
    if not repo or not entry.is_file():
        errors.append(f"built DeepSeek Harness CLI missing: {entry}")
    node = config["harness"]["node"]
    if not shutil.which(node):
        errors.append(f"Node executable missing: {node}")
    home = config["paths"]["profile_home"]
    if not home or not (Path(home) / "profiles").is_dir():
        errors.append("paths.profile_home must contain preconfigured DSH profiles/")
    if not config["harness"].get("model"):
        errors.append("harness.model must identify the model selected in the DSH profile")
    return errors


def public_input(case):
    fields = ("blocks", "items", "starting_inventory", "forbidden_initial_items",
              "target_blocks", "target_min_distance")
    return {"id": case["id"], "prompt": case["prompt"], "task_type": case["task_type"],
            "goal": task_goal(case),
            "rubric": {key: case["rubric"][key] for key in fields if key in case["rubric"]}}

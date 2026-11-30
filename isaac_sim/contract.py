"""Simulator-independent inputs for the Isaac Sim physical harness."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT / "tasks" / "atomic"


@dataclass(frozen=True)
class Case:
    task: str
    task_source: str
    trace_path: Path
    trace_sha256: str
    trace: dict[str, Any]

    @property
    def fps(self) -> float:
        return float(self.trace["fps"])

    @property
    def states(self) -> list[dict[str, Any]]:
        return self.trace["states"]


def task_ids(source: str = "fold_cloth_atomic") -> tuple[str, ...]:
    """Read a named task registry instead of hard-coding benchmark task IDs."""
    if not source or not all(character.isalnum() or character == "_" for character in source):
        raise ValueError("task source must be an alphanumeric registry name")
    registry = json.loads((TASKS_DIR / f"{source}.json").read_text(encoding="utf-8"))
    return tuple(str(task["id"]) for task in registry["atomic_tasks"])


def source_to_stage(point: list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
    """Map the authored X/Y-up/Z frame to a Z-up Isaac Sim stage, in metres."""
    if len(point) != 3:
        raise ValueError("a position must contain exactly three numbers")
    result = float(point[0]), float(point[2]), float(point[1])
    if not all(math.isfinite(v) for v in result):
        raise ValueError("non-finite position")
    return result


def load_case(task: str, trace_path: Path, *, task_source: str = "fold_cloth_atomic") -> Case:
    """Validate a saved action trace before a costly simulation starts."""
    valid_tasks = task_ids(task_source)
    if task not in valid_tasks:
        raise ValueError(f"unknown task {task!r}; expected one of {valid_tasks}")
    data = trace_path.read_bytes()
    trace = json.loads(data)
    if trace.get("units") != "m" or trace.get("up_axis") != "Y":
        raise ValueError("trace must use metres and the authored Y-up frame")
    fps = trace.get("fps")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("trace needs a positive fps")
    states = trace.get("states")
    if not isinstance(states, list) or not states:
        raise ValueError("trace needs at least one state")
    if not isinstance(trace.get("set"), dict):
        raise ValueError("trace needs a set object")
    for index, state in enumerate(states):
        if state.get("frame") != index:
            raise ValueError(f"frame {index} is missing or out of order")
        for side in ("left", "right"):
            arm = state.get("arms", {}).get(side, {})
            source_to_stage(arm.get("wrist", ()))
            if "grip" not in arm:
                raise ValueError(f"frame {index} has no {side} grip")
            grip = float(arm["grip"])
            if not math.isfinite(grip) or not 0 <= grip <= 1:
                raise ValueError(f"frame {index} has invalid {side} grip")
        garment = state.get("garment", {})
        source_to_stage(garment.get("center", ()))
        if not isinstance(garment.get("fold"), dict):
            raise ValueError(f"frame {index} has no garment fold controls")
    return Case(task, task_source, trace_path.resolve(), hashlib.sha256(data).hexdigest(), trace)


def cases_for_method(
    method: str,
    results_root: Path = ROOT / "physical_results",
    *,
    task_source: str = "fold_cloth_atomic",
) -> list[Case]:
    """Find every defined atomic task for one frozen set of model outputs."""
    cases = []
    for task in task_ids(task_source):
        trace_path = results_root / method / task / "trace.json"
        cases.append(load_case(task, trace_path, task_source=task_source))
    return cases

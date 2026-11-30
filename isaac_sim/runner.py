"""Task-agnostic replay and result recording for an Isaac Sim backend."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Protocol

from .contract import Case


class ReplayBackend(Protocol):
    """Simulation operations used by every saved atomic task."""

    def reset(self, scene: dict[str, Any], initial_state: dict[str, Any], fps: float) -> None: ...

    def step(self, command: dict[str, Any]) -> dict[str, Any]: ...

    def close(self) -> None: ...

    def start_video(self, output: Path, initial_state: dict[str, Any], fps: float) -> None: ...

    def capture_video(self, state: dict[str, Any]) -> None: ...

    def finish_video(self) -> None: ...


def replay(case: Case, backend: ReplayBackend, output: Path, *, record_video: bool = False) -> Path:
    """Replay authored commands without assuming any task-specific motion."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "isaac_trajectory.json"
    if path.exists():
        backend.close()
        raise FileExistsError(f"use a fresh result directory; existing trajectory: {path}")
    frames: list[dict[str, Any]] = []
    try:
        backend.reset(case.trace["set"], case.states[0], case.fps)
        if record_video:
            backend.start_video(output, case.states[0], case.fps)
        for authored in case.states:
            observed = backend.step(authored)
            if not isinstance(observed, dict):
                raise TypeError("backend.step must return a JSON-ready observation")
            frames.append({
                "frame": authored["frame"],
                "motion_state": authored,
                "observed": observed,
            })
            if record_video:
                backend.capture_video(authored)
        if record_video:
            backend.finish_video()
        payload = {
            "schema": "agenticwm-isaac-sim-replay-v2",
            "backend": "isaac_sim",
            "units": "m",
            "observed_up_axis": "Z",
            "task_success": None,
            "experiment_notes": list(getattr(backend, "experiment_notes", ())),
            "task": case.task,
            "task_source": case.task_source,
            "source_trace": str(case.trace_path),
            "source_sha256": case.trace_sha256,
            "execution_adjustment": case.trace.get("execution_adjustment"),
            "execution_config": frames[0]["observed"].get("execution_config") if frames else None,
            "fps": case.fps,
            "video": {"path": "isaac_replay.mp4", "opening_still_seconds": .5,
                      "closing_still_seconds": 1.0} if record_video else None,
            "frames": frames,
        }
        # Kit close can terminate the interpreter; commit the result first.
        pending = output / "isaac_trajectory.json.tmp"
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)
    except Exception as exc:
        # Kit shutdown may terminate Python before an exception reaches main.
        # Persist and print the original failure before entering close().
        details = traceback.format_exc()
        (output / "failure.json").write_text(json.dumps({
            "task": case.task,
            "completed_frames": len(frames),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": details,
        }, indent=2) + "\n", encoding="utf-8")
        print(details, file=sys.stderr, flush=True)
        raise
    finally:
        backend.close()
    return path

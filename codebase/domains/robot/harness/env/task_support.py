from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


OUTPUT_ROOT = Path(os.environ.get(
    "PYBULLET_ROBOT_OUT",
    str(Path(__file__).resolve().parents[4] / "outputs/robot")))


def parser_for(task_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Run the {task_name} PyBullet task")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "baseline" / task_name)
    parser.add_argument("--gui", action="store_true", help="also open the PyBullet GUI")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    return parser


def save_result(output_dir: Path, result: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "result.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def distance_xy(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return ((left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2) ** 0.5

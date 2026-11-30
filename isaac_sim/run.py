"""Execute one saved trace with the Isaac Sim backend."""

from __future__ import annotations

import argparse
from pathlib import Path

from .backend import IsaacSimBackend
from .contract import load_case
from .runner import replay


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-source", default="fold_cloth_atomic")
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--substeps", type=int, default=16)
    parser.add_argument("--grasp-policy", choices=("legacy", "finite_patch"), default="finite_patch")
    parser.add_argument("--max-edge-ratio", type=float, default=1.3,
                        help="Abort excessive extension; 0 disables this diagnostic guard")
    parser.add_argument("--no-video", action="store_true", help="physics debugging only; skip rendering")
    args = parser.parse_args(argv)
    case = load_case(args.task, args.trace, task_source=args.task_source)
    if any((args.out / name).exists() for name in ("isaac_trajectory.json", "isaac_replay.mp4")):
        parser.error("use a fresh --out directory; trajectory already exists")
    backend = IsaacSimBackend(headless=not args.gui, substeps=args.substeps,
                              grasp_policy=args.grasp_policy, max_edge_ratio=args.max_edge_ratio)
    print(replay(case, backend, args.out, record_video=not args.no_video))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

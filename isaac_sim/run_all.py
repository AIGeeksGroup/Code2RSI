"""Replay every task in an atomic task registry with Isaac Sim."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from .contract import cases_for_method


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, help="subdirectory in physical_results")
    parser.add_argument("--task-source", default="fold_cloth_atomic")
    parser.add_argument("--results-root", type=Path, default=Path("physical_results"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--substeps", type=int, default=16)
    parser.add_argument("--grasp-policy", choices=("legacy", "finite_patch"), default="finite_patch")
    parser.add_argument("--max-edge-ratio", type=float, default=1.3)
    parser.add_argument("--no-video", action="store_true", help="physics debugging only; skip rendering")
    args = parser.parse_args(argv)
    cases = cases_for_method(
        args.method,
        results_root=args.results_root,
        task_source=args.task_source,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if any((args.out / case.task / name).exists() for name in ("isaac_trajectory.json", "isaac_replay.mp4")):
            parser.error("use a fresh --out directory; a trajectory already exists")
    for case in cases:
        output = (args.out / case.task).resolve()
        output.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "isaac_sim.run", "--task", case.task,
               "--task-source", case.task_source, "--trace", str(case.trace_path),
               "--out", str(output), "--substeps", str(args.substeps),
               "--grasp-policy", args.grasp_policy, "--max-edge-ratio", str(args.max_edge_ratio)]
        if args.gui:
            cmd.append("--gui")
        if args.no_video:
            cmd.append("--no-video")
        with (output / "run.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (output / "isaac_trajectory.json").is_file():
            raise RuntimeError(f"Isaac process exited without a trajectory: {output}")
        artifact = output / ("isaac_trajectory.json" if args.no_video else "isaac_replay.mp4")
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError(f"Isaac process exited without the requested output: {artifact}")
        print(artifact, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

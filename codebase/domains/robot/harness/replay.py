#!/usr/bin/env python3
"""Re-execute recorded generated.py policies in the ported runtime. No model calls.

    python replay.py --source /path/to/run --out /path/to/replay

For every task directory in --source that has generated.py and task.json, copy
both into <out>/<task>/, run the policy with env/ on PYTHONPATH, and compare
`success` with the recorded result.json. Exit 0 when every task matches.
The source directory is read-only.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    env = dict(os.environ, PYTHONPATH=str(HERE / "env"))
    rows = []
    for task_dir in sorted(p for p in args.source.iterdir() if (p / "generated.py").is_file() and (p / "task.json").is_file()):
        name = task_dir.name
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(task_dir / "generated.py", out / "generated.py")
        shutil.copy2(task_dir / "task.json", out / "task.json")
        recorded = json.loads((task_dir / "result.json").read_text()).get("success")
        with (out / "run.log").open("w") as log:
            proc = subprocess.run([sys.executable, str(out / "generated.py"), "--output-dir", str(out),
                                   "--width", str(args.width), "--height", str(args.height)],
                                  cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
        result = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
        video = out / f"{name}.mp4"
        rows.append(dict(task=name, recorded_success=recorded, replay_success=result.get("success"),
                         exit_code=proc.returncode, frames=result.get("frames"),
                         video_bytes=video.stat().st_size if video.exists() else 0,
                         error=bool(result.get("error"))))
        print(json.dumps(rows[-1]), flush=True)
    (args.out / "replay_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    mismatches = [r for r in rows if r["recorded_success"] != r["replay_success"] or r["video_bytes"] == 0]
    print(f"replayed {len(rows)} tasks, {len(mismatches)} mismatch(es)")
    return 1 if mismatches or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())

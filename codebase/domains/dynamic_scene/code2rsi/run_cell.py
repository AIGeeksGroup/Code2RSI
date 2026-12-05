#!/usr/bin/env python3
"""Run one 4DCodeBench inference job with a rendered `/task` directory.

    python run_cell.py --repo R --runtime T.toml --context DIR --case kind/case \
        --agent stirrup --model M --effort E --trial N [--dry-run]

Calls 4DCodeBench's own `infer.one_infer` with `infer.TASK_CONTEXT` pointed at `--context`
(the benchmark's agent_context plus the Agent State), so the benchmark code is used unchanged.
Exits 0 when the agent ran and its run.json was written.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("repo", "runtime", "context", "case", "agent", "model", "effort"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if (os.environ.get("CODE2RSI_WORKER_ISOLATION") != "container"
            and not (os.statvfs(Path(args.repo).resolve()).f_flag & os.ST_RDONLY)):
        parser.error('run_cell is an isolated internal worker; use workflow.py with a private work directory')
    sys.path.insert(0, str(Path(args.repo).resolve() / "harness" / "runtime"))
    import infer
    from common import read_toml

    infer.TASK_CONTEXT = Path(args.context).resolve()
    job = {"case": args.case, "agent": args.agent, "model": args.model,
           "effort": args.effort, "trial": args.trial}
    runtime = read_toml(Path(args.runtime))
    if os.environ.get("CODE2RSI_DYNAMIC_API_KEY"):
        runtime["OPENAI_API_KEY"] = os.environ["CODE2RSI_DYNAMIC_API_KEY"]
    record = infer.one_infer(job, runtime, args.dry_run)
    return 0 if args.dry_run or "agent_exit" in record else 1


if __name__ == "__main__":
    raise SystemExit(main())

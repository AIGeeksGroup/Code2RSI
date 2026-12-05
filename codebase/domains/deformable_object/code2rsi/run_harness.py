#!/usr/bin/env python3
"""Run the unchanged verifier-guided program_optimization_loop with one immutable retained-state snapshot."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARNESS = ROOT / "verifier"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HARNESS))

from rsi_common import guidance, load_state
from common.results import summarize


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("nonrigid",))
    parser.add_argument("--agent-state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rsi-round", type=int, required=True)
    parser.add_argument("--harness-rounds", type=int, required=True)
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("harness_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.harness_args and args.harness_args[0] == "--":
        args.harness_args = args.harness_args[1:]
    if not args.allow_model_calls:
        parser.error("external model calls are disabled; pass --allow-model-calls")
    if args.rsi_round < 0 or args.harness_rounds < 1 or not args.harness_args:
        parser.error("invalid RSI/harness round or missing reconstruction case arguments")
    return args


def _invoke(args, extra):
    retained = guidance(load_state(args.agent_state))
    addition = ("\n\n# Retained RSI guidance\n" + retained + "\n") if retained else ""
    native = [*extra, "--out", str(args.out), "--model", args.model,
              "--rounds", str(args.harness_rounds), "--run-id", args.run_id,
              "--rsi-round", str(args.rsi_round)]
    from demo_pybullet import run_demo as module
    module.CODING_PROMPT += addition
    return module.main(native)


def main(argv=None):
    args = parse(argv)
    args.out = args.out.expanduser().resolve()
    code, error = 1, None
    try:
        code = _invoke(args, args.harness_args)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        error = {"type": "SystemExit", "message": str(exc)}
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if not isinstance(exc, Exception):
            raise
    finally:
        if args.out.is_dir():
            snapshot = args.out / "retained_state"
            if not snapshot.exists():
                shutil.copytree(args.agent_state, snapshot, symlinks=False)
            summarize(args.out, harness="harness-rsi", mode=args.mode, model=args.model,
                      task=args.task_id, run_id=args.run_id, rsi_round=args.rsi_round,
                      exit_code=code, selection="verifier_best_with_retained_state",
                      error=error)
    return int(code != 0)


if __name__ == "__main__":
    raise SystemExit(main())

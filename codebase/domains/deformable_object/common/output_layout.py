from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import uuid4

ALLOCATIONS = []

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "outputs/deformable_object"


def component(value):
    value = str(value)
    if not value or value in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.+\-]+", value):
        raise ValueError(f"Invalid output path component: {value!r}")
    return value


def new_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:12]


def rsi_directory(root, model, method, run_id, rsi_round):
    if not isinstance(rsi_round, int) or isinstance(rsi_round, bool) or rsi_round < 0:
        raise ValueError("--rsi-round must be a nonnegative integer (0 is baseline)")
    return (Path(root).expanduser().absolute() / component(model) / component(method)
            / component(run_id) / f"rsi_{rsi_round:04d}")


def add_output_options(parser):
    parser.add_argument("--run-id", help="shared experiment ID across tasks and RSI rounds; default unique UTC ID")
    parser.add_argument("--rsi-round", type=int, default=0,
                        help="outer RSI iteration; 0 is the standalone harness/baseline")


def native_stamp(path):
    result = []
    for name in ('run_info.json', 'log.json', 'best.json'):
        item = Path(path) / name
        result.append((item.stat().st_mtime_ns, item.stat().st_size) if item.is_file() else None)
    return tuple(result)


def output_directory(args, model, method, task):
    if args.overwrite:
        raise ValueError("--overwrite is disabled: preserve all rounds; start a new attempt instead")
    if args.rsi_round < 0:
        raise ValueError("--rsi-round must be nonnegative")
    if getattr(args, "resume", False) and not args.out:
        raise ValueError("--resume requires --out pointing to the existing attempt")
    if args.out:
        path = Path(args.out).expanduser().absolute()
        run_id = args.run_id
    else:
        run_id = args.run_id or new_id()
        parent = rsi_directory(args.output_root, model, "verifier", run_id, args.rsi_round)
        path = parent / component(task) / ("attempt_" + new_id())
    ALLOCATIONS.append(dict(out=path, model=None if getattr(args, "no_llm", False) else getattr(args, "model", model),
                            task=task, run_id=run_id, rsi_round=args.rsi_round,
                            _before=native_stamp(path)))
    return path

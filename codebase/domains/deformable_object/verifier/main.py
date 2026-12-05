#!/usr/bin/env python3
"""Launch the retained Code2RSI PyBullet harness in a fresh process per task."""
import argparse
import importlib.util
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.output_layout import ALLOCATIONS, native_stamp
from common.results import summarize

MODES = {
    "nonrigid": "demo_pybullet.run_demo",
}
COMMON = ("numpy", "PIL", "imageio", "imageio_ffmpeg", "openai", "pybullet", "pybullet_data")


def missing_dependencies(mode):
    return [name for name in COMMON if importlib.util.find_spec(name) is None]


def integrity_errors():
    errors = []
    for path in sorted(HERE.rglob("*.py")):
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(HERE)}: {exc}")
    for name in ("requirements.txt", "../common/output_layout.py", "../common/results.py"):
        if not (HERE / name).is_file():
            errors.append(f"missing {name}")
    return errors


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in MODES:
        mode, arguments = argv[0], argv[1:]
        missing = missing_dependencies(mode)
        if missing:
            print(f"Missing dependencies for {mode}: {', '.join(missing)}. See verifier/requirements.txt.", file=sys.stderr)
            return 1
        sys.path.insert(0, str(HERE))
        sys.argv = [MODES[mode], *arguments]
        first = len(ALLOCATIONS)
        exit_code = 0
        try:
            runpy.run_module(MODES[mode], run_name="__main__")
        except SystemExit as exc:
            exit_code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
            raise
        except BaseException:
            exit_code = 1
            raise
        finally:
            for allocation in ALLOCATIONS[first:]:
                record = dict(allocation)
                previous = record.pop("_before", None)
                if previous is not None and previous == native_stamp(record["out"]):
                    continue
                summarize(**record, harness="verifier", mode=mode, exit_code=exit_code)
        return exit_code
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Run: main.py nonrigid [original Code2RSI options]. "
        "Use --no-llm to replay saved code without model requests."))
    parser.add_argument("command", choices=("check", *MODES))
    args = parser.parse_args(argv)
    if args.command == "check":
        integrity = integrity_errors()
        errors = list(integrity)
        for mode in MODES:
            missing = missing_dependencies(mode)
            print(f"{mode}: " + ("missing " + ", ".join(missing) if missing else "dependencies found"))
            if missing:
                errors.append(f"{mode}: dependencies missing")
        for error in errors:
            print(error, file=sys.stderr)
        print("Integrity: " + ("FAIL" if integrity else "PASS"))
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

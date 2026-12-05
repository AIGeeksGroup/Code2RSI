from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework import isolation
from framework import execution
from framework.execution import atomic_text

ARTIFACTS = ("scene.py",)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def tree_hash(root: Path) -> str:
    records = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink is not permitted in frozen configuration: {path}")
        if path.is_file():
            records[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest(records)


def artifact_hash(root: Path) -> str:
    records = {}
    for name in ARTIFACTS:
        path = root / name
        if path.is_file() and not path.is_symlink():
            size = path.stat().st_size
            records[name] = (hashlib.sha256(path.read_bytes()).hexdigest() if size <= 200000
                             else {"invalid_oversize": size})
        else:
            records[name] = None
    return digest(records)


def source_hash(*, include_downstream=True) -> str:
    root = Path(__file__).resolve().parent.parent
    files = list(root.glob("*.py"))
    shared = root.parents[1] / "framework"
    files.extend(shared.glob("*.py"))
    files.extend((shared / "backends").glob("*.py"))
    if include_downstream:
        files.extend((shared / "generators").glob("*.py"))
    folders = ["code2rsi"]
    for folder in folders:
        files.extend((root / folder).glob("*.py"))
    return digest({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*sorted(files), Path(isolation.__file__), Path(execution.__file__)]})

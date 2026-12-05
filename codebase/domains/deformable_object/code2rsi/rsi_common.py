from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re


STATE_LIMIT = 100_000


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def allowed_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        return False
    return (value == "AGENTS.md"
            or bool(re.fullmatch(r"skills/[a-z0-9_-]+/SKILL\.md", value))
            or bool(re.fullmatch(r"harness/[a-z0-9_-]+\.md", value)))


def validate_state(files):
    if not isinstance(files, dict) or "AGENTS.md" not in files:
        raise ValueError("retained state must contain AGENTS.md")
    for name, content in files.items():
        if not allowed_path(name) or not isinstance(content, str):
            raise ValueError(f"invalid retained state file: {name!r}")
        if name.endswith("SKILL.md") and content and not (
                content.startswith("---\n")
                and re.search(r"^name:\s*\S", content, re.M)
                and re.search(r"^description:\s*\S", content, re.M)):
            raise ValueError(f"skill needs name and description frontmatter: {name}")
    if sum(len(value.encode()) for value in files.values()) > STATE_LIMIT:
        raise ValueError("retained state exceeds 100k bytes")
    return files


def load_state(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("agent state must be a directory")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("retained state must not contain symlinks")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if name == "state.json":
                continue
            if not allowed_path(name):
                raise ValueError(f"unexpected retained state file: {name}")
            files[name] = path.read_text(encoding="utf-8")
    return validate_state(files)


def guidance(files):
    validate_state(files)
    sections = [
        "Retained RSI guidance follows. It is reusable procedure learned only from "
        "training cases. Apply it when compatible with the current evidence and the "
        "fixed execution and verifier contract; the task inputs and physical observations take "
        "precedence. Do not mention this guidance in the answer."
    ]
    for name, content in sorted(files.items()):
        if content.strip():
            sections.append(f"## {name}\n{content.strip()}")
    return "\n\n".join(sections) if len(sections) > 1 else ""


def export_state(root, files, version):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    validate_state(files)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    write_json(root / "state.json", {"version": version, "digest": digest(files), "files": files})


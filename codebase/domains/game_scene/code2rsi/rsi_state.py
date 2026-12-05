from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

import yaml
def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None



class State:

    def __init__(self, work: Path):
        self.root = work / "agent_state"
        self.snapshots = work / "snapshots"

    def version(self) -> int:
        config = yaml.safe_load((self.root / "system_config.yaml").read_text(encoding="utf-8")) or {}
        return int(config.get("version", 1))

    def set_version(self, version: int) -> None:
        (self.root / "system_config.yaml").write_text(yaml.safe_dump({"version": version}), encoding="utf-8")

    def files(self) -> dict[str, str]:

        found = {}
        for path in sorted(self.root.rglob("*")):
            relative = path.relative_to(self.root).as_posix()
            if path.is_file() and (relative == "AGENTS.md" or relative.startswith("skills/")):
                found[relative] = path.read_text(encoding="utf-8", errors="replace")
        return found

    def init(self) -> None:
        if self.root.exists():
            raise SystemExit(f"{self.root} exists already")
        (self.root / "skills").mkdir(parents=True)
        (self.root / "AGENTS.md").write_text("", encoding="utf-8")
        self.set_version(1)

    def snapshot(self, version: int) -> Path:

        path = self.snapshots / f"v{version}.tar.gz"
        if path.is_file():
            return path
        if self.version() != version:
            raise SystemExit(f"cannot snapshot v{version}: the State is at v{self.version()}")
        self.snapshots.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with tarfile.open(partial, "w:gz") as archive:
            archive.add(self.root, arcname="agent_state")
        with tarfile.open(partial) as archive:
            archive.getmembers()
        partial.rename(path)
        return path

    def extract(self, version: int, target: Path) -> Path:
        with tarfile.open(self.snapshots / f"v{version}.tar.gz") as archive:
            archive.extractall(target, filter="data")
        return target / "agent_state"

    def restore(self, version: int) -> None:

        with tempfile.TemporaryDirectory(dir=self.root.parent) as temporary:
            restored = self.extract(version, Path(temporary))
            shutil.rmtree(self.root)
            shutil.move(str(restored), self.root)
        if self.version() != version:
            raise SystemExit(f"restoring v{version} failed")

    def apply(self, proposal: dict, version: int) -> None:
        for item in proposal["files"]:
            path = self.root / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item["content"], encoding="utf-8")
        for relative in proposal["delete"]:
            (self.root / relative).unlink()
        for directory in sorted((self.root / "skills").glob("**/"), reverse=True):
            if directory != self.root / "skills" and not any(directory.iterdir()):
                directory.rmdir()
        self.set_version(version)



class Scoreboard:

    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> list[dict]:
        return (yaml.safe_load(self.path.read_text(encoding="utf-8")) or []) if self.path.is_file() else []

    def reference(self) -> dict | None:
        entries = self.entries()
        return entries[-1] if entries else None

    def append(self, entry: dict) -> None:
        entries = self.entries() + [entry]
        partial = self.path.with_suffix(".partial")
        partial.write_text(yaml.safe_dump(entries, sort_keys=False, allow_unicode=True), encoding="utf-8")
        partial.rename(self.path)
        stored = self.reference()
        if (stored["agent_id"], stored["version"], stored["score"]) != (
                entry["agent_id"], entry["version"], entry["score"]):
            raise SystemExit("the appended Evaluation does not read back")


def evaluation_entry(config: dict, version: int, results: dict[str, list[dict]],
                     title: str, summary: str) -> dict:

    def averages(rows: list[dict]) -> tuple[float, float | None, int]:
        costs = [row["cost"] for row in rows if row["cost"] is not None]
        return (round(mean([row["score"] for row in rows]), 2),
                round(mean(costs), 6) if costs else None,
                int(round(mean([row["duration_ms"] for row in rows]))))

    cases = []
    for case, runs in results.items():
        score, cost, duration = averages(runs)
        cases.append({"case": case, "score": score, "cost": cost, "duration_ms": duration,
                      "runs": [{key: run[key] for key in ("score", "cost", "duration_ms", "session_id")}
                               for run in runs]})
    score, cost, duration = averages(cases)
    agent = config["test_agent"]
    return {"time": now(), "agent_id": agent["agent"], "version": version,
            "provider": agent.get("provider", "openai-compatible"), "model_id": agent["model"],
            "thinking_level": agent["effort"], "summary_title": title, "summary": summary,
            "score": score, "cost": cost, "duration_ms": duration, "cases": cases}

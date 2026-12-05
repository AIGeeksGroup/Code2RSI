from __future__ import annotations

from pathlib import Path, PurePosixPath
import re

from common import read_json, write_json
from prompts import OPTIMIZE
from framework.isolation import public_evidence
from framework.rsi import optimizer_prompt


def allowed_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or str(p) != value:
        return False
    return (value == "AGENTS.md" or
            bool(re.fullmatch(r"skills/[a-z0-9_-]+/SKILL\.md", value)) or
            bool(re.fullmatch(r"harness/[a-z0-9_-]+\.md", value)))


def apply_proposal(proposal, reference, case_ids, case_texts=()):
    if not isinstance(proposal, dict):
        raise ValueError("proposal must be an object")
    for key in ("diagnosis", "hypothesis", "predicted_behavior_change", "summary_title", "summary"):
        if not isinstance(proposal.get(key), str) or not proposal[key].strip():
            raise ValueError(f"missing nonempty {key}")
    changes, deletions = proposal.get("files"), proposal.get("delete", [])
    if not isinstance(changes, list) or not isinstance(deletions, list):
        raise ValueError("files and delete must be lists")
    result, seen = dict(reference), set()
    for item in changes:
        if not isinstance(item, dict) or not allowed_path(item.get("path")) or not isinstance(item.get("content"), str):
            raise ValueError("invalid retained file")
        path, content = item["path"], item["content"]
        if path in seen:
            raise ValueError("duplicate changed file")
        seen.add(path)
        if path.endswith("SKILL.md") and not (content.startswith("---\n") and
                re.search(r"^name:\s*\S", content, re.M) and re.search(r"^description:\s*\S", content, re.M)):
            raise ValueError("skills need name and description frontmatter")
        result[path] = content
    if len(deletions) != len(set(str(x) for x in deletions)):
        raise ValueError("duplicate deleted file")
    for path in deletions:
        if not allowed_path(path) or path not in reference or path in seen or path == "AGENTS.md":
            raise ValueError("invalid deletion")
        result.pop(path)
    if result == reference:
        raise ValueError("candidate does not change retained guidance")
    if sum(len(value.encode()) for value in result.values()) > 100000:
        raise ValueError("retained state exceeds 100k bytes")
    texts = "\n".join(result.values())
    if any(case_id in texts for case_id in case_ids):
        raise ValueError("retained guidance contains a case id")
    normalized = " ".join(texts.casefold().split())
    for text in case_texts:
        phrase = " ".join(str(text).casefold().split())
        if len(phrase) >= 32 and phrase in normalized:
            raise ValueError("retained guidance copies case-specific task text")
    return result


class Optimizer:
    def __init__(self, harness):
        self.harness = harness

    def propose(self, evidence, directory: Path):
        workspace = directory / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        mode = self.harness.config.get("evaluation", {}).get("mode", "static")
        write_json(workspace / "evidence.json", public_evidence(evidence, mode))
        prompt = optimizer_prompt(OPTIMIZE, "task_driven_game",
                                  self.harness.config.get("optimization", {}).get("physical_check", True))
        self.harness.call(workspace, prompt, "optimizer", directory)
        p = workspace / "proposal.json"
        if not p.is_file() or p.is_symlink() or p.stat().st_size > 200000:
            raise ValueError("proposal.json missing, symlinked or too large")
        return read_json(p)

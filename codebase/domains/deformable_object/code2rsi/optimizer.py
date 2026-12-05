from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verifier"))
from openai import OpenAI
from demo_pybullet.model_config import resolve_model, safe_error

from rsi_common import allowed_path, validate_state, write_json
from framework.rsi import optimizer_prompt



PROMPT = """You are the Optimizer for the deformable-object task. The fixed Test Agent is the
Generator -> PyBullet -> Verifier loop; it rewrites the scene program each round, and your only lever is
the retained guidance (AGENTS.md, skills/<name>/SKILL.md, harness/<name>.md) appended to the Generator's
system prompt.

Goal: raise the mean Verifier score. The Verifier compares rendered frames with the reference
frames: object appearance and size, camera framing, and how the motion and deformation develop over
time. Any scene representation that renders the observed motion is acceptable, including prescribed
(kinematic) motion; prefer whatever the evidence shows scores higher and do not demand dynamic
simulation for its own sake.

Read the evidence (scores, Verifier feedback, program excerpts). Keep the guidance short and reusable:
at most about 1200 characters of concrete steps, no case identifiers or copied task text. Edit the
Reference guidance incrementally and drop advice that went with lower scores.

Return one JSON object with keys diagnosis, hypothesis, predicted_behavior_change, summary_title,
summary, files, delete (files = [{path, content}], delete = [paths]). Do not alter the Verifier, scores,
inputs, model, budgets or backend."""


def apply_proposal(proposal, reference, case_ids, case_prompts):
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
        if (not isinstance(item, dict) or not allowed_path(item.get("path"))
                or not isinstance(item.get("content"), str)):
            raise ValueError("invalid retained file")
        path = item["path"]
        if path in seen:
            raise ValueError("duplicate changed file")
        seen.add(path)
        result[path] = item["content"]
    if len(deletions) != len(set(str(item) for item in deletions)):
        raise ValueError("duplicate deleted file")
    for path in deletions:
        if not allowed_path(path) or path == "AGENTS.md" or path not in reference or path in seen:
            raise ValueError("invalid deletion")
        result.pop(path)
    validate_state(result)
    if result == reference:
        raise ValueError("candidate does not change retained guidance")
    text = "\n".join(result.values())
    folded = " ".join(text.casefold().split())
    if any(case_id.casefold() in folded for case_id in case_ids):
        raise ValueError("retained guidance contains a case id")
    for prompt in case_prompts:
        phrase = " ".join(prompt.casefold().split())
        if len(phrase) >= 32 and phrase in folded:
            raise ValueError("retained guidance copies case-specific task text")
    return result


def parse_reply(text):
    value = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n(.*?)```", value, re.S | re.I)
    if match:
        value = match.group(1).strip()
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("optimizer reply is not one JSON object") from exc


class Optimizer:
    def __init__(self, config, authorized=False):
        self.config = config
        self.authorized = authorized

    def propose(self, evidence, directory):
        if not self.authorized:
            raise RuntimeError("optimizer model calls are disabled; pass --allow-model-calls")
        directory = Path(directory)
        if directory.exists():
            raise RuntimeError(f"optimizer attempt already exists and was not committed: {directory}")
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "evidence.json", evidence)
        prompt = optimizer_prompt(PROMPT, "deformable_object",
                                  self.config.get("optimization", {}).get("physical_check", True))
        model = self.config["model"]["id"]
        route = resolve_model(model)
        client = OpenAI(api_key=route.api_key, base_url=route.base_url,
                        timeout=self.config["model"].get("timeout_sec", 900), max_retries=0)
        record = {"requested_model": model, "role": "rsi_optimizer"}
        started = time.monotonic()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": prompt},
                          {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}],
                **{"max_completion_tokens" if route.provider in ("openai", "gpt6") else "max_tokens":
                   self.config["model"].get("optimizer_max_tokens", 10240)},
                extra_body={"thinking": {"type": "disabled"}} if model.startswith("deepseek") else {})
            record.update(response_model=response.model,
                          usage=response.usage.model_dump() if response.usage else None,
                          finish_reason=response.choices[0].finish_reason if response.choices else None)
            if not response.choices or not response.choices[0].message.content:
                raise RuntimeError("optimizer returned no text")
            if response.choices[0].finish_reason == "length":
                raise RuntimeError("optimizer response truncated")
            reply = response.choices[0].message.content
            (directory / "optimizer_prompt.md").write_text(prompt)
            (directory / "optimizer_reply.md").write_text(reply)
            proposal = parse_reply(reply)
            write_json(directory / "proposal.json", proposal)
            return proposal
        except Exception as exc:
            record["error"] = safe_error(exc)
            raise
        finally:
            client.close()
            record["elapsed_s"] = round(time.monotonic() - started, 3)
            write_json(directory / "api_call.json", record)

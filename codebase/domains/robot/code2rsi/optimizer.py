from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.append(str(Path(__file__).resolve().parents[3]))
from framework.utils import providers
from framework.rsi import optimizer_prompt

LUNA_MODELS = ("gpt-6-luna", "gpt-6-astra")

SYSTEM = """You are the Optimizer of a harness_evolution_loop for a PyBullet robot benchmark.

The Test Agent is a fixed language model. For each task it receives one prompt (a fixed runtime contract, the object start poses and a natural-language objective) and must answer with a Python function solve(ctx) that drives a Franka Panda or a mobile base in PyBullet. The harness executes the code, renders a video and measures success against hidden criteria; on failure it gives the Test Agent one leak-free repair feedback (success flag, error type, failing line, a hint) and lets it answer once more.

You improve the Test Agent only by changing its Agent State: AGENTS.md, a text appended to every prompt under "## Agent notes". You cannot change the contract, the tasks, the model or the harness.

Each round starts from the Reference (the AGENTS.md currently kept as best, with its evaluation).
1. Diagnose capability gaps from the evidence: which tasks fail, whether the failure is an execution error (what type, at what step) or a wrong outcome, and what the generated code did (grasp heights, release, ordering, observation use, loop bounds).
2. State one falsifiable hypothesis: which observable behaviour of the generated code should change, and why that raises the success rate on these task families.
3. Write one bounded, general new AGENTS.md from the Reference. It must help on unseen manipulation and navigation tasks: give procedures, checks and interface facts, never task-specific target coordinates or a per-task script. Keep it under 9000 characters (hard limit 10000). Do not repeat a rejected Candidate.

The Candidate is evaluated on every training task and accepted only if its success rate is strictly higher than the Reference's; otherwise the Reference is restored.

Reply with one JSON object and nothing else:
{
  "previous_hypothesis_supported": "yes" | "no" | "unclear" | "n/a",
  "diagnosis": "<the capability gaps you see, with the evidence>",
  "hypothesis": "<the falsifiable hypothesis>",
  "summary": "<one or two sentences describing the change>",
  "agents_md": "<the complete new AGENTS.md>"
}"""


def render_evidence(reference_text, reference_score, cases, attempts):
    parts = [f"# Reference AGENTS.md (success rate {reference_score:.3f})\n\n{reference_text.strip() or '(empty)'}"]
    for case in cases:
        parts.append(f"# Task {case['task']} — success {case['success']}\n\n## Prompt\n{case['prompt']}")
        for a in case["attempts"]:
            parts.append(f"## Attempt {a['attempt']} — success {a['success']}, execution_error {a['execution_error']}"
                         + (f", feedback {a['feedback']}" if a.get("feedback") else "")
                         + f"\n```python\n{a['code']}\n```")
    if attempts:
        parts.append("# Prior Candidates\n" + "\n".join(
            f"- v{x['candidate_version']}: score {format(x['score'], '.3f') if x['score'] is not None else 'not evaluated'} vs reference {x['reference_score']:.3f}, "
            f"{'accepted' if x['accepted'] else 'rejected'}. Hypothesis: {x.get('hypothesis', '')}" for x in attempts))
    return "\n\n".join(parts)


def admissible(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("agents_md must be non-empty text")
    if len(text) > 10000:
        raise ValueError("agents_md exceeds 10000 characters; shorten it")
    if "{{" in text or "}}" in text:
        raise ValueError("agents_md must not contain {{ or }}")
    return text.strip() + "\n"


def parse_reply(raw):
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.S)
    if fenced:
        text = fenced.group(1)
    data = json.loads(text)
    data["agents_md"] = admissible(data.get("agents_md"))
    return data


class Optimizer:
    def __init__(self, model, base_url, api_key, max_tokens=10240, timeout=600, provider=None,
                 physical_check=True):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.max_tokens, self.timeout, self.provider = max_tokens, timeout, provider
        self.prompt = optimizer_prompt(SYSTEM, "robot", physical_check)

    def payload(self, evidence):
        payload = dict(model=self.model, max_tokens=self.max_tokens, stream=False,
                       messages=[dict(role="system", content=self.prompt), dict(role="user", content=evidence)])
        if "deepseek" in self.base_url.lower():
            payload["thinking"] = {"type": "disabled"}
        return payload

    def complete(self, evidence):
        if self.model in LUNA_MODELS and providers.same_endpoint(self.base_url, "openai"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
            from official_luna import complete as luna_complete
            return luna_complete(self.payload(evidence)['messages'], self.max_tokens,
                                 self.api_key, self.timeout, 'optimizer', self.model)
        payload = self.payload(evidence)
        request = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}, method="POST")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.load(response)
                choice = data["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise RuntimeError(f"Incomplete optimizer output: {choice.get('finish_reason')}")
                usage = dict(data.get("usage", {}))
                if data.get("provider"):
                    usage["provider"] = data["provider"]
                    if self.provider and data["provider"].lower() not in self.provider.lower():
                        raise RuntimeError(f"optimizer served by {data['provider']}, not {self.provider}")
                return choice["message"]["content"], usage
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Optimizer HTTP {exc.code}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise RuntimeError("Optimizer request timed out") from None
            time.sleep(2 ** attempt)

    def propose(self, evidence, tries=2):
        last = None
        for _ in range(tries):
            raw, usage = self.complete(evidence)
            try:
                data = parse_reply(raw)
                data["usage"], data["raw"] = usage, raw
                return data
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                evidence += f"\n\n# Note\nYour previous reply was not admissible: {exc}. Reply with the JSON object only."
        raise RuntimeError(f"No admissible candidate after {tries} tries: {last}")

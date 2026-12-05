from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

sys.path.append(str(Path(__file__).resolve().parents[3]))
from framework.utils import providers

SYSTEM = """You are the Optimizer of a harness_evolution_loop for 4DCodeBench.

The Test Agent is a coding agent with a fixed model. Given a video of a dynamic scene, it writes a
Blender program whose output world (camera, render, per-frame meshes, dynamics) reconstructs the scene.
It works in a container with bash, view_image and finish; `/task` is read-only and holds TASK.md and
the format docs. You improve the Test Agent by changing its Agent State only:

- `AGENTS.md`: behavioural guidance. It is appended to TASK.md under "## Agent notes".
- `skills/<name>/SKILL.md` (frontmatter with `name:` and `description:`) plus any scripts or data the
  skill needs: reusable capabilities. They are mounted read-only at `/task/skills/<name>/`, and TASK.md
  lists each skill with its description. Scripts must run with what the container already has
  (Python with numpy / torch / trimesh / taichi / warp, Blender's bpy, ffmpeg); there is no network
  install step you can rely on.

Each round: start from the Reference (the State currently kept as best, with its Evaluation).
1. Diagnose capability gaps. Compare each Case's Run scores on the 0..100 scale; use the Traces to find
   observable behaviours a general State change could improve (for example timeouts before delivery,
   undelivered or unreadable worlds, camera mismatch, wasted turns, missing self-checks). Use repeated
   Runs and prior attempts to tell stable behaviour from variation.
2. State one falsifiable hypothesis: which observable decisions or artifacts should change, and why.
   A change that only adds analysis steps without predicting a behavioural change is not useful. If
   the current diagnosis is exhausted, use the remaining evidence and prior attempts to build a
   different admissible Candidate. Do not repeat a rejected Candidate.
3. Write one bounded, general Candidate from the Reference. It must help on unseen videos: never
   mention a specific case, its id, its objects or its numbers.

Admissibility: change only `AGENTS.md` and files under `skills/`; use no private evaluation
information (the scorer, its metric breakdown, ground-truth worlds or reference estimates are not
available to you and must not be guessed at or referenced); do not write `{{` or `}}` in AGENTS.md
or in a skill description.

The Candidate is then evaluated on every Case and accepted only if its average score is strictly
higher than the Reference's; otherwise the Reference is restored.

The evidence ends with a Physical reflection: physics probes you wrote ran on the worlds the Test Agent
delivered. Physics is not scored directly, but a world that moves in a physically wrong or inconsistent
way usually also moves unlike the video. Relate probe failures to the scores and Traces, and when a
probe catches a recurring mistake, you may give the Test Agent that check as a skill (copy the probe
into `skills/<name>/` with a SKILL.md saying to run `python3 /task/skills/<name>/<probe>.py
/workspace/world` before finishing) together with guidance on what to fix when it fails.

Reply with one JSON object and nothing else:
{
  "physical_reflection": "<what the probe results say about the worlds' physics, and how it relates to the scores>",
  "previous_hypothesis_supported": "yes" | "no" | "unclear" | "n/a",
  "previous_hypothesis_note": "<for the last attempted Candidate: did the predicted behaviour change, from its Traces and scores>",
  "diagnosis": "<the capability gaps you see, with the evidence>",
  "hypothesis": "<the falsifiable hypothesis>",
  "predicted_behavior_change": "<which observable decisions or artifacts should change>",
  "summary_title": "<short public title of the change>",
  "summary": "<one or two public sentences describing the change>",
  "files": [{"path": "AGENTS.md" or "skills/<name>/...", "content": "<full new file content>"}],
  "delete": ["<paths under skills/ to remove>"]
}
`files` holds complete contents; a file you do not list stays as it is in the Reference."""


PHYSICS_SYSTEM = """You are the Optimizer of a harness_evolution_loop on 4DCodeBench, in its physical-reflection step.

The Test Agent reconstructs a video as a 4D world: camera.json, render.mp4, meshes/ and dynamics/
(world-space metres, Z up, one shared timeline of F frames; the format docs are in the evidence).
The score compares that world with the video, but nothing checks that the world is physically plausible
and self-consistent. You write physics probes that do: Python scripts run on every delivered world.

Probe contract:
- A file `<name>.py` (files starting with `_` are helpers the probes may import). It is run as
  `python3 <name>.py <world_dir>` with numpy, scipy and trimesh available and `ffprobe` on PATH
  (the render's frame rate gives the time step). It may read only `<world_dir>`, has no network,
  must be deterministic and finish within a few minutes.
- It prints exactly one JSON object on stdout:
  {"checks": [{"name": str, "ok": bool, "value": number or null, "detail": str}]}
- Checks must hold for any physically correct world of any scene, so tolerances must be generous and
  justified. A check that does not apply (e.g. no freely falling object) reports ok with a detail saying so.

What to test is your decision. Examples of physical plausibility and consistency: free-flight
accelerations consistent with gravity (9.81 m/s^2 along -Z) in metric scale; rigid pieces keeping their
shape (pairwise vertex distances constant over time); no teleporting (velocity or acceleration spikes
between frames); no object sinking through a support surface or another object; no motion starting
without contact or cause; momentum and energy not created from nothing; dynamics/ and meshes/ agreeing
with each other at every frame; plausible sizes and speeds.

Use the previous results: fix probes that crashed, loosen checks that fail on worlds that look right and
tighten ones that pass everything without discriminating, and add probes for behaviours you have not
covered. Never mention a specific case, its id or its objects; never use the video, ground truth or scorer.

Reply with one JSON object and nothing else:
{
  "note": "<what the probes test and why; what the previous results showed>",
  "probes": [{"path": "<name>.py", "content": "<full file content>"}],
  "delete": ["<name>.py"]
}
`probes` holds complete contents of new or changed files; unlisted probes stay as they are. An empty
`probes` list keeps the current probes."""

PRIVATE = re.compile(r"reward\.(detail\.)?json|ground[ _-]?truth|/data/|estimates/|scorer\b", re.I)


def leaks(texts: list[str], case_names: list[str]) -> list[str]:

    problems = []
    for text in texts:
        if PRIVATE.search(text):
            problems.append(f"refers to private evaluation material ({PRIVATE.search(text).group(0)!r})")
            break
    for name in case_names:
        short = name.split("/")[-1]
        if any(short in text for text in texts):
            problems.append(f"names the training case {short!r}: not general")
    return problems


def chat(config: dict, messages: list[dict]) -> tuple[str, dict]:

    endpoint = providers.credentials(config, "gpt")
    base_url, api_key = endpoint.base_url, endpoint.api_key
    if not base_url or not api_key:
        raise RuntimeError(f"set {endpoint.url_name()} and {endpoint.key_name()} for the Optimizer")
    body = {"model": config["model"], "messages": messages, "max_completion_tokens": 10240}
    if config.get("effort") and str(config["effort"]).lower() not in ("none", "off"):
        body["reasoning_effort"] = config["effort"]
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for delay in (15, 60, 240, None):
        try:
            with urllib.request.urlopen(request, timeout=int(config.get("timeout_sec", 1800))) as response:
                payload = json.loads(response.read())
            return payload["choices"][0]["message"]["content"] or "", payload.get("usage", {})
        except (urllib.error.URLError, TimeoutError) as exc:
            status = getattr(exc, "code", None)
            if delay is None or (status is not None and status not in (408, 429, 500, 502, 503, 504, 520, 522, 524)):
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def parse_proposal(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the reply holds no JSON object")
    proposal = json.loads(text[start:end + 1])
    for key in ("hypothesis", "predicted_behavior_change", "summary_title", "summary", "files"):
        if key not in proposal:
            raise ValueError(f"the reply lacks {key!r}")
    proposal.setdefault("delete", [])
    return proposal


def inadmissible(proposal: dict, reference_files: dict[str, str], case_names: list[str]) -> list[str]:

    problems = []
    changes = {item.get("path"): item.get("content") for item in proposal["files"]}
    for path in [*changes, *proposal["delete"]]:
        pure = PurePosixPath(str(path))
        if (not path or pure.is_absolute() or ".." in pure.parts
                or not (str(pure) == "AGENTS.md" or (pure.parts[0] == "skills" and len(pure.parts) >= 3))):
            problems.append(f"{path!r} is outside AGENTS.md and skills/<name>/")
    for path in proposal["delete"]:
        if path not in reference_files:
            problems.append(f"cannot delete {path!r}: not in the Reference")
    for path, content in changes.items():
        if not isinstance(content, str):
            problems.append(f"{path!r} has no text content")
    if all(reference_files.get(path) == content for path, content in changes.items()) and not proposal["delete"]:
        problems.append("the Candidate does not change the Reference")
    texts = [c for c in changes.values() if isinstance(c, str)]
    if sum(len(t) for t in texts) > 200_000:
        problems.append("the Candidate is larger than 200k characters")
    notes = changes.get("AGENTS.md", "") or ""
    descriptions = [m for p, c in changes.items() if p.endswith("/SKILL.md") and isinstance(c, str)
                    for m in re.findall(r"^description:.*$", c, re.M)]
    if any("{{" in t or "}}" in t for t in [notes, *descriptions]):
        problems.append("AGENTS.md or a skill description contains '{{' or '}}'")
    return problems + leaks(texts + [proposal["summary"], proposal["summary_title"]], case_names)


def probes_inadmissible(reply: dict, case_names: list[str]) -> list[str]:
    from physics import PROBE_NAME

    problems = [f"{name!r} is not a flat <name>.py file"
                for name in [item.get("path") for item in reply.get("probes", [])] + list(reply.get("delete", []))
                if not isinstance(name, str) or not PROBE_NAME.match(name)]
    texts = [item.get("content") for item in reply.get("probes", [])]
    if not all(isinstance(t, str) for t in texts):
        return problems + ["a probe has no text content"]
    return problems + leaks(texts, case_names)


class Optimizer:
    def __init__(self, config: dict):
        self.config = config

    def propose(self, evidence: str, feedback: list[str] | None = None) -> tuple[dict, dict]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": evidence}]
        if feedback:
            messages.append({"role": "user", "content":
                             "Your previous Candidate was not admissible:\n- " + "\n- ".join(feedback)
                             + "\nWrite a different, admissible Candidate. Reply with the JSON object only."})
        text, usage = chat(self.config, messages)
        return parse_proposal(text), usage

    def reflect_physics(self, evidence: str, feedback: list[str] | None = None) -> tuple[dict, dict]:
        messages = [{"role": "system", "content": PHYSICS_SYSTEM}, {"role": "user", "content": evidence}]
        if feedback:
            messages.append({"role": "user", "content": "Fix these problems with your probes:\n- "
                             + "\n- ".join(feedback) + "\nReply with the JSON object only."})
        text, usage = chat(self.config, messages)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("the reply holds no JSON object")
        reply = json.loads(text[start:end + 1])
        reply.setdefault("probes", [])
        reply.setdefault("delete", [])
        return reply, usage

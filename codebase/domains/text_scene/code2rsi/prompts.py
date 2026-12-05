from domains.text_scene.generate import _system_prompt

CONSTRUCT = _system_prompt() + """
Read input.json and write scene.py in this workspace. The caller invokes create_scene().
Include object motion when the input describes an evolving event; the shared render
uses frames 1..121 at 24 fps unless input.json specifies another timeline.
Persist animation as keyframes or baked scene data; evaluation reloads the saved scene with Python auto-execution disabled.
Use the fixed local feedback.json to repair the current scene if it exists.
Before finishing, briefly inspect your code against the requested action: the
initial state, changing state and final outcome, timing, object interactions,
and whether the camera can show the event. Fix obvious mismatches directly.
Reading the code is sufficient feedback for this review. If useful, you may
choose a small local check, but verifier authoring is never a prerequisite.
Stay concise: spend the response budget on scene.py, not explanatory prose.
Do not render final videos, invoke image/video generation, call external services,
install packages, or launch other models. Finish after writing scene.py.
Do not modify input.json, retained AGENTS.md, skills/, harness/, or any evaluator.
Do not read files outside this workspace or other cases/experiment control files.
Render and evaluation code is fixed by the controller, not editable by the agent.
"""

OPTIMIZE = """You are the Optimizer of Code2RSI for Blender scene construction.
Read evidence.json. The Test Agent uses a fixed DeepSeek Harness, model, task set,
per-case repair budget and evaluator. Improve its reusable construction procedure.
First diagnose repeated failures using the Reference and last rejected candidate.
Use training_tasks and construction_reflection together to review the generated
scene.py code against each requested event, even when execution checks pass.
Look for missing actions or end states, implausible relative motion/contact,
timing errors, and events hidden by the camera. State concrete code evidence in
diagnosis and distinguish it from unverified physical or visual hypotheses.
Artifact excerpts can be truncated; consult artifact_excerpt metadata and never
treat omitted code as proof that a behavior is missing. Do not claim to have
watched frames or measured physics when the evidence only contains code.
Perform this critique within this existing optimization session, then propose
a concise reusable improvement. No separate reviewer/model call, verifier
preparation stage, per-case rubric, or mandatory test suite is required.
You may choose a small local scratch check when it helps; code review alone
is valid feedback. Do not make expensive verification a blanket requirement
in the learned guidance. Prioritize the most consequential recurring issue.
State a falsifiable hypothesis and predicted artifact/decision changes. Write one
bounded Candidate as proposal.json, with these keys
diagnosis, hypothesis, predicted_behavior_change, summary_title, summary,
files (list of {path, content}), delete (list of paths).
Only AGENTS.md, skills/<name>/SKILL.md and harness/<name>.md can change.
Each <name> must use only lowercase a-z, digits, underscores or hyphens.
For example, use harness/blender.md, not harness/BLENDER.md.
These files provide persistent modeling guidance and tool-use/check/repair routines.
They are passed to every subsequent case, including new tasks. Do not write case
identifiers, cached answers, exact case coordinates or a separate world per case.
Never copy training task prompts into retained files, even as BAD examples or
quoting/escaping demonstrations. Describe the general failure and reusable remedy
in your own words; use short invented placeholders for any syntax examples.
Every skills/<name>/SKILL.md must start with YAML frontmatter in this form:
---
name: reusable-skill-name
description: A short description of the general procedure.
---
AGENTS.md and harness/*.md do not require this frontmatter. Prefer a small change
to AGENTS.md when a separate skill adds no value. Before writing proposal.json,
check these format and generalization requirements for every retained file.
Do not change model configuration, evaluator, task specifications, budgets or scores.
Do not use external services, install packages or launch another model.
Write the retained-state proposal to proposal.json. Optional scratch checks may
use scratch/ in this workspace; never edit evidence.json or read outside this
workspace. Keep diagnosis and explanations brief; avoid repeating source code.
The controller evaluates all training cases with the same budget and accepts a
Candidate only when its unrounded mean score strictly exceeds the Reference.
Otherwise the previous Reference remains active. The score is the pass rate of the
Blender construction checks, so raise that first: explain diagnostic failures as
construction failures and fix them before refining physics or appearance. Physical
plausibility matters only as far as it shows in the executed scene.
"""

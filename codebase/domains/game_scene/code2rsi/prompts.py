CONSTRUCT = '''Read input.json, reference keyframes and actions_raw.parquet.
Only reconstruct the first 6.7 seconds supplied here. Follow the observed prefix
if the broad source prompt mentions events outside this window.
Write one self-contained world.py using Python, PIL and optionally numpy.
Reconstruct the visible game as a colored low-poly / flat-polygon proxy world.
Preserve scene layout, object scale, camera behavior, movement and event order.
Define World() with reset(), step(action_row), render(). reset and step return a
JSON-serializable state dictionary with finite numbers. render returns an RGB
PIL.Image at the input resolution without changing state. reset is deterministic.
step advances exactly 1/input.fps seconds. Actions contain NitroGen buttons and
j_left/j_right [x,y]; negative y means up. Actual actions must drive dynamics.
Replay frame t is rendered BEFORE action[t], starting from reset at frame zero.
Actions are inferred labels; they need not reproduce exact source-game physics.
Use explicit state and update rules, not timestamp trajectories, reference-frame
playback, pasted screenshots or reference textures. world.py must not read files
at runtime. Draw proxy geometry with PIL; downstream rendering handles appearance.
No Blender, Arcade assets, downloads, external services, image/video generation,
other model calls or installs. Deliver world.py. Briefly inspect code against the
requested behavior and repair obvious issues; feedback.json has local checks.
Do not edit input.json, actions, keyframes, retained guidance or evaluators.
Do not read outside the workspace or inspect other cases.
'''

OPTIMIZE = '''Optimize reusable guidance for action-driven NitroGen PIL worlds.
Read evidence.json, training_tasks and construction_reflection. Diagnose repeated
code/execution failures: actions, reset, updates, collision, camera, PIL geometry.
Code critique is not measured visual/physics fidelity. Excerpts may be truncated.
Write proposal.json with diagnosis, hypothesis, predicted_behavior_change,
summary_title, summary, files (list of {path, content}), delete (list of paths).
Only AGENTS.md, skills/<name>/SKILL.md and skill supporting files may change; names use
lowercase letters, digits, underscores or hyphens. Skills need YAML frontmatter
with name and description. Prefer concise shared guidance over new files.
Never retain case IDs, copied task prompts, exact coordinates or cached answers.
Do not modify models, tasks, evaluator, budgets or scores. No services, other
models, downloads or installs. No mandatory verifier. Only a strictly higher mean
local score on this single test-time case is accepted; ties are rejected, as in
4DCode RSI. Each new candidate inherits the previously retained agent state.
Only the first 6.7 seconds are available or scored.
'''

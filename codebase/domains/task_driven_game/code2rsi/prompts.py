CONSTRUCT = """Act as the Minecraft world-code generator for exactly one dataset record.
Read input.json. Generate scene.mcfunction, addtask.mcfunction and task.json in this
workspace. Derive all objects, resources and task fields from that input.
scene.mcfunction builds the scene. addtask.mcfunction initializes task resources and
starting inventory. task.json needs instruction, task_type and, for navigation,
an ordered targets list of {x,y,z} coordinates matching the placed target blocks.
The rubric in input.json is fixed. Do not alter input.json, AGENTS.md, skills/,
harness/, the evaluator, or anything outside this workspace. Do not call external
services, install dependencies or launch another model. Do not read other cases,
past answers, or the experiment's control files. Finish after writing the artifacts.

Supported construction contract
Use absolute integer coordinates in x/z [-32,32], y [62,80]. Ground is y=63.
Each fill may contain at most 32768 blocks. Split air-clearing fills accordingly.
Place the player with tp @p x y z yaw pitch over solid ground with clear feet/head.
Use setblock/fill with default or replace mode. Do not use relative coordinates,
function calls, execute, summon, teleport, runtime scripts or leading slashes.
Allowed setup commands are the common day/weather gamerules, weather clear,
time set noon/day/night, forceload add -32 -32 32 32, setworldspawn, and
effect give @p minecraft:night_vision <duration> <amplifier> true.
Supply items with give @p minecraft:<item> <count>, or place a chest/barrel with
Items:[{id:"minecraft:<item>",Count:1b,Slot:0b}] NBT. Use distinct slots 0..26.
clear @p clears earlier grants. Block overwrites remove earlier container contents.
Do not pre-supply the final crafted, smelted or chopped product to bypass the task.
Static resource availability is not evidence of task execution or completion.
"""

OPTIMIZE = """You are the Optimizer of Default RSI for Minecraft world construction.
Read evidence.json. The Test Agent uses a fixed DeepSeek Harness, model, task set,
per-case repair budget and evaluator. Improve its reusable construction procedure.
First diagnose repeated failures using the Reference and last rejected candidate.
State a falsifiable hypothesis and predicted artifact/decision changes. Write one
bounded Candidate as proposal.json, with these keys
diagnosis, hypothesis, predicted_behavior_change, summary_title, summary,
files (list of {path, content}), delete (list of paths).
Only AGENTS.md, skills/<name>/SKILL.md and harness/<name>.md can change.
These files provide persistent modeling guidance and tool-use/check/repair routines.
They are passed to every subsequent case, including new tasks. Do not write case
identifiers, cached answers, exact case coordinates or a separate world per case.
Do not change model configuration, evaluator, task specifications, budgets or scores.
Do not use external services, install packages or launch another model.
Write only proposal.json in the current workspace and do not read files outside it.
The controller evaluates all training cases with the same budget and accepts a
Candidate only when its unrounded mean score strictly exceeds the Reference.
Otherwise the previous Reference remains active. Static construction scores do
not establish Minecraft gameplay success or physical validity. Explain diagnostic
failures as construction failures, not as physics measurements.
"""

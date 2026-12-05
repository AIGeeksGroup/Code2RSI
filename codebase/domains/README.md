# Code2RSI application domains

Code2RSI supports reconstruction, robotic interaction and world construction through domain-specific
harnesses. The names below follow the [project website](https://aigeeksgroup.github.io/Code2RSI/);
Game Scene Reconstruction describes its NitroGen game-scene reconstruction example.

| Domain | Directory / CLI identifier | Program optimization and execution |
|---|---|---|
| Dynamic Scene Reconstruction | `dynamic_scene` | `code2rsi/bench.py` and the isolated `code2rsi/run_cell.py` worker |
| Deformable Object Reconstruction | `deformable_object` | `verifier/`: simulation and verifier feedback |
| Robotic Interaction | `robot` | `harness/harness.py` and `harness/env/` |
| Text-Conditioned Scene Generation | `text_scene` | `generate.py`, `code2rsi/`, `main.py` and `run_dataset.py` |
| Task-Driven Game Construction | `task_driven_game` | `code2rsi/` construction and `step2_play/` interaction |
| Game Scene Reconstruction | `game_scene` | `main.py`, `code2rsi/replay.py` and `code2rsi/pipeline.py` |

The unified entry points live in `framework/`. Select a domain with `--domain <identifier>`;
its config is `configs/<identifier>.toml`. Bundled data contains seven robot demos in `data/robot/examples.json`,
two examples per task type for `task_driven_game`, and one example per remaining domain; it has no dataset split labels. Game construction also has
`configs/task_driven_game_gameplay.toml` for interaction experiments.
Each domain retains its own scoring and acceptance rules. Modules named `bench`, `optimizer` and
`prompts` execute in separate processes so their imports and simulator state remain independent.

`program_optimization_loop` repairs the current world program using execution and verifier feedback.
`harness_evolution_loop` updates reusable modeling guidance from construction records and retains
only candidates that satisfy the domain's acceptance rule. Every domain exposes this controller
at `domains/<domain>/code2rsi/workflow.py`, with `optimizer.py` and supporting modules alongside it.
Game construction's interaction acceptance loop lives in `task_driven_game/code2rsi/continuation.py`.

Shared rendering and image/video generation live in `framework/backends/` and
`framework/generators/`. Scene generation stores construction and rendering artifacts under
`step1/`. Game reconstruction retains its appearance prompt, prefix timeline and per-round export
protocol in `code2rsi/video.py`.

Deformable reconstruction and robotic interaction save feedback in `feedback.json` and pass it to
the next program optimization attempt. Robotic feedback excludes hidden evaluator answers.
Deformable reconstruction also keeps `feedback.txt` for native reports and historical feedback.
Its verifier produces a model self-score, not an independent physical correctness measurement.
The restored `verifier/` contains nonrigid and rigid-body adapters; their dependencies are
listed in `verifier/requirements.txt`.

Scene generation, deformable reconstruction, robotic interaction, game reconstruction and game
construction enable a brief physics review in the existing optimizer session. Set
`physical_check = false` under `[optimization]` to disable it; the default is `true`.
The optimizer reviews the supplied code and execution feedback, returns a `physical_reflection`
string, and uses that evidence to guide its proposal. This adds no model call or simulation pass
and leaves scoring and acceptance unchanged. Dynamic reconstruction retains its dynamic physics probes.

Simulation videos remain available even when a guidance candidate is rejected:

- Deformable reconstruction: `<work>/rsi_<version>/<case>/attempt_*/round_<attempt>/video.mp4`;
  `simulated.mp4` in the attempt root copies the selected video.
- Robotic interaction: `<output_root>/<model>/train-v<version>-r<repeat>/<task>/attempts/<attempt>/<task>.mp4`;
  held-out runs use separate run tags.

A failure before rendering saves feedback or an error instead. Rolling back guidance does not
delete rendered videos. The offline tools in `robot/harness/visual_metrics/` require
explicit paths; some also require existing reference answers and historical results. They are
separate from default RSI acceptance. Game construction's historical continuation likewise
requires baseline construction and interaction results from an earlier run.

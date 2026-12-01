# Isaac Sim

This module exports Blender scenes to USD, then replays them in Isaac Sim and records a video. It can also run garment physics simulation driven by action traces.

## Installation

Install the video dependencies in the Isaac Sim Python environment:

```bash
python -m pip install -r isaac_sim/requirements.txt
```

Scene export runs with the Python bundled in Blender, or with any environment that has `bpy` installed. Replay and simulation run with the Isaac Sim Python.

## Export and replay

Run all commands from the repository root. First, export the Blender scene:

```bash
python -m isaac_sim export --blend /path/to/my_task.blend --output data/usd/my_task
```

You can also use the Blender command line:

```bash
blender --background --python isaac_sim/export_scene.py -- --blend /path/to/my_task.blend --output data/usd/my_task
```

The output contains `scene.usdc`, `manifest.json` and the texture files. Keep the directory structure unchanged if you move it. The export uses the animation and baked results already in the scene, and it does not modify the source `.blend` file.

Then replay the scene in the Isaac Sim environment:

```bash
python -m isaac_sim replay --scene data/usd/my_task --output isaac_sim_results/my_task
```

An existing USD file can be loaded directly:

```bash
python -m isaac_sim replay --scene /path/to/scene.usda --output isaac_sim_results/my_task
```

Replay reads the stored animation by USD time code and does not recompute physics. The output video is `isaac_imported_replay.mp4`, and the render settings are saved in `render_manifest.json`. Use a new output directory for each run.

Common options:

| Option | Description |
| --- | --- |
| `--camera /World/Camera` | Camera path. The first camera in the scene is used by default. |
| `--start 0 --end 120` | First and last USD time codes, both inclusive. |
| `--fps 30` | Playback rate of the video. |
| `--width 1280 --height 720` | Output resolution. Width and height must be positive even numbers. |
| `--lighting source` | Use the lights of the original scene. The default, `studio`, adds fill lights. |
| `--gui` | Show the window. |

The scene must contain a camera. The frame range and frame rate are read from `manifest.json` first, then from the USD metadata. You can also set them with the options above.

## Batch replay

Put each task in its own subdirectory:

```text
data/usd/
  task_a/
    scene.usdc
    manifest.json
  task_b/
    scene.usda
```

```bash
python -m isaac_sim replay --input data/usd --output isaac_sim_results/batch
```

All tasks are loaded by default. Use `--case` to select tasks. The option can be repeated:

```bash
python -m isaac_sim replay --input data/usd --case task_a --case task_b --output isaac_sim_results/selected
```

Results are saved to `<output>/<task directory name>/`. By default, the scene file is expected to be named `scene.usdc`, `scene.usda` or `scene.usd`. If you use another name, give its relative path in `manifest.json`:

```json
{
  "case": "my_task",
  "scene": "assets/animation.usda",
  "fps": 30,
  "frame_start": 0,
  "frame_end": 120
}
```

## Physics simulation

The built-in garment tasks read the action traces of both wrists and use them to drive a deformable garment in PhysX. The input traces are in meters with a Y-up coordinate system, while the simulation scene is Z-up.

```bash
python -m isaac_sim simulate --task fold_left_sleeve --trace physical_results/gpt6_astra_final/fold_left_sleeve/trace.json --out isaac_results/single
python -m isaac_sim simulate-all --method gpt6_astra_final --out isaac_results/batch
```

These commands also need `tasks/atomic/fold_cloth_atomic.json` and the `trace.json` of each task. Batch traces are read from `physical_results/<method>/` by default, and `--results-root` points to another directory. This task data is not included in this folder.

To add another physics task, implement the `ReplayBackend` interface in `runner.py`, and write the matching code for input loading, the scene and action handling. Scenes that already contain animation can use `export` and `replay` directly.

## Files

| File | Purpose |
| --- | --- |
| `__main__.py` | Command entry point |
| `export_scene.py` | Blender to USD export |
| `scene.py` | Scene files, metadata and playback timing |
| `replay_scene.py` | USD replay and recording |
| `runtime.py` | Isaac Sim startup |
| `video.py` | Camera capture, lighting and video encoding |
| `runner.py` | Action execution and result logging |
| `contract.py` | Trace format and coordinate conversion for garment tasks |
| `backend.py`, `geometry.py`, `garment.py` | Garment scene, mesh and grasping |
| `run.py`, `run_all.py` | Single-task and batch physics simulation |

For the full list of options of each command, run `python -m isaac_sim <command> --help`.

## Tests

Offline tests for scene export and replay:

```bash
python -m unittest discover -s isaac_sim/tests -p test_scene_pipeline.py -v
```

The remaining garment tests depend on traces, helper tools and PyBullet mesh code from the full development project. The offline tests do not start the renderer or the physics engine, so the actual results still need to be checked in Isaac Sim.

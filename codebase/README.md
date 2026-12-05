# Code2RSI

Towards Recursive Self-Improvement for Real-to-Sim Code World Models.

Code2RSI is an agentic framework for executable world construction. Task-specific harnesses connect
world programs with execution and verification, while recursive self-improvement turns construction
experience into reusable modeling skills.

[Paper](https://arxiv.org/abs/2611.40749) · [Project website](https://aigeeksgroup.github.io/Code2RSI/)

## Application domains

### Real2Sim

| Domain | Task |
| ------ | ---- |
| Dynamic Scene Reconstruction | Recover scene geometry and dynamics from visual observations. |
| Deformable Object Reconstruction | Reconstruct deformable objects and their evolving physical behavior. |
| Robotic Interaction | Construct executable interaction policies for manipulation tasks. |

### Beyond Real2Sim

| Domain | Task |
| ------ | ---- |
| Text-Conditioned Scene Generation | Construct scene programs from language to guide visual generation. |
| Task-Driven Game Construction | Construct interactive worlds that support specified task objectives. |

Additional examples explore game scene reconstruction and execution across simulation environments.

## Setup

Use Python 3.12+ with the task's simulation environment. Local video generation requires a GPU
environment with the video generation model and its weights.

Run commands from this directory. Set local dependency paths using
[configs/local.env.example](configs/local.env.example):

```bash
export CODE2RSI_PYTHON=/path/to/task-env/bin/python
```

Set the model, paths and budget in `configs/<domain>.toml`. API endpoints and key environment
variables are defined in `configs/providers.toml`; local overrides go in `configs/providers.local.toml`.
Model calls require `--allow-model-calls`.

## Usage

Submit tasks to compute nodes through Slurm. Set the account with `SBATCH_ACCOUNT` or
`sbatch --account=<account>`. Arguments after `--` are passed to the domain implementation.

```bash
# View the commands for a domain.
sbatch --gpus=0 scripts/run.sbatch framework.rsi --domain robot -- --help
sbatch --gpus=0 scripts/run.sbatch framework.harness --domain deformable_object -- --help

# Preview text-conditioned scene generation without calling a model.
sbatch --gpus=0 scripts/run.sbatch framework.workflow --domain text_scene -- --dry-run

# Render existing scene code with Blender.
sbatch --gpus=0 scripts/run.sbatch framework.backends.blender \
  --scene-code /path/to/scene.py --output-dir outputs/text_scene/structure \
  --device cpu --blender-bin /path/to/blender
```

Results are saved under `outputs/<domain>/`. See [domains/README.md](domains/README.md)
for domain names and task-specific commands.

### Video generation

Program-guided video synthesis uses a video generation model conditioned on scene structure,
reference appearance and text.
Configure and source the local dependency paths before running:

```bash
sbatch --gpus=0 scripts/run.sbatch framework.workflow video \
  --structure-video /path/to/structure.mp4 \
  --reference-image /path/to/reference.png \
  --prompt-file /path/to/prompt.txt \
  --output-dir outputs/video/example \
  --video-length 121 --fps 24 
  --gpus=1
```
The output is
`outputs/video/example/video/final.mp4`. Optional image refinement uses
`--refine-image --image-model <model> --allow-model-calls`.

## Files

| Directory | Purpose |
| --------- | ------- |
| `framework/` | World construction, recursive self-improvement and visual generation |
| `domains/` | Different domains implementations |
| `configs/` | Different domain settings and model endpoints |
| `data/` | Example inputs |
| `outputs/` | Generated code, videos and logs |

The bundled data provides examples for each domain. Evaluation datasets, simulator environments
and model weights are configured separately.

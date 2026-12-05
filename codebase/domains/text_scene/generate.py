"""Generate a Blender scene with a baseline, fixed harness or retained RSI guidance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code2rsi'))
from framework.utils.models import ApiConfig, DEFAULT_API_BASE
from framework.utils.models import load_api_config as _load_api_config


DEFAULT_MODEL = ""

__all__ = ["ApiConfig", "DEFAULT_API_BASE", "DEFAULT_MODEL", "load_api_config", "generate_scene_code", "extract_python_code"]


def load_api_config(config_path: str | Path | None, model: str | None) -> ApiConfig:
    return _load_api_config(
        config_path,
        model,
        default_model=DEFAULT_MODEL,
        model_env_vars=("STEP1_MODEL", "OPENAI_MODEL"),
        model_config_keys=("step1_model", "openai_model"),
    )


def generate_scene_code(prompt: str, cfg: ApiConfig, timeout: int = 180, *, authorized: bool = False) -> str:
    if not authorized:
        raise RuntimeError("Model calls are disabled; pass --allow-model-calls.")
    if not cfg.api_key:
        raise RuntimeError(
            f"{cfg.api_key_env} was not found in the environment, configs/providers.local.toml "
            f"or --config (endpoint {cfg.provider!r}, see configs/providers.toml)."
        )

    endpoint = cfg.api_base.rstrip("/") + "/chat/completions"
    body_bytes = json.dumps({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {
                "role": "user",
                "content": (
                    "Scene prompt:\n"
                    f"{prompt}\n\n"
                    "Return only the Blender Python code."
                ),
            },
        ],
        "max_completion_tokens": 10240,
    }).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body_bytes, headers={
        "Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = data["choices"][0]["message"]["content"]
    code = extract_python_code(content)
    if "def create_scene" not in code:
        raise RuntimeError("Generated code did not define create_scene().")
    return code


def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    return (match.group(1) if match else text).strip() + "\n"


def _system_prompt() -> str:
    return """You are a professional Blender Python scene programmer.

Generate a single executable Blender Python scene builder for a low-information
conditioning video. This video is not meant to look beautiful. It is meant to
give a downstream video model only stable geometry, layout, depth, and camera
motion. The caller will execute your code inside Blender after clearing the
scene, then call create_scene().

Hard requirements:
- Return Python code only.
- Define exactly one public function: create_scene().
- Use only bpy, math, and standard-library modules. Do not load external files.
- Build recognizable geometry from simple primitives: cubes, planes, low-vertex
  cylinders, low-vertex spheres, or simple mesh vertices.
- Use real 3D proportions near the world origin. Z is up.
- Keep the scene deliberately low-poly and blocky. Avoid decorative details.
- Treat the user's prompt as a description of the desired reference/final
  image, not as a request for photoreal rendering. Convert that description
  into a neutral gray control scene.
- Prefer boxy silhouettes and clean large faces over dense geometry.
- Do not add high-frequency texture marks, wood grain lines, fabric seams,
  tiny handles, clutter, labels, text, or ornaments unless essential for object
  identity.
- Avoid bevels. If a bevel is absolutely necessary, use a very small width and
  one segment only.
- Use cylinders with 8 to 12 vertices. Use spheres with low segment counts.
- Do not add photoreal materials, image textures, procedural textures, glass,
  metal shaders, depth of field, volumetrics, bloom, filmic contrast, or strong
  shadows.
- You may assign simple neutral gray diffuse materials, but the renderer will
  override them. Do not rely on materials for meaning.
- Keep all important objects visible through the whole shot. Avoid extreme
  close-ups, occlusion-heavy compositions, and large empty regions.
- Target Blender 4.4. If you set scene.render.engine, use BLENDER_EEVEE_NEXT
  or BLENDER_WORKBENCH. Never use the removed BLENDER_EEVEE engine name.
- Do not touch color management: never assign scene.view_settings.look,
  scene.view_settings.view_transform, or scene.sequencer_colorspace_settings.
  The renderer sets these itself, and 3.x look names like
  "Medium High Contrast" no longer exist in 4.4 (they are "AgX - ..." now).
- Keep code robust in background Blender execution.
"""


def generate(case, output, config, variant, version=None, authorized=False):
    from contextlib import ExitStack
    import shutil
    from bench import Bench
    from common import digest, read_json, write_json
    from configuration import dependency_errors
    from workflow import Controller, experiment_lock
    from evaluation import evaluate_static
    from harness_client import DeepSeekHarness

    if not authorized:
        raise RuntimeError('Model calls are disabled; pass --allow-model-calls')
    if variant not in {'harness', 'harness-rsi'}:
        raise ValueError('Invalid harness variant')
    errors = dependency_errors(config)
    if errors:
        raise RuntimeError('\n'.join(errors))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = output
    with ExitStack() as stack:
        stack.enter_context(experiment_lock(work))
        controller = Controller(config)
        state = {'AGENTS.md': ''}
        retained_version = 1
        if variant == 'harness-rsi':
            stack.enter_context(experiment_lock(controller.work))
            controller.integrity()
            control = read_json(controller.control_file)
            if not control['reference']:
                raise ValueError('RSI baseline required; train via framework.rsi --domain text_scene first')
            retained_version = version if version is not None else control['reference']['version']
            accepted = {1} | {x['version'] for x in control['attempts'] if x['accepted']}
            if retained_version not in accepted:
                raise ValueError('Only baseline or accepted RSI versions can generate')
            state = controller.version(retained_version)
        elif version is not None:
            raise ValueError('--version is only valid with harness-rsi')
        fingerprint = controller.fingerprint()
        identity = {'case': case, 'variant': variant, 'version': retained_version,
                    'state': state, 'config_fingerprint': fingerprint}
        frozen = work / 'generation-input.json'
        if frozen.exists() and read_json(frozen) != identity:
            raise RuntimeError('Generation inputs changed; use a new output directory')
        write_json(frozen, identity)

        def integrity():
            if fingerprint != controller.fingerprint() or read_json(frozen) != identity:
                raise RuntimeError('Frozen generation configuration/state changed')
            if variant == 'harness-rsi':
                controller.integrity()
                if controller.version(retained_version) != state:
                    raise RuntimeError('Retained RSI state changed')

        agent = DeepSeekHarness(config, work, authorized=True)
        bench = Bench(config, work, agent, integrity, layout="single")
        record = bench.cell(case, state, retained_version, 1, 'runs')
        workspace = work / record['directory'] / 'workspace'
        if not evaluate_static(case, workspace)['all_checks_pass']:
            raise RuntimeError(f'Final scene violates code contract; inspect {workspace.parent}')
        if record['evaluation'].get('execution_ok') is False:
            raise RuntimeError(f'Final scene failed execution checks; inspect {workspace.parent}')
        integrity()
        shutil.copy2(workspace / 'scene.py', output / 'scene.py')
        (output / 'prompt.txt').write_text(case['prompt'], encoding='utf-8')
        write_json(output / 'generation.json', {'status': 'complete', 'variant': variant,
                   'retained_version': retained_version, 'task_prompt': case['prompt'],
                   'model': config['harness']['model'], 'state_digest': digest(state),
                   'scene_sha256': __import__('hashlib').sha256((output / 'scene.py').read_bytes()).hexdigest(),
                   'evaluation': record['evaluation'], 'repairs_used': record['repairs_used'],
                   'directory': record['directory']})
    return output / 'scene.py'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=('base-no-harness', 'harness', 'harness-rsi'), default='harness-rsi')
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[2] / 'configs/text_scene.toml')
    p.add_argument('--case-id', default='custom_scene')
    p.add_argument('--version', type=int)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prompt')
    group.add_argument('--prompt-file', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model')
    p.add_argument('--api-config', type=Path)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--allow-model-calls', action='store_true')
    args = p.parse_args(argv)
    if args.version is not None and args.variant != 'harness-rsi':
        p.error('--version is only valid with harness-rsi')
    if args.variant != 'base-no-harness' and (args.model or args.api_config):
        p.error('--model and --api-config are only valid with base-no-harness; use --config for harness models')
    if not args.allow_model_calls:
        p.error('Model calls are disabled; pass --allow-model-calls.')
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding='utf-8')
    if not prompt.strip():
        p.error('prompt is empty')
    if args.variant != 'base-no-harness':
        from configuration import load_config
        case = {'id': args.case_id, 'prompt': prompt, 'task_type': 'blender_scene', 'split': 'train'}
        print(generate(case, args.output_dir, load_config(args.config), args.variant, args.version,
                       authorized=args.allow_model_calls))
        return
    cfg = load_api_config(args.api_config, args.model)
    if not cfg.api_key:
        p.error('API key not configured')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'generation.json'
    with receipt.open('x') as f:
        json.dump({'status': 'started', 'model': cfg.model, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}, f)
    (output / 'prompt.txt').write_text(prompt, encoding='utf-8')
    try:
        code = generate_scene_code(prompt, cfg, args.timeout, authorized=True)
        (output / 'scene.py').write_text(code, encoding='utf-8')
    except BaseException as exc:
        receipt.write_text(json.dumps({'status': 'failed', 'error_type': type(exc).__name__, 'model': cfg.model}) + '\n')
        raise
    receipt.write_text(json.dumps({'status': 'complete', 'variant': 'base-no-harness', 'model': cfg.model,
                                  'scene_sha256': hashlib.sha256(code.encode()).hexdigest()}) + '\n')
    print(output / 'scene.py')


if __name__ == '__main__':
    main()

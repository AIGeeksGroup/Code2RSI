import hashlib
import os
from pathlib import Path
import subprocess
from common import read_json, write_json
from media import join_chunks, ffmpeg_binary
from runtime import require_compute
from timeline import PREFIX_SECONDS, MAX_VIDEO_FRAMES, OUTPUT_FPS
from framework.utils.paths import (
    DEFAULT_OMNIWEAVING_REPO as DEFAULT_REPO,
    DEFAULT_OMNIWEAVING_MODEL_PATH as DEFAULT_MODEL,
    OMNIWEAVING_PYTHON,
)

DEFAULT_PYTHON = str(OMNIWEAVING_PYTHON)


def build_video_prompt(task_prompt, start_seconds=0):
    scene = task_prompt.strip()
    for instruction in (
        'Reconstruct the visible local 2D game scene and short interaction as executable code.',
        'Use explicit scene state and update rules; provide reset, step(action), and render interfaces.',
    ):
        scene = scene.replace(instruction, '')
    scene = ' '.join(scene.split())
    return (
        'Render the supplied low-poly game video with the appearance of the reference image. '
        'Preserve the original 2D game art style, pixel-art details when present, colors, '
        'character identity, and environmental textures. Apply the reference appearance to '
        'the ENTIRE scene, including the floor, terrain, walls, room boundaries, and background. '
        'Use the input video to preserve the time-varying map layout, object positions, camera '
        'motion, trajectories, and event timing. Keep all visible terrain and room geometry; '
        'do not erase the map, replace it with an empty background, or invent a different room. '
        'Follow scene transitions only when they occur in the supplied video, without advancing '
        'to events merely mentioned in the text. '
        + ('Start with the scene and appearance shown in the reference image. ' if start_seconds == 0 else
           f'This segment begins at {start_seconds:.3f} seconds in the replay. Continue from its '
           'visible starting layout; the reference is an appearance guide, not a request to restart the scene. ')
        + '\n\nScene and action:\n' + scene
    )


def build_commands(out, repo, model, python, steps=50, seed=123):
    out = Path(out).resolve()
    prepared = read_json(out / 'prepared.json')
    reference = out / 'step2_reference/refined.png'
    task_prompt = (out / 'prompt.txt').read_text()
    commands = []
    for i, chunk in enumerate(prepared['chunks']):
        length = chunk['video_length']
        if not 33 <= length <= 161 or (length - 1) % 8:
            raise ValueError('Local OmniWeaving requires 33..161 frames, aligned to 8k+1')
        prompt = build_video_prompt(task_prompt, chunk['start_frame'] / chunk['fps'])
        output = out / 'step3_final_video' / f'chunk_{i:03d}.mp4'
        cmd = [str(python), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1',
               str(Path(repo).resolve() / 'generate.py'), '--task', 'tiv2v',
               '--model_path', str(Path(model).resolve()), '--prompt', prompt,
               '--condition_video_paths', chunk['path'], '--ref_image_paths', str(reference),
               '--output_path', str(output), '--video_length', str(length),
               '--num_inference_steps', str(steps), '--total_steps', str(steps),
               '--fps', str(chunk['fps']), '--aspect_ratio', prepared['aspect_ratio'],
               '--dtype', 'bf16', '--seed', str(seed), '--offloading', 'true',
               '--group_offloading', 'false', '--overlap_group_offloading', 'false',
               '--save_generation_config', 'true']
        commands.append({'argv': cmd, 'output': str(output)})
    return prepared, commands


def render_video(out, *, repo=DEFAULT_REPO, model=DEFAULT_MODEL, python=DEFAULT_PYTHON,
                 steps=50, seed=123, dry_run=False):
    require_compute()
    if steps < 1:
        raise ValueError('steps must be positive')
    out = Path(out).resolve()
    prepared, commands = build_commands(out, repo, model, python, steps, seed)
    if dry_run:
        return {'task': 'tiv2v', 'commands': commands}
    if (prepared['duration_seconds'] > PREFIX_SECONDS + 1e-9 or len(commands) != 1 or
            prepared['chunks'][0]['video_length'] > MAX_VIDEO_FRAMES or
            prepared['chunks'][0]['fps'] != OUTPUT_FPS):
        raise ValueError('New rendering requires a <=6.7-second prefix in one 24fps segment; prepare a new output')
    if not os.environ.get('SLURM_JOB_GPUS') and not os.environ.get('SLURM_STEP_GPUS') and not os.environ.get('SLURM_GPUS_ON_NODE'):
        raise RuntimeError('OmniWeaving requires a Slurm GPU allocation')
    for path in (Path(repo) / 'generate.py', Path(model) / 'config.json', out / 'step2_reference/refined.png'):
        if not path.is_file():
            raise FileNotFoundError(path)
    target = out / 'step3_final_video'
    target.mkdir(exist_ok=False)
    reference = out / 'step2_reference/refined.png'
    provenance = {'reference': str(reference),
                  'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
                  'reference_role': 'tiv2v reference conditioning; output first frame is not hard-locked',
                  'chunks': []}
    for i, (chunk, command) in enumerate(zip(prepared['chunks'], commands, strict=True)):
        prompt = command['argv'][command['argv'].index('--prompt') + 1]
        (target / f'chunk_{i:03d}_video_prompt.txt').write_text(prompt)
        provenance['chunks'].append({**chunk, 'sha256': hashlib.sha256(Path(chunk['path']).read_bytes()).hexdigest(),
                                     'video_prompt': str(target / f'chunk_{i:03d}_video_prompt.txt')})
    write_json(target / 'input_provenance.json', provenance)
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    env['PYTHONPATH'] = str(Path(repo).resolve()) + os.pathsep + env.get('PYTHONPATH', '')
    status = {'status': 'running', 'task': 'tiv2v', 'commands': commands, 'completed': []}
    try:
        for i, command in enumerate(commands):
            write_json(target / 'metadata.json', status)
            with (target / f'chunk_{i:03d}.log').open('w') as log:
                subprocess.run(command['argv'], cwd=Path(repo).resolve(), env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            if not Path(command['output']).is_file() or not Path(command['output']).stat().st_size:
                raise RuntimeError('OmniWeaving exited without a video')
            status['completed'].append(i)
        join_chunks([c['output'] for c in commands], prepared['chunks'], target / 'final.mp4', ffmpeg_binary())
        status['status'] = 'complete'
    except BaseException as exc:
        status.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(target / 'metadata.json', status)
    return status

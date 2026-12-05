#!/usr/bin/env python3
"""Code2RSI multimodal inputs -> generated PyBullet Python -> render -> verify -> revise."""
import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = os.environ.get('CODE2RSI_NUM_THREADS', '1')

from openai import OpenAI
from PIL import Image, ImageOps, ImageDraw

try:
    from .comparison import export_comparison
    from .inputs import resolve_inputs
    from .model_config import resolve_model, safe_error
    from .prompts import CODING_PROMPT, VERIFIER
except ImportError:
    from comparison import export_comparison
    from inputs import resolve_inputs
    from model_config import resolve_model, safe_error
    from prompts import CODING_PROMPT, VERIFIER

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from demo_pybullet.output_layout import DEFAULT_OUTPUT_ROOT, add_output_options, output_directory
from common.results import write_feedback
METHOD = 'nonrigid_pybullet'


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def image_part(image):
    buf = io.BytesIO()
    image = image.copy()
    image.thumbnail((1280, 1280))
    image.convert('RGB').save(buf, 'JPEG', quality=85)
    return dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()))


def contact_sheet(images):
    columns = min(3, len(images))
    result = Image.new('RGB', (columns * 424, ((len(images) + columns - 1) // columns) * 264), 'white')
    draw = ImageDraw.Draw(result)
    for i, (label, image) in enumerate(images):
        x, y = (i % columns) * 424, (i // columns) * 264
        result.paste(ImageOps.contain(image, (424, 240)), (x, y + 24))
        draw.text((x + 4, y + 4), label.encode('ascii', 'replace').decode()[:64], fill='black')
    return result


def chat(client, model, role, system, text, images, folder, api_log):
    (folder / f'{role}_prompt.md').write_text(f'# Model: {model}\n\n{system}\n\n{text}\n\n' +
                                            '\n'.join(label for label, _ in images))
    parts = [dict(type='text', text=text)]
    for label, image in images:
        parts.extend([dict(type='text', text=label), image_part(image)])
    options = dict(max_tokens=10240, extra_body={'thinking': {'type': 'disabled'}}) if model.startswith('deepseek') else dict(max_completion_tokens=10240)
    record = dict(requested_model=model, role=role)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(model=model, messages=[dict(role='system', content=system),
                                                  dict(role='user', content=parts)], **options)
        record.update(response_model=response.model, usage=response.usage.model_dump() if response.usage else None,
                      finish_reason=response.choices[0].finish_reason if response.choices else None)
        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError('model returned no text')
        if response.choices[0].finish_reason == 'length':
            raise RuntimeError('model response truncated at token limit')
        reply = response.choices[0].message.content
        (folder / f'{role}_reply.md').write_text(reply)
        return reply
    except Exception as exc:
        record['error'] = safe_error(exc)
        raise
    finally:
        record['elapsed_s'] = round(time.monotonic() - started, 3)
        with api_log.open('a') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def extract_code(reply):
    blocks = re.findall(r'```(?:python)?\s*\n(.*?)```', reply, re.S)
    if len(blocks) != 1:
        raise ValueError('return one complete Python code block')
    return blocks[0]


def prepare_output(out, overwrite, sources):
    out = Path(out).resolve()
    for source in sources:
        if source.is_relative_to(out):
            raise ValueError(f'input must be outside output directory: {source}')
    if out.exists() and any(out.iterdir()):
        info = out / 'run_info.json'
        if not overwrite:
            raise ValueError(f'output is not empty: {out}; choose --out or use --overwrite')
        if not info.is_file() or json.loads(info.read_text()).get('method') != METHOD:
            raise ValueError(f'refusing overwrite of unrecognized output directory: {out}')
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def execute_scene(folder, config, timeout):
    write_json(folder / 'render_config.json', config)
    command = [sys.executable, '-u', str(HERE / 'pybullet_backend.py'), '--code', str(folder / 'scene.py'),
               '--config', str(folder / 'render_config.json'), '--out', str(folder)]
    env = {k: v for k, v in os.environ.items()
           if not any(word in k.upper() for word in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))}
    with (folder / 'execution.log').open('w') as stream:
        process = subprocess.Popen(command, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if returncode:
        error_file = folder / 'execution_error.txt'
        detail = (error_file if error_file.is_file() else folder / 'execution.log').read_text()[-16000:]
        raise RuntimeError(f'PyBullet worker exited {returncode}:\n{detail}')
    expected = [folder / 'video.mp4', folder / 'physics.json']
    expected += [folder / f'frame_{k:04d}.png' for k in sorted({0, config['frames'] // 2, config['frames'] - 1})]
    for path in expected:
        if not path.is_file():
            raise RuntimeError(f'worker did not produce {path.name}')
    return json.loads((folder / 'physics.json').read_text())


def load_renders(folder, fps):
    images = []
    for path in sorted(folder.glob('frame_*.png')):
        index = int(path.stem.split('_')[1])
        with Image.open(path) as image:
            images.append((f'Simulation t={index/fps:.3f}s (frame {index})', image.convert('RGB').copy()))
    return images


def program_optimization_loop(args):
    manifest, references, code, sources = resolve_inputs(args)
    if args.no_llm and not code:
        raise ValueError('--no-llm requires --init-code-path containing a PyBullet build/update program')
    config = None if args.no_llm else resolve_model(args.model)
    model_dir = 'no-llm' if args.no_llm else re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)
    if model_dir in ('', '.', '..'):
        raise ValueError('invalid model name')
    out = prepare_output(output_directory(args, model_dir, METHOD, manifest['task_name']), args.overwrite, sources)
    info = dict(method=METHOD, interface='multimodal_world_program', model=None if args.no_llm else args.model,
                model_route=config.public_info() if config else None, inputs=manifest,
                rounds=args.rounds, status='running', output_dir=str(out))
    write_json(out / 'run_info.json', info)
    def progress(phase, rnd=None):
        write_json(out / 'progress.json', dict(phase=phase, round=rnd, updated=time.time()))
        print(f'[{args.model}/{manifest["task_name"]}] round={rnd} {phase}', flush=True)

    progress('preparing references')
    inp = out / 'inputs'
    inp.mkdir()
    write_json(inp / 'manifest.json', manifest)
    for i, (label, image) in enumerate(references):
        image.save(inp / f'reference_{i:03d}.png')
    if references:
        contact_sheet(references).save(out / 'target_keyframes.jpg')
    (inp / 'initial_code.py').write_text(code)
    (inp / 'coding_system.txt').write_text(CODING_PROMPT)
    (inp / 'verifier_system.txt').write_text(VERIFIER)
    render_config = {k: manifest[k] for k in ('frames', 'fps', 'width', 'height', 'assets_dir')}
    context = json.dumps(manifest, ensure_ascii=False, indent=2)
    log, renders, feedback, failure = [], [], 'Build the scene from the supplied Code2RSI inputs.', None
    client = None
    print(f'model={info["model"]} task={manifest["task_name"]}\nout={out}', flush=True)
    try:
        if config:
            client = OpenAI(api_key=config.api_key, base_url=config.base_url,
                            timeout=args.api_timeout, max_retries=args.api_retries)
        for rnd in range(1 if args.no_llm else args.rounds):
            folder = out / f'round_{rnd:02d}'
            folder.mkdir()
            row = dict(round=rnd, error=None, score=None, rendered=False)
            log.append(row)
            try:
                if client:
                    progress('waiting for coding agent API', rnd)
                    reply = chat(client, args.model, 'coding_agent', CODING_PROMPT,
                        f'Code2RSI inputs:\n{context}\nCurrent Python program:\n{code}\nFeedback:\n{feedback}',
                        references + renders, folder, out / 'api_calls.jsonl')
                    try:
                        code = extract_code(reply)
                    except ValueError as exc:
                        feedback = str(exc)
                        row.update(error=feedback, feedback=feedback)
                        feedback = write_feedback(folder, feedback, execution_ok=False, error=row['error'])
                        write_json(out / 'log.json', log)
                        continue
                (folder / 'scene.py').write_text(code)
                try:
                    progress('rendering', rnd)
                    physics = execute_scene(folder, render_config, args.execution_timeout)
                    renders = load_renders(folder, manifest['fps'])
                    row['rendered'] = True
                    contact_sheet(references + renders).save(folder / 'compare.jpg')
                    feedback = 'Rendered without LLM verification.'
                except Exception as exc:
                    renders = []
                    row['error'] = safe_error(exc)
                    feedback = f'Execution/rendering failed. Fix this error:\n{json.dumps(row["error"])}'
                feedback = write_feedback(folder, feedback, execution_ok=row['rendered'], error=row['error'])
                write_json(out / 'log.json', log)
                if row['rendered'] and client:
                    progress('waiting for verifier API', rnd)
                    samples = [physics['observations'][k] for k in physics['keyframes']]
                    feedback = chat(client, args.model, 'verifier', VERIFIER,
                        f'Code2RSI inputs:\n{context}\nPython program:\n{code}\n'
                        f'Representation: {physics["representation_notes"]}\nPhysical observations: {json.dumps(samples)}',
                        references + renders, folder, out / 'api_calls.jsonl')
                    match = re.search(r'SCORE:\s*\**(\d+(?:\.\d+)?)\s*/\s*10', feedback)
                    row['score'] = min(10., float(match.group(1))) if match else None
                row['feedback'] = feedback
                if row['rendered'] and client:
                    feedback = write_feedback(folder, feedback, execution_ok=True, score=row['score'])
                write_json(out / 'log.json', log)
                print(f'round={rnd} rendered={row["rendered"]} score={row["score"]}', flush=True)
                if row['score'] is not None and row['score'] >= args.stop_score:
                    break
            except Exception as exc:
                row['api_error'] = safe_error(exc)
                write_feedback(folder, str(row['api_error']), execution_ok=row['rendered'],
                               score=row['score'], error=row['api_error'])
                write_json(out / 'log.json', log)
                raise
    except Exception as exc:
        failure = safe_error(exc)
    finally:
        if client is not None:
            client.close()
    good = [row for row in log if row['rendered']]
    if good:
        progress('exporting best result')
        best = max(good, key=lambda row: (row['score'] if row['score'] is not None else -1, -row['round']))
        write_json(out / 'best.json', best)
        source = out / f'round_{best["round"]:02d}'
        for src, dst in [('video.mp4', 'simulated.mp4'), ('scene.py', 'scene_best.py'),
                         ('physics.json', 'physics.json'), ('soft_body_keyframes.npz', 'soft_body_keyframes.npz'),
                         ('compare.jpg', 'compare.jpg')]:
            if (source / src).is_file():
                shutil.copyfile(source / src, out / dst)
        print(f'best_round={best["round"]} -> {out / "simulated.mp4"}', flush=True)
        try:
            comparison = export_comparison(out, manifest)
            if comparison:
                print(f'-> {comparison}', flush=True)
        except Exception as exc:
            failure = failure or safe_error(exc)
    elif failure is None:
        failure = dict(type='RuntimeError', message='no successfully rendered round')
    info.update(status='failed' if failure else 'completed', completed_rounds=len(log), error=failure)
    write_json(out / 'run_info.json', info)
    progress(info['status'])
    if failure:
        write_json(out / 'error.json', failure)
    return int(failure is not None)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task-dir', type=Path, help='Code2RSI task directory: target image(s), description.txt, start.png, assets/')
    ap.add_argument('--data', type=Path, help='optional existing demo staged directory with color/<cam>/ and metadata.json')
    ap.add_argument('--task-name')
    ap.add_argument('--target-image-path', type=Path)
    ap.add_argument('--target-description')
    ap.add_argument('--init-image-path', type=Path)
    ap.add_argument('--init-code-path', type=Path)
    ap.add_argument('--assets-dir', type=Path)
    ap.add_argument('--target-video-path', type=Path, help='optional additional temporal reference')
    ap.add_argument('--description-file', type=Path)
    ap.add_argument('--text-only', action='store_true', help='explicit Code2RSI text-only mode')
    ap.add_argument('--out', '--output-dir', type=Path)
    ap.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    add_output_options(ap)
    ap.add_argument('--model', default='gpt-6-astra')
    ap.add_argument('--rounds', '--max-rounds', type=int, default=4)
    ap.add_argument('--frames', type=int, help='default 120, or staged metadata frame_num')
    ap.add_argument('--fps', type=float, help='default 30, or staged metadata fps')
    ap.add_argument('--width', type=int, default=848)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--reference-frames', type=int, default=6, help='maximum images per reference folder/video')
    ap.add_argument('--cam', type=int, default=0, help='camera for staged --data input')
    ap.add_argument('--no-llm', action='store_true', help='render an existing --init-code-path')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--stop-score', type=float, default=10)
    ap.add_argument('--api-timeout', type=float, default=240)
    ap.add_argument('--api-retries', type=int, default=1)
    ap.add_argument('--execution-timeout', type=float, default=300, help='seconds per generated program')
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    if (min(args.rounds, args.api_timeout, args.execution_timeout, args.reference_frames) <= 0
            or args.api_retries < 0 or not all(math.isfinite(v) for v in (args.api_timeout, args.execution_timeout))):
        ap.error('rounds/timeouts/reference-frames must be positive; retries nonnegative')
    if (args.frames is not None and args.frames < 1) or (args.fps is not None and (args.fps <= 0 or not math.isfinite(args.fps))):
        ap.error('frames and fps must be positive')
    if min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        ap.error('width/height must be positive even numbers')
    if not 0 <= args.stop_score <= 10:
        ap.error('stop-score must be in [0,10]')
    return program_optimization_loop(args)


if __name__ == '__main__':
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps(dict(error=safe_error(exc)), ensure_ascii=False), file=sys.stderr)
        sys.exit(1)

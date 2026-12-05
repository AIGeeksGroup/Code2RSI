import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageOps
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code2rsi'))
from common import read_json, write_json
from media import ffmpeg_binary
from api_gateway import summarize
from runtime import require_compute
from layout import output_rounds
from timeline import output_frames


def inspect_video(path, expected_count, expected_fps, ffmpeg):
    proc = subprocess.run([ffmpeg, '-hide_banner', '-nostdin', '-i', str(path), '-map', '0:v:0',
                           '-vf', 'scale=2:2', '-fps_mode', 'passthrough', '-f', 'rawvideo',
                           '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'], capture_output=True, check=True)
    count = len(proc.stdout) // 12
    description = proc.stderr.decode(errors='replace').split('Output #')[0]
    fps = float(re.search(r'(\d+(?:\.\d+)?) fps', description).group(1))
    if len(proc.stdout) % 12 or count != expected_count or abs(fps - expected_fps) > .001:
        raise RuntimeError(f'{path.name}: unexpected video timeline: {count} frames at {fps} fps')
    return {'frames': count, 'fps': fps, 'duration_seconds': count / fps, 'bytes': path.stat().st_size}


def snapshot(path, ffmpeg):
    raw = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-ss', '4.5', '-i', str(path),
                          '-frames:v', '1', '-vf', 'scale=480:270:force_original_aspect_ratio=decrease',
                          '-f', 'image2pipe', '-vcodec', 'png', '-threads', '1', 'pipe:1'],
                         check=True, capture_output=True).stdout
    return ImageOps.pad(Image.open(io.BytesIO(raw)).convert('RGB'), (480, 270), color='#141414')


def verify_case(folder, prepare_only=False):
    row = {'case_id': folder.parent.name if (folder / 'round.json').is_file() else folder.name, 'status': 'failed'}
    if (folder / 'round.json').is_file():
        row['round'] = folder.name
    ffmpeg = ffmpeg_binary()
    try:
        prepared = read_json(folder / 'prepared.json')
        case = read_json(folder / 'case.json')
        source_count, source_fps = case['num_frames'], case['fps']
        duration = source_count / source_fps
        final_count = output_frames(source_count, source_fps)
        if not 0 < duration <= 10 or abs(prepared['duration_seconds'] - duration) > 1e-9:
            raise RuntimeError('Prepared input timeline is inconsistent')
        if not prepare_only and read_json(folder / 'step3_final_video/metadata.json')['status'] != 'complete':
            raise RuntimeError('Rendering incomplete')
        if pq.ParquetFile(case['actions']).metadata.num_rows != source_count:
            raise RuntimeError('Action count differs from saved prefix')
        refined = folder / prepared['reference']
        if refined.read_bytes() != Path(case['keyframe_paths'][0]).read_bytes():
            raise RuntimeError('Refined image is not the exact supplied first frame')
        replay = folder / 'step1_replay/replay.mp4'
        final = folder / 'step3_final_video/final.mp4'
        row['replay'] = inspect_video(replay, source_count, source_fps, ffmpeg)
        row['reference'] = inspect_video(Path(case['reference']), source_count, source_fps, ffmpeg)
        if not prepare_only:
            row['final'] = inspect_video(final, final_count, 24, ffmpeg)
        row['refined_is_gt_first_frame'] = True
        row['world_sha256'] = hashlib.sha256((folder / 'step1_code/world.py').read_bytes()).hexdigest()
        if not prepare_only:
            row['final_path'] = str(final)
        panels = [('REFERENCE 4.5s', Path(case['reference'])), ('PIL ACTION REPLAY 4.5s', replay)]
        if not prepare_only:
            panels.append(('OMNIWEAVING 4.5s', final))
        sheet = Image.new('RGB', (480 * len(panels), 310), '#141414')
        draw = ImageDraw.Draw(sheet)
        for i, (title, path) in enumerate(panels):
            draw.text((i * 480 + 10, 10), title, fill='white')
            sheet.paste(snapshot(path, ffmpeg), (i * 480, 40))
        comparison = folder / ('replay_comparison.jpg' if prepare_only else 'comparison.jpg')
        sheet.save(comparison, quality=90)
        row['comparison'] = str(comparison)
        row['status'] = 'complete'
    except Exception as exc:
        row['error'] = str(exc)
    write_json(folder / ('preparation_validation.json' if prepare_only else 'validation.json'), row)
    return row


def main():
    require_compute()
    out = Path(sys.argv[1]).resolve()
    prepare_only = '--prepare-only' in sys.argv[2:]
    folders = [folder for case in sorted((out / 'cases').iterdir()) for folder in (output_rounds(case) or [case])]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda folder: verify_case(folder, prepare_only), folders))
    report = {'status': 'complete' if all(r['status'] == 'complete' for r in rows) else 'incomplete',
              'scope': 'saved_prefix_rounds',
              'cases': rows, 'api_usage': summarize(out)}
    write_json(out / ('preparation_report.json' if prepare_only else 'final_report.json'), report)
    if not prepare_only:
        batch = read_json(out / 'batch_status.json')
        batch['stage'] = 'render_complete' if report['status'] == 'complete' else 'render_incomplete'
        batch['validation'] = str(out / 'final_report.json')
        batch['api_usage'] = report['api_usage']
        write_json(out / 'batch_status.json', batch)
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

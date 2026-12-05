import hashlib
import json
import math
from pathlib import Path
import re

import imageio.v3 as iio
from PIL import Image

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
VIDEO_SUFFIXES = {'.mp4', '.mov', '.mkv', '.avi', '.webm'}


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', path.name)]


def select_indices(count, limit):
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [count - 1]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def open_image(path):
    with Image.open(path) as image:
        return image.convert('RGB').copy()


def media_images(path, label, limit):
    path = Path(path)
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        if not files:
            raise ValueError(f'no images in {path}')
        return [(f'{label}: {files[i].name}', open_image(files[i])) for i in select_indices(len(files), limit)]
    if path.suffix.lower() in VIDEO_SUFFIXES:
        meta = iio.immeta(path, plugin='FFMPEG')
        fps = float(meta.get('fps', 30))
        count = sum(1 for _ in iio.imiter(path, plugin='FFMPEG'))
        if not count:
            raise ValueError(f'empty video: {path}')
        selected = set(select_indices(count, limit))
        return [(f'{label}: {path.name}, frame {i}, t={i/fps:.3f}s', Image.fromarray(frame).convert('RGB'))
                for i, frame in enumerate(iio.imiter(path, plugin='FFMPEG')) if i in selected]
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f'unsupported reference media: {path}')
    return [(f'{label}: {path.name}', open_image(path))]


def resolve_inputs(args):
    task_dir = args.task_dir or args.data
    task_dir = task_dir.resolve() if task_dir else None
    target, initial = args.target_image_path, args.init_image_path
    video = args.target_video_path
    description, assets, code = args.target_description, args.assets_dir, args.init_code_path
    metadata = None
    staged = False
    if task_dir:
        if not task_dir.is_dir():
            raise FileNotFoundError(task_dir)
        if not description and (task_dir / 'description.txt').is_file():
            description = (task_dir / 'description.txt').read_text()
        if not initial and (task_dir / 'start.png').is_file():
            initial = task_dir / 'start.png'
        if not assets and (task_dir / 'assets').is_dir():
            assets = task_dir / 'assets'
        if not target and not video:
            for name in ('target.png', 'target.jpg', 'target.jpeg', 'target', 'target.mp4'):
                if (task_dir / name).exists():
                    target = task_dir / name
                    break
        if not target and not video and (task_dir / f'color/{args.cam}').is_dir():
            target = task_dir / f'color/{args.cam}'
            staged = True
            if (task_dir / 'metadata.json').is_file():
                metadata = json.loads((task_dir / 'metadata.json').read_text())
    if args.description_file:
        description = args.description_file.read_text()
    if args.text_only:
        target, initial, video = None, None, None
    if not any((description, target, video, initial)):
        raise ValueError('provide Code2RSI inputs via --task-dir or --target-image-path/--target-description')
    if assets and not assets.is_dir():
        raise FileNotFoundError(assets)
    source_paths = [Path(p).resolve() for p in (task_dir, target, video, initial, assets, code, args.description_file) if p]
    reference = []
    if initial:
        reference += media_images(initial, 'Initial reference', args.reference_frames)
    if target:
        reference += media_images(target, 'Target reference', args.reference_frames)
    if video:
        reference += media_images(video, 'Target video', args.reference_frames)
    fps = args.fps if args.fps is not None else (float(metadata['fps']) if metadata else 30.)
    frames = args.frames if args.frames is not None else (int(metadata['frame_num']) if metadata else 120)
    if frames < 1 or fps <= 0 or not math.isfinite(fps):
        raise ValueError('frame count and fps must be finite and positive')
    if staged:
        reference = [(f'{label} (staged video at {fps:g} fps)', image) for label, image in reference]
    inventory = sorted(str(p.relative_to(assets)) for p in assets.rglob('*') if p.is_file()) if assets else []
    name = args.task_name or (task_dir.name if task_dir else (Path(video or target).stem if video or target else 'task'))
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name)
    if not name or name in ('.', '..'):
        raise ValueError('invalid task name')
    initial_code = code.read_text() if code else ''
    manifest = dict(task_name=name, target_description=description or '',
                    target_image_path=str(Path(target).resolve()) if target else None,
                    target_video_path=str(Path(video).resolve()) if video else None,
                    init_image_path=str(Path(initial).resolve()) if initial else None,
                    init_code_path=str(code.resolve()) if code else None,
                    assets_dir=str(assets.resolve()) if assets else None, assets=inventory,
                    source_metadata=metadata, frames=frames, fps=fps,
                    width=args.width, height=args.height,
                    reference_labels=[label for label, _ in reference])
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    digest.update(initial_code.encode())
    for label, image in reference:
        digest.update(label.encode())
        digest.update(str(image.size).encode())
        digest.update(image.tobytes())
    manifest['input_sha256'] = digest.hexdigest()
    return manifest, reference, initial_code, source_paths

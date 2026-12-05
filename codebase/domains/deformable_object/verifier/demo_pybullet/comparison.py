"""Export real/reference (left) and best simulation (right), without rerunning a scene."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageOps

try:
    from .inputs import IMAGE_SUFFIXES, VIDEO_SUFFIXES, natural_key, open_image
except ImportError:
    from inputs import IMAGE_SUFFIXES, VIDEO_SUFFIXES, natural_key, open_image


def reference_frames(path, fps):
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        numbered = all(p.stem.isdigit() for p in files)
        for i, file in enumerate(files):
            yield (int(file.stem) if numbered else i) / fps, open_image(file)
    elif path.suffix.lower() in VIDEO_SUFFIXES:
        with imageio.get_reader(str(path), format='FFMPEG') as reader:
            video_fps = float(reader.get_meta_data()['fps'])
            for i, frame in enumerate(reader):
                yield i / video_fps, Image.fromarray(frame).convert('RGB')
    else:
        yield 0., open_image(path)


def export_comparison(out, manifest, simulation_path=None):
    source = manifest.get('target_video_path') or manifest.get('target_image_path') or manifest.get('init_image_path')
    if not source:
        return None
    out = Path(out)
    destination = out / 'comparison.mp4'
    temporary = out / 'comparison.tmp.mp4'
    try:
        with closing(reference_frames(Path(source), manifest['fps'])) as references, \
                imageio.get_reader(str(simulation_path or out / 'simulated.mp4'), format='FFMPEG') as simulation:
            current = next(references, None)
            if current is None:
                raise ValueError(f'empty reference: {source}')
            upcoming = next(references, None)
            fps = float(simulation.get_meta_data()['fps'])
            count = 0
            with imageio.get_writer(str(temporary), fps=fps, macro_block_size=1) as writer:
                for i, frame in enumerate(simulation):
                    while upcoming is not None and upcoming[0] <= i / fps + 1e-9:
                        current = upcoming
                        upcoming = next(references, None)
                    real = ImageOps.pad(current[1], (frame.shape[1], frame.shape[0]), color='black')
                    writer.append_data(np.concatenate((np.asarray(real), frame), axis=1))
                    count += 1
            if not count:
                raise ValueError('empty simulated.mp4')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    for out in args.output_dirs:
        manifest = json.loads((out / 'inputs' / 'manifest.json').read_text())
        result = export_comparison(out, manifest)
        print(result or f'{out}: no visual reference; skipped', flush=True)

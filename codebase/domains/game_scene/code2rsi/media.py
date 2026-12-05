import os
import shutil
import subprocess
from pathlib import Path


def ffmpeg_binary(value=None):
    value = value or os.environ.get('FFMPEG') or shutil.which('ffmpeg')
    if not value:
        import imageio_ffmpeg
        value = imageio_ffmpeg.get_ffmpeg_exe()
    return str(Path(value).resolve(strict=True))


def encode_frames(frames, path, fps, ffmpeg):
    frames = iter(frames)
    first = next(frames)
    width, height = first.size
    if width % 2 or height % 2:
        raise ValueError('yuv420p encoding requires even frame dimensions')
    args = [ffmpeg, '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-an',
            '-c:v', 'libx264', '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p', str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            def write(im):
                if im.mode != 'RGB' or im.size != first.size:
                    raise ValueError('render must return fixed-size RGB images')
                proc.stdin.write(im.tobytes())
            write(first)
            for im in frames:
                write(im)
            proc.stdin.close()
            error = proc.stderr.read().decode(errors='replace')
            if proc.wait():
                raise RuntimeError(f'ffmpeg failed: {error}')
        except BaseException:
            proc.kill()
            proc.wait()
            raise


def extract_first(reference, destination, ffmpeg):
    subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-n', '-i', str(reference),
                    '-frames:v', '1', '-threads', '1', str(destination)], check=True)


def prepare_condition(replay, output, source_frames, source_fps, fps, ffmpeg):
    import math
    count = math.ceil(source_frames * fps / source_fps)
    output.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, count, 161):
        valid = min(161, count - start)
        length = max(33, ((valid - 1 + 7) // 8) * 8 + 1)
        path = output / f'condition_{len(chunks):03d}.mp4'
        vf = (f'fps={fps}:start_time=0,trim=start_frame={start}:end_frame={start + valid},'
              f'setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=-1,setpts=N/({fps}*TB)')
        subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-n', '-i', str(replay),
                        '-vf', vf, '-frames:v', str(length), '-an', '-c:v', 'libx264',
                        '-r', str(fps), '-fps_mode', 'cfr',
                        '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p', str(path)], check=True)
        chunks.append({'path': str(path), 'start_frame': start, 'valid_frames': valid,
                       'video_length': length, 'fps': fps})
    return chunks


def join_chunks(videos, chunks, output, ffmpeg):
    if not chunks or len(videos) != len(chunks):
        raise ValueError('Expected one video per nonempty chunk list')
    rates = {chunk['fps'] for chunk in chunks}
    if len(rates) != 1 or next(iter(rates)) <= 0:
        raise ValueError('Chunks must share a positive target frame rate')
    fps = next(iter(rates))
    args = [ffmpeg, '-v', 'error', '-nostdin', '-n']
    for video in videos:
        args += ['-i', str(video)]
    filters = [f'[{i}:v]trim=end_frame={chunk["valid_frames"]},setpts=PTS-STARTPTS[v{i}]'
               for i, chunk in enumerate(chunks)]
    filters.append(''.join(f'[v{i}]' for i in range(len(chunks))) +
                   f'concat=n={len(chunks)}:v=1:a=0,setpts=N/({fps}*TB)[out]')
    args += ['-filter_complex', ';'.join(filters), '-map', '[out]', '-an', '-c:v', 'libx264',
             '-r', str(fps), '-fps_mode', 'cfr',
             '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '20', str(output)]
    subprocess.run(args, check=True)

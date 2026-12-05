import hashlib
import subprocess
from pathlib import Path
from common import digest, read_json, write_json
from media import ffmpeg_binary
from runtime import require_compute
from timeline import PREFIX_SECONDS, PREFIX_SCOPE, prefix_frames


def prepare_inputs(case, out):
    require_compute()
    if case.get('prepared_prefix'):
        if case.get('duration_seconds', 0) > PREFIX_SECONDS + 1e-9:
            raise ValueError('Prepared inputs exceed the new 6.7-second scope; use a fresh output directory')
        for name, expected in case.get('input_hashes', {}).items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError('Prepared prefix input changed')
        return case
    import pyarrow.parquet as pq
    out = Path(out).resolve()
    identity = digest(case)
    if (out / 'case.json').exists():
        stored = read_json(out / 'case.json')
        if stored['source_identity'] != identity:
            raise ValueError('Prefix inputs changed; use a new output directory')
        return prepare_inputs(stored, out)
    out.mkdir(parents=True, exist_ok=False)
    fps = case['fps']
    count = prefix_frames(fps, case['num_frames'])
    seconds = count / fps
    import pyarrow as pa
    batches = pq.ParquetFile(case['actions']).iter_batches(batch_size=count)
    first = next(batches, None)
    if first is None:
        raise ValueError('Empty action stream')
    table = pa.Table.from_batches([first]).slice(0, count)
    if len(table) != count:
        raise ValueError('Insufficient action rows for the configured prefix')
    pq.write_table(table, out / 'actions_raw.parquet')
    ffmpeg = ffmpeg_binary()
    reference = out / 'reference.mp4'
    subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-n', '-i', case['reference'],
                    '-t', str(seconds), '-frames:v', str(count), '-an', '-c:v', 'libx264',
                    '-crf', '0', '-threads', '2', '-pix_fmt', 'yuv420p', str(reference)], check=True)
    keyframes = []
    for i, t in enumerate((0, seconds * 0.45, seconds * 0.9)):
        path = out / f'frame_{i}.png'
        subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-n', '-ss', str(t),
                        '-i', case['reference'], '-frames:v', '1', '-threads', '1', str(path)], check=True)
        keyframes.append(str(path))
    files = [reference, out / 'actions_raw.parquet', *map(Path, keyframes)]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    result = {**case, 'reference': str(reference), 'actions': str(out / 'actions_raw.parquet'),
              'keyframe_paths': keyframes, 'input_hashes': hashes, 'num_frames': count,
              'duration_seconds': seconds, 'prepared_prefix': True, 'source_identity': identity,
              'prefix_scope': PREFIX_SCOPE, 'duration_limit_seconds': PREFIX_SECONDS,
              'source_reference': case['reference'], 'source_num_frames': case['num_frames'],
              'observation_times_seconds': [0, seconds * .45, seconds * .9]}
    write_json(out / 'case.json', result)
    return result

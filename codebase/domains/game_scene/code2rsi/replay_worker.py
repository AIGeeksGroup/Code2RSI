import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
from media import encode_frames


def load_world(path):
    spec = importlib.util.spec_from_file_location('nitro_generated_world', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.World


def state_json(state):
    if not isinstance(state, dict):
        raise ValueError('reset/step must return state dictionaries')
    return json.dumps(state, sort_keys=True, allow_nan=False)


def checked_image(world, size):
    image = world.render()
    if not isinstance(image, Image.Image) or image.mode != 'RGB' or image.size != tuple(size):
        raise ValueError('render must return a PIL RGB image at the manifest resolution')
    return image


def replay(world_type, actions, size, path, fps, ffmpeg):
    world = world_type()
    trajectory = [json.loads(state_json(world.reset()))]
    def frames():
        for action in actions:
            yield checked_image(world, size)
            trajectory.append(json.loads(state_json(world.step(action))))
    encode_frames(frames(), path, fps, ffmpeg)
    return trajectory


def probe(world_type, actions, size):
    world = world_type()
    initial = state_json(world.reset())
    first = checked_image(world, size).tobytes()
    hashes, states = [], []
    pure = first == checked_image(world, size).tobytes()
    for action in actions:
        frame = checked_image(world, size)
        hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        states.append(state_json(world.step(action)))
    reset_ok = initial == state_json(world.reset()) and first == checked_image(world, size).tobytes()
    deterministic = True
    for i, action in enumerate(actions):
        deterministic &= hashlib.sha256(checked_image(world, size).tobytes()).hexdigest() == hashes[i]
        deterministic &= state_json(world.step(action)) == states[i]
    checks = [
        ('full_action_rollout', True), ('rgb_frames', True), ('finite_state', True),
        ('reset_reproducible', reset_ok), ('deterministic_replay', deterministic),
        ('render_repeatable', pure), ('visible_motion', len(set(hashes)) > 1),
    ]
    return {'score': 100.0 * sum(ok for _, ok in checks) / len(checks),
            'metric': 'nitro_local_replay_contract', 'execution_ok': True,
            'all_checks_pass': all(ok for _, ok in checks),
            'checks': [{'name': name, 'ok': bool(ok)} for name, ok in checks],
            'physical_correctness': None, 'task_completed': None,
            'action_response_verified': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--world', type=Path, required=True)
    p.add_argument('--actions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--height', type=int, required=True)
    p.add_argument('--fps', type=float, required=True)
    p.add_argument('--expected-frames', type=int, required=True)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--ffmpeg')
    p.add_argument('--probe', action='store_true')
    args = p.parse_args()
    actions = pq.read_table(args.actions).to_pylist()
    if len(actions) != args.expected_frames:
        raise ValueError('Action rows do not match the manifest frame count')
    if args.max_frames:
        actions = actions[:args.max_frames]
    world_type = load_world(args.world)
    size = (args.width, args.height)
    if args.probe:
        result = probe(world_type, actions, size)
    else:
        trajectory = replay(world_type, actions, size, args.output / 'replay.mp4', args.fps, args.ffmpeg)
        (args.output / 'trajectory.json').write_text(json.dumps(trajectory, allow_nan=False))
        result = {'num_frames': len(actions), 'fps': args.fps, 'resolution': size,
                  'alignment': 'render state[t], then step(action[t]); trajectory has N+1 states'}
    (args.output / 'result.json').write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()

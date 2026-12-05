import shutil
from pathlib import Path
from bench import Bench
from common import digest, read_json, write_json, source_hash
from configuration import dependency_errors
from execution import experiment_lock
from harness_client import DeepSeekHarness


def generate(case, output, config, authorized=False):
    if not authorized:
        raise RuntimeError('Model calls are disabled; pass --allow-model-calls')
    errors = dependency_errors(config)
    if errors:
        raise RuntimeError('\n'.join(errors))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = digest({'case': case, 'config': config, 'source': source_hash()})
    with experiment_lock(output):
        path = output / 'generation-input.json'
        if path.exists() and read_json(path)['identity'] != identity:
            raise ValueError('Generation inputs changed')
        write_json(path, {'identity': identity})
        harness = DeepSeekHarness(config, output, authorized=True)
        record = Bench(config, output, harness, layout='single').cell(case, {'AGENTS.md': ''}, 1, 1, 'runs')
        if record['evaluation'].get('execution_ok') is False:
            raise RuntimeError('Generated world failed execution')
        source = output / record['directory'] / 'workspace/world.py'
        shutil.copyfile(source, output / 'world.py')
        write_json(output / 'generation.json', record)
    return output / 'world.py'

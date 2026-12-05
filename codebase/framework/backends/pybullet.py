"""Replay existing robot policies, or deformable scene code with its --no-llm option."""
import argparse
from framework.cli import run_script
from framework.utils.paths import ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=['robot', 'deformable_object'], required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    options = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    if args.domain == 'deformable_object' and '--no-llm' not in options and '--help' not in options:
        parser.error('Use --no-llm to replay a saved scene; generation belongs to framework.harness')
    script = {'robot': 'domains/robot/harness/replay.py', 'deformable_object': 'domains/deformable_object/verifier/main.py'}[args.domain]
    return run_script(ROOT / script, options)

if __name__ == '__main__':
    raise SystemExit(main())

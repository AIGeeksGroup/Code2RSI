import sys
from framework.cli import run_script
from framework.utils.paths import ROOT

def main():
    return run_script(ROOT / 'domains/task_driven_game/step2_play/replay.py', sys.argv[1:])

if __name__ == '__main__':
    raise SystemExit(main())

import sys
from framework.cli import run_script
from framework.utils.paths import ROOT

def main():
    return run_script(ROOT / 'domains/game_scene/main.py', ['--start-at', 'replay', '--stop-after', 'prepare', *sys.argv[1:]])

if __name__ == '__main__':
    raise SystemExit(main())

"""One command-line entry point for scene import, replay and physical tasks."""
from __future__ import annotations

import argparse
from importlib import import_module


COMMANDS = {
    "export": ("export_scene", "Export a Blender scene to animated USD (Blender Python)."),
    "replay": ("replay_scene", "Render a USD scene or a directory of scenes (Isaac Python)."),
    "simulate": ("run", "Execute an action trace with the cloth physics adapter (Isaac Python)."),
    "simulate-all": ("run_all", "Execute a registered batch of cloth tasks (Isaac Python)."),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n" + "\n".join(f"  {name:14} {help_text}" for name, (_, help_text) in COMMANDS.items())
        + "\n\nUse python -m isaac_sim <command> --help for command options.",
    )
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    module = import_module(f".{COMMANDS[args.command][0]}", __package__)
    return module.main(args.args) or 0


if __name__ == "__main__":
    raise SystemExit(main())

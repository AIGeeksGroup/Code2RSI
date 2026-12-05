"""Step 2: gray-render first frame + prompt -> refined photoreal image.

Standalone:
    python -m framework.generators.image_refine \
      --all-file-path <results>/batch_001_first_w
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path

from framework.generators.image_api import DEFAULT_MODEL, DEFAULT_SIZE, load_api_config, refine_image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework.utils.debug import checkpoint
from framework.utils.paths import (
    DEFAULT_RESULTS_ROOT,
)


STEP_NAME = "step2_refine_image"
STEP1_NAME = "step1"


def main() -> int:
    from framework.cli import require_compute
    require_compute()
    args = _parse_args()
    if not args.allow_model_calls:
        raise RuntimeError("Image API calls are disabled; pass --allow-model-calls.")
    all_file_dir = Path(args.all_file_path).expanduser() if args.all_file_path else None
    default_run_dir = all_file_dir or DEFAULT_RESULTS_ROOT / "default"
    first_frame_path = _resolve_first_frame(args, all_file_dir, default_run_dir)
    output_dir = _resolve_output_dir(args, all_file_dir, first_frame_path, default_run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt = _read_prompt(
        args, _default_prompt_file(args, all_file_dir, first_frame_path, default_run_dir)
    )
    refined_path = output_dir / "refined.png"
    first_frame_size = _image_size_or_none(first_frame_path)
    resolved_size = _resolved_metadata_size(args.size, first_frame_size)

    api_cfg = load_api_config(args.config, args.model)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "first_frame_path": str(first_frame_path),
        "first_frame_size": list(first_frame_size) if first_frame_size else None,
        "model": api_cfg.model,
        "api_base": api_cfg.api_base,
        "size": resolved_size,
        "size_arg": args.size,
        "refined_image_path": str(refined_path),
        "refined_image_size": None,
        "status": "not_started",
        "error": None,
    }
    checkpoint(
        "step2", "api_config_ready", debug=args.debug,
        model=api_cfg.model, api_base=api_cfg.api_base, first_frame_path=str(first_frame_path),
    )
    with (output_dir / "image_call.json").open("x") as receipt:
        json.dump({"status": "reserved", "model": api_cfg.model}, receipt)
    try:
        image_bytes = refine_image(
            prompt, first_frame_path, api_cfg, size=args.size, timeout=args.timeout, authorized=True
        )
        checkpoint(
            "step2", "image_received", debug=args.debug,
            bytes=len(image_bytes), refined_path=str(refined_path),
        )
        refined_path.write_bytes(image_bytes)
        refined_image_size = _image_size_or_none(refined_path)
        metadata["refined_image_size"] = (
            list(refined_image_size) if refined_image_size else None
        )
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        _write_metadata(output_dir, metadata)
        raise

    metadata["status"] = "success"
    _write_metadata(output_dir, metadata)
    print(f"[step2] refined image: {refined_path}")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-file-path",
        "--all_file_path",
        dest="all_file_path",
        help="Run directory containing step1/, step2_refine_image/, step3_final_video/.",
    )
    parser.add_argument("--first-frame", help="Step 1 first_frame.png path.")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", help="Scene text prompt.")
    prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 prompt file.")
    parser.add_argument(
        "--output-dir",
        help="Step output directory. Used only when --all-file-path is not set.",
    )
    parser.add_argument("--config", help="Optional config/env/json/yaml/toml file.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument(
        "--size",
        default=DEFAULT_SIZE,
        help=(
            "OpenAI images.edit output size; default tries the first-frame size, "
            "then the nearest common aspect ratio."
        ),
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--debug",
        action="store_true",
        default=os.getenv("PIPELINE_DEBUG") == "1",
        help="Drop into pdb at each intermediate checkpoint (also via PIPELINE_DEBUG=1).",
    )
    return parser.parse_args()


def _read_prompt(args: argparse.Namespace, default_prompt_file: Path) -> str:
    if args.prompt:
        return args.prompt.strip()
    return default_prompt_file.read_text(encoding="utf-8").strip()


def _resolve_first_frame(
    args: argparse.Namespace, all_file_dir: Path | None, default_run_dir: Path
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP1_NAME / "first_frame.png"
    if args.first_frame:
        return Path(args.first_frame).expanduser()
    if args.prompt_file:
        sibling_first_frame = Path(args.prompt_file).expanduser().parent / "first_frame.png"
        if sibling_first_frame.exists():
            return sibling_first_frame
    return default_run_dir / STEP1_NAME / "first_frame.png"


def _resolve_output_dir(
    args: argparse.Namespace,
    all_file_dir: Path | None,
    first_frame_path: Path,
    default_run_dir: Path,
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP_NAME
    if args.output_dir:
        return Path(args.output_dir).expanduser()
    inferred_run_dir = _infer_run_dir_from_step1_output(first_frame_path)
    if inferred_run_dir is None and args.prompt_file:
        inferred_run_dir = _infer_run_dir_from_step1_output(Path(args.prompt_file))
    return (inferred_run_dir or default_run_dir) / STEP_NAME


def _default_prompt_file(
    args: argparse.Namespace,
    all_file_dir: Path | None,
    first_frame_path: Path,
    default_run_dir: Path,
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP1_NAME / "prompt.txt"
    if args.prompt_file:
        return Path(args.prompt_file).expanduser()
    sibling_prompt = first_frame_path.parent / "prompt.txt"
    if sibling_prompt.exists():
        return sibling_prompt
    first_choice = default_run_dir / STEP1_NAME / "prompt.txt"
    if first_choice.exists():
        return first_choice
    return sibling_prompt


def _infer_run_dir_from_step1_output(path: Path) -> Path | None:
    path = path.expanduser()
    if path.name not in {"first_frame.png", "prompt.txt"}:
        return None
    if path.parent.name != STEP1_NAME:
        return None
    return path.parent.parent


def _image_size_or_none(path: Path) -> tuple[int, int] | None:
    from PIL import Image
    try:
        with Image.open(path) as image:
            return image.size
    except OSError:
        return None


def _resolved_metadata_size(size: str, first_frame_size: tuple[int, int] | None) -> str:
    if size.strip().lower() in {"match-first-frame", "match", "source", "same"}:
        if first_frame_size:
            width, height = first_frame_size
            return f"{width}x{height}"
    return size


def _write_metadata(output_dir: Path, metadata: dict) -> None:
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())

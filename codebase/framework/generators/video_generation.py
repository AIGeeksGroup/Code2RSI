"""Video generation from a structure video, prompt and optional reference image.
Standalone:
    python -m framework.generators.video_generation \
      --all-file-path <results>/batch_001_first_w
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework.utils.debug import checkpoint
from framework.utils.paths import (
    APPTAINER_BIND_ROOT,
    APPTAINER_IMAGE,
    DEFAULT_OMNIWEAVING_MODEL_PATH,
    DEFAULT_OMNIWEAVING_REPO,
    DEFAULT_RESULTS_ROOT,
    HF_HOME,
    OMNIWEAVING_PYTHON,
)


STEP_NAME = "step3_final_video"
STEP1_NAME = "step1"
STEP2_NAME = "step2_refine_image"
DEFAULT_MODEL_PATH = DEFAULT_OMNIWEAVING_MODEL_PATH


def main() -> int:
    from framework.cli import require_compute
    require_compute()
    args = _parse_args()
    all_file_dir = Path(args.all_file_path).expanduser() if args.all_file_path else None
    default_run_dir = all_file_dir or DEFAULT_RESULTS_ROOT / "default"
    gray_video = _resolve_gray_video(args, all_file_dir, default_run_dir)
    refined_image = _resolve_refined_image(args, all_file_dir, default_run_dir)
    output_dir = _resolve_output_dir(
        args, all_file_dir, gray_video, refined_image, default_run_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_video = output_dir / "final.mp4"

    prompt = _read_prompt(
        args, _resolve_prompt_file(args, all_file_dir, gray_video, default_run_dir)
    )

    _check_exists("OmniWeaving repo", Path(args.omniweaving_repo) / "generate.py")
    _check_exists("assembled model pipeline", Path(args.model_path) / "config.json")
    _check_exists("gray condition video", gray_video)
    if refined_image is not None:
        _check_exists("refined reference image", refined_image)

    video_length = args.video_length
    if video_length is None:
        video_length = _detect_video_frame_count(gray_video)

    if not 33 <= video_length <= 161 or (video_length - 1) % 8:
        raise ValueError("OmniWeaving needs 33..161 frames, aligned to 8k+1")
    if args.fps < 1 or args.steps < 1:
        raise ValueError("fps and steps must be positive")
    if not args.dry_run and not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "SLURM_GPUS_ON_NODE")):
        raise RuntimeError("OmniWeaving requires a Slurm GPU allocation")
    cmd = _build_command(args, prompt, gray_video, refined_image, out_video, video_length)
    shell_cmd = _wrap_launcher(cmd, args)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "gray_video": str(gray_video),
        "refined_image": str(refined_image) if refined_image else None,
        "task": "tiv2v" if refined_image else "editing",
        "launcher": args.launcher,
        "output_video": str(out_video),
        "video_length": video_length,
        "video_length_source": "explicit" if args.video_length is not None else "input_video",
        "command": shell_cmd,
        "status": "not_started",
        "error": None,
    }
    _write_metadata(output_dir, metadata)
    checkpoint("step3", "command_ready", debug=args.debug, command=shell_cmd)

    if args.dry_run:
        metadata["status"] = "dry_run"
        _write_metadata(output_dir, metadata)
        print("[step3] dry run, command not executed:")
        print(shell_cmd)
        return 0

    if out_video.exists():
        raise RuntimeError(f"Refusing to overwrite existing final video: {out_video}")
    print("[step3] running:", shell_cmd)
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env["PYTHONPATH"] = str(args.omniweaving_repo) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("HF_HOME", str(HF_HOME))
    if args.launcher == "apptainer":
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
        env.setdefault("TRITON_LIBCUDA_PATH", "/.singularity.d/libs")
    else:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        env.setdefault("LOCAL_RANK", "0")
        env.setdefault("WORLD_SIZE", "1")
        env.setdefault("RANK", "0")
    try:
        subprocess.run(["bash", "-lc", shell_cmd], check=True, env=env)
    except subprocess.CalledProcessError as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"generate.py exited with code {exc.returncode}"
        _write_metadata(output_dir, metadata)
        raise
    checkpoint("step3", "generation_subprocess_done", debug=args.debug, out_video=str(out_video))

    if not out_video.exists() or out_video.stat().st_size == 0:
        metadata["status"] = "failed"
        metadata["error"] = f"Missing output video: {out_video}"
        _write_metadata(output_dir, metadata)
        raise RuntimeError(metadata["error"])

    metadata["status"] = "success"
    _write_metadata(output_dir, metadata)
    print(f"[step3] final video: {out_video}")
    return 0


def _build_command(
    args: argparse.Namespace,
    prompt: str,
    gray_video: Path,
    refined_image: Path | None,
    out_video: Path,
    video_length: int,
) -> list[str]:
    task = "tiv2v" if refined_image is not None else "editing"
    cmd = [
        _container_path(Path(args.omniweaving_repo) / "generate.py"),
        "--task", task,
        "--model_path", _container_path(args.model_path),
        "--prompt", prompt,
        "--condition_video_paths", _container_path(gray_video),
        "--output_path", _container_path(out_video),
        "--video_length", str(video_length),
        "--fps", str(args.fps),
        "--num_inference_steps", str(args.steps),
        "--total_steps", str(args.steps),
        "--aspect_ratio", args.aspect_ratio,
        "--dtype", args.dtype,
        "--seed", str(args.seed),
        "--offloading", "true",
        "--group_offloading", "false",
        "--overlap_group_offloading", "false",
        "--save_generation_config", "true",
    ]
    if refined_image is not None:
        cmd.extend(["--ref_image_paths", _container_path(refined_image)])
    return cmd


def _container_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def _wrap_launcher(cmd: list[str], args: argparse.Namespace) -> str:
    quoted = " ".join(shlex.quote(part) for part in cmd)
    repo = shlex.quote(_container_path(args.omniweaving_repo))

    if args.launcher == "conda":
        return (
            f"cd {repo} && "
            f'source "$(conda info --base)/etc/profile.d/conda.sh" && '
            f"conda activate {shlex.quote(args.conda_env)} && python {quoted}"
        )

    if args.launcher == "direct":
        return f"cd {repo} && {shlex.quote(str(args.omniweaving_python))} {quoted}"

    bind = shlex.quote(f"{args.bind_root}:{args.bind_root}")
    return (
        f"cd {repo} && "
        f"apptainer exec --nv -B {bind} {shlex.quote(str(args.apptainer_image))} "
        f"{shlex.quote(str(args.omniweaving_python))} "
        f"-m torch.distributed.run --standalone "
        f"--nproc_per_node={int(args.nproc_per_node)} {quoted}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-file-path",
        "--all_file_path",
        dest="all_file_path",
        help=(
            "Run directory containing step1/ and step2_refine_image/. "
            "When set, paths resolve under it and output goes to step3_final_video/."
        ),
    )
    parser.add_argument("--gray-video", help="Step 1 gray.mp4 path.")
    parser.add_argument(
        "--refined-image",
        default=None,
        help="Step 2 output image. Pass an empty string to run video-only 'editing' task.",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", help="Scene/edit text prompt.")
    prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 prompt file.")
    parser.add_argument(
        "--output-dir",
        help="Step output directory. Used only when --all-file-path is not set.",
    )
    parser.add_argument("--omniweaving-repo", default=str(DEFAULT_OMNIWEAVING_REPO))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--launcher",
        choices=("apptainer", "conda", "direct"),
        default=os.getenv("OMNIWEAVING_LAUNCHER", "apptainer"),
        help=(
            "How to start generate.py. apptainer: this cluster's container + "
            "torch.distributed.run (default). conda: the original single-node "
            "setup. direct: plain python, for a machine with the deps installed."
        ),
    )
    parser.add_argument("--apptainer-image", default=str(APPTAINER_IMAGE))
    parser.add_argument("--omniweaving-python", default=str(OMNIWEAVING_PYTHON))
    parser.add_argument("--bind-root", default=str(APPTAINER_BIND_ROOT))
    parser.add_argument("--nproc-per-node", type=int, default=int(os.getenv("NPROC_PER_NODE", "1")))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the command (and write metadata), but do not run it.",
    )
    parser.add_argument("--conda-env", default=os.getenv("VIDEOCOCO_CONDA_ENV", "videococo"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--video-length",
        type=int,
        default=None,
        help="Output frame count. Defaults to the input gray video's frame count.",
    )
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=123)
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
    text = default_prompt_file.read_text(encoding="utf-8").strip()
    return text.split("--resolution", 1)[0].strip()


def _resolve_gray_video(
    args: argparse.Namespace, all_file_dir: Path | None, default_run_dir: Path
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP1_NAME / "gray.mp4"
    if args.gray_video:
        return Path(args.gray_video).expanduser()
    return default_run_dir / STEP1_NAME / "gray.mp4"


def _resolve_refined_image(
    args: argparse.Namespace, all_file_dir: Path | None, default_run_dir: Path
) -> Path | None:
    if all_file_dir:
        return all_file_dir / STEP2_NAME / "refined.png"
    if args.refined_image == "":
        return None
    if args.refined_image is not None:
        return Path(args.refined_image).expanduser()
    return default_run_dir / STEP2_NAME / "refined.png"


def _resolve_prompt_file(
    args: argparse.Namespace,
    all_file_dir: Path | None,
    gray_video: Path,
    default_run_dir: Path,
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP1_NAME / "prompt.txt"
    if args.prompt_file:
        return Path(args.prompt_file).expanduser()
    sibling_prompt = gray_video.parent / "prompt.txt"
    if sibling_prompt.exists():
        return sibling_prompt
    first_choice = default_run_dir / STEP1_NAME / "prompt.txt"
    if first_choice.exists():
        return first_choice
    return sibling_prompt


def _resolve_output_dir(
    args: argparse.Namespace,
    all_file_dir: Path | None,
    gray_video: Path,
    refined_image: Path | None,
    default_run_dir: Path,
) -> Path:
    if all_file_dir:
        return all_file_dir / STEP_NAME
    if args.output_dir:
        return Path(args.output_dir).expanduser()
    for path in (gray_video, refined_image, Path(args.prompt_file) if args.prompt_file else None):
        if path is None:
            continue
        inferred_run_dir = _infer_run_dir_from_step_output(path)
        if inferred_run_dir is not None:
            return inferred_run_dir / STEP_NAME
    return default_run_dir / STEP_NAME


def _infer_run_dir_from_step_output(path: Path) -> Path | None:
    path = path.expanduser()
    if path.name in {"gray.mp4", "prompt.txt"} and path.parent.name == STEP1_NAME:
        return path.parent.parent
    if path.name == "refined.png" and path.parent.name == STEP2_NAME:
        return path.parent.parent
    return None


def _check_exists(label: str, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _detect_video_frame_count(video_path: Path) -> int:
    cv2_error: Exception | None = None
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        if frame_count > 0:
            return frame_count
    except Exception as exc:
        cv2_error = exc

    sidecar = _frame_count_from_step1_metadata(video_path)
    if sidecar:
        return sidecar

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Could not infer --video-length from the input video with OpenCV, "
            "and ffprobe is not installed. Pass --video-length explicitly."
        ) from (cv2_error or exc)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Could not infer --video-length from input video: {video_path}"
        ) from exc

    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in input video: {video_path}")

    stream = streams[0]
    for key in ("nb_read_frames", "nb_frames"):
        value = stream.get(key)
        if value and value != "N/A":
            frame_count = int(value)
            if frame_count > 0:
                return frame_count

    raise RuntimeError(
        f"Could not infer frame count from input video: {video_path}. "
        "Pass --video-length explicitly."
    )


def _frame_count_from_step1_metadata(video_path: Path) -> int | None:
    sidecar = video_path.parent / "render_metadata.json"
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        start, end = int(data["start_frame"]), int(data["end_frame"])
    except Exception:
        return None
    count = end - start + 1
    return count if count > 0 else None


def _write_metadata(output_dir: Path, metadata: dict) -> None:
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())

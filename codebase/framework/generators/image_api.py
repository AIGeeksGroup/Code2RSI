from __future__ import annotations

import base64
import json
import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework.utils.models import ApiConfig, DEFAULT_API_BASE
from framework.utils.models import load_api_config as _load_api_config


DEFAULT_MODEL = ""
DEFAULT_SIZE = "match-first-frame"
COMMON_SIZES = (
    "1536x864",
    "1280x720",
    "1024x576",
    "1920x1080",
    "1792x1024",
    "1536x1024",
    "1024x1024",
    "1024x1536",
    "1024x1792",
    "720x1280",
    "576x1024",
    "1080x1920",
)

REFINE_INSTRUCTION = """{prompt}

Refinement instructions:
Colorize and refine this gray scene into a realistic, full-color photograph of
the scene described above. Apply natural, clearly visible colors and believable
materials to both the subjects and the entire environment, with natural daylight,
surface detail, shadows, and reflections. Replace the gray clay appearance;
the input's gray tones are placeholders, not the desired colors or lighting.

Keep the first frame's camera viewpoint, framing, composition, subject positions,
and overall subject scale relative to the full image width and height.
Measure that scale across each whole subject rather than one component.
Treat the parts belonging to one subject as one coherent subject spanning their
combined image-space extent; do not shrink it to the size of a single part.
Preserve the outermost visible extent of the complete subject, its pose, and its
spatial relationship to the environment and any reflection. Do not turn a large
foreground subject into a small distant one, zoom out, or reframe the scene.
Use the simplified shapes only as a rough structural guide:
resolve them into coherent real-world subjects with natural forms and fine detail,
correcting coarse or artificial geometry where needed. The text describes what
the subjects are; the image guides where they are. Preserve the scene layout
while making its subjects and surroundings look naturally colored and real."""

####!!optional
TEMPORAL_REFERENCE_INSTRUCTION = """Input images are three chronological frames of the SAME gray animation.
Image 1 is the first frame and the ONLY frame to colorize and refine for output.
Images 2 and 3 are later frames, supplied only to understand which
coarse parts belong to each complete subject and how that subject moves.
Use their temporal continuity to recognize the whole subject, including thin or
separated parts. Keep the output's camera, subject position, pose, scale, and
reflection at image 1's instant; do not copy or average later positions or poses.
Return ONE full-color image of the first frame, with no collage, extra subjects,
motion trails, or reference panels."""


def build_refine_prompt(prompt: str, *, temporal_references: bool = False) -> str:
    text = REFINE_INSTRUCTION.format(prompt=prompt.strip())
    if temporal_references:
        text += "\n\n" + TEMPORAL_REFERENCE_INSTRUCTION
    return text


def load_api_config(config_path: str | Path | None, model: str | None) -> ApiConfig:
    return _load_api_config(
        config_path,
        model,
        default_model=DEFAULT_MODEL,
        model_env_vars=("STEP2_MODEL", "OPENAI_IMAGE_MODEL"),
        model_config_keys=("step2_model", "openai_image_model"),
    )


def refine_image(
    prompt: str,
    first_frame_path: str | Path,
    cfg: ApiConfig,
    size: str = DEFAULT_SIZE,
    timeout: int = 300,
    *, authorized: bool = False,
) -> bytes:
    if not authorized:
        raise RuntimeError("Image API calls are disabled; enable them with --allow-model-calls")
    import requests
    if not cfg.api_key:
        raise RuntimeError(
            f"{cfg.api_key_env} was not found in the environment, configs/providers.local.toml "
            f"or --config (endpoint {cfg.provider!r}, see configs/providers.toml)."
        )
    first_frame_path = Path(first_frame_path)
    if not first_frame_path.exists():
        raise FileNotFoundError(f"First frame image not found: {first_frame_path}")

    endpoint = cfg.api_base.rstrip("/") + "/images/edits"
    edit_prompt = REFINE_INSTRUCTION.format(prompt=prompt.strip())
    first_frame_size = _image_size(first_frame_path)
    request_size = _resolve_size(size, first_frame_size)
    resp = _request_image_edit(
        endpoint, cfg, edit_prompt, first_frame_path, request_size, timeout
    )
    if not resp.ok and request_size != "auto" and _looks_like_size_error(resp):
        for fallback_size in _nearest_common_sizes(first_frame_size, skip=request_size):
            resp = _request_image_edit(
                endpoint, cfg, edit_prompt, first_frame_path, fallback_size, timeout
            )
            if resp.ok or not _looks_like_size_error(resp):
                break
    if not resp.ok:
        raise RuntimeError(f"Image edit request failed: HTTP {resp.status_code}: {resp.text}")

    data = resp.json()
    item = data["data"][0]
    if "b64_json" in item:
        return base64.b64decode(item["b64_json"])
    if "url" in item:
        image_resp = requests.get(item["url"], timeout=timeout)
        image_resp.raise_for_status()
        return image_resp.content
    raise RuntimeError(f"Unexpected image edit response shape: {json.dumps(data)[:500]}")


def _request_image_edit(
    endpoint: str,
    cfg: ApiConfig,
    edit_prompt: str,
    first_frame_path: Path,
    request_size: str,
    timeout: int,
) -> requests.Response:
    import requests
    with first_frame_path.open("rb") as image_file:
        return requests.post(endpoint,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            data={"model": cfg.model, "prompt": edit_prompt, "size": request_size, "n": 1},
            files={"image": (first_frame_path.name, image_file, "image/png")}, timeout=timeout)


def _looks_like_size_error(resp: requests.Response) -> bool:
    if resp.status_code != 400:
        return False
    return "size" in resp.text.lower()


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def _resolve_size(size: str, first_frame_size: tuple[int, int]) -> str:
    normalized = size.strip().lower()
    if normalized in {"match-first-frame", "match", "source", "same"}:
        width, height = first_frame_size
        return f"{width}x{height}"
    return normalized if normalized == "auto" else size


def _nearest_common_sizes(
    source_size: tuple[int, int], skip: str | None = None
) -> list[str]:
    source_ratio = source_size[0] / source_size[1]
    return sorted(
        (size for size in COMMON_SIZES if size != skip),
        key=lambda size: abs(_aspect_ratio(size) - source_ratio),
    )


def _aspect_ratio(size: str) -> float:
    width, height = _parse_size(size)
    return width / height


def _parse_size(size: str) -> tuple[int, int] | None:
    parts = size.split("x", 1)
    if len(parts) != 2:
        return None
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height

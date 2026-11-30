"""USD scene inputs and playback timing, independent of Isaac Sim imports."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


USD_SUFFIXES = (".usdc", ".usda", ".usd")


@dataclass(frozen=True)
class SceneCase:
    name: str
    scene_path: Path
    metadata: dict[str, Any]


def load_scene(path: Path, *, name: str | None = None) -> SceneCase:
    """Accept one USD file or a scene directory with an optional manifest.json."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    default_name = path.name if path.is_dir() else path.stem
    directory = path if path.is_dir() else path.parent
    manifest = directory / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    if path.is_dir():
        if "scene" in metadata:
            path = directory / metadata["scene"]
        else:
            candidates = [directory / f"scene{suffix}" for suffix in USD_SUFFIXES]
            matches = [candidate for candidate in candidates if candidate.is_file()]
            if len(matches) != 1:
                raise ValueError(f"Expected one scene.usd/usda/usdc in {directory}, found {len(matches)}")
            path = matches[0]
    if path.suffix.lower() not in USD_SUFFIXES:
        raise ValueError(f"Expected a USD scene, got {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return SceneCase(name or str(metadata.get("case") or default_name), path.resolve(), metadata)


def discover_scenes(root: Path, names: list[str] | tuple[str, ...] | None = None) -> list[SceneCase]:
    """Load selected case directories, or discover directories containing USD scenes."""
    root = Path(root)
    if names is None:
        names = [p.name for p in sorted(root.iterdir()) if p.is_dir() and (
            (p / "manifest.json").is_file() or any((p / f"scene{s}").is_file() for s in USD_SUFFIXES)
        )]
    if not names:
        raise ValueError(f"No USD scene cases found in {root}")
    if len(set(names)) != len(names):
        raise ValueError("Each case must be selected once")
    cases = []
    for name in names:
        if not name or name in (".", "..") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Expected a case directory name, got {name!r}")
        cases.append(load_scene(root / name, name=name))
    return cases


@dataclass(frozen=True)
class Playback:
    fps: float
    start: int
    end: int
    time_codes_per_second: float

    def seconds(self, frame: int) -> float:
        # Timeline seconds map to USD time codes, regardless of video FPS.
        return frame / self.time_codes_per_second


def playback_for(stage, metadata, *, fps=None, start=None, end=None) -> Playback:
    tcps = float(stage.GetTimeCodesPerSecond())
    fps = float(fps if fps is not None else metadata.get("fps", stage.GetFramesPerSecond()))
    if not all(math.isfinite(v) and v > 0 for v in (tcps, fps)):
        raise ValueError("FPS and USD timeCodesPerSecond must be positive and finite")
    bounds = [start if start is not None else metadata.get("frame_start", stage.GetStartTimeCode()),
              end if end is not None else metadata.get("frame_end", stage.GetEndTimeCode())]
    if any(not math.isfinite(float(v)) or float(v) != int(v) for v in bounds):
        raise ValueError("Playback frame bounds must be integers")
    start, end = map(int, bounds)
    if end < start:
        raise ValueError("frame_end must be at least frame_start")
    return Playback(fps, start, end, tcps)

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np


class VideoRecorder:
    def __init__(self, path: Path, *, fps: int = 30) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=None,
        )
        self.frame_count = 0

    def add(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)
        self.frame_count += 1

    def hold(self, frame: np.ndarray, frames: int = 15) -> None:
        for _ in range(frames):
            self.add(frame)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> "VideoRecorder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


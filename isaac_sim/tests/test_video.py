"""Offline tests cover encoding and lifecycle, not Isaac rendering."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from isaac_sim.contract import cases_for_method
from isaac_sim.runner import replay
from isaac_sim.video import VideoWriter


class VideoTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_mp4_encoding(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.mp4"
            writer = VideoWriter(path, 30, (64, 48))
            try:
                for i in range(10):
                    frame = np.zeros((48, 64, 4), dtype=np.uint8)
                    frame[:, i:i+8, :3] = (30, 180, 230)
                    frame[:, :, 3] = 255
                    writer.append(frame)
                writer.finish()
            finally:
                writer.finish(publish=False)
            result = subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,nb_frames",
                "-of", "json", str(path)], capture_output=True, text=True, check=True)
            stream = json.loads(result.stdout)["streams"][0]
            self.assertEqual((stream["codec_name"], stream["width"], stream["height"], stream["nb_frames"]),
                             ("h264", 64, 48, "10"))
            self.assertFalse(writer.pending.exists())

    def test_video_finalized_before_kit_shutdown(self):
        events = []
        case = cases_for_method("gpt6_astra_final")[0]
        class Backend:
            def reset(self, *args): events.append("reset")
            def start_video(self, *args): events.append("start")
            def step(self, command): return {}
            def capture_video(self, state): events.append("capture")
            def finish_video(self): events.append("finish")
            def close(self): events.append("close")
        with tempfile.TemporaryDirectory() as directory:
            replay(case, Backend(), Path(directory), record_video=True)
        self.assertEqual(events[:2], ["reset", "start"])
        self.assertEqual(events.count("capture"), len(case.states))
        self.assertEqual(events[-2:], ["finish", "close"])

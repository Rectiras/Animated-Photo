"""
exporter.py
-----------
Composites multiple animated regions over the base image and writes MP4.
Re-encodes to H.264 via ffmpeg for Lively Wallpaper compatibility.
"""

from __future__ import annotations

import os
import subprocess
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Callable, Optional

from .animation_engine import AnimationParams, DisplacementGenerator, warp_image


@dataclass
class Region:
    name:   str
    mask:   np.ndarray      # bool H×W
    params: AnimationParams
    color:  tuple[int, int, int]   # RGB – used in UI overlays only


class Exporter:
    """
    Renders the full animation and exports to MP4.

    Parameters
    ----------
    image : np.ndarray
        Base image in BGR format (as returned by cv2.imread / cv2.cvtColor).
    regions : list[Region]
        Ordered list of animated regions (later = painted on top).
    """

    def __init__(self, image: np.ndarray, regions: list[Region]):
        self.image   = image
        self.regions = regions
        self._gens   = [DisplacementGenerator(r.mask.astype(np.float32), r.params)
                        for r in regions]

    # ------------------------------------------------------------------
    def render_frame(self, t: float) -> np.ndarray:
        """
        Render a single composite frame.

        t : float
            Normalised time in [0, 1).  t=0 == t=1 for seamless loop.
        Returns BGR uint8 array.
        """
        # Start from base image (float for accumulation)
        result = self.image.astype(np.float32)

        for region, gen in zip(self.regions, self._gens):
            dx, dy  = gen.generate_frame(t)
            warped  = warp_image(self.image, dx, dy).astype(np.float32)

            # Alpha-blend warped pixels over result inside the mask
            mask3   = region.mask[:, :, np.newaxis].astype(np.float32)
            result  = result * (1.0 - mask3) + warped * mask3

        return np.clip(result, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def export_mp4(
        self,
        output_path: str,
        n_frames: int = 120,
        fps: int = 30,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """
        Render n_frames and write to output_path as H.264 MP4.

        Returns the final output path.
        """
        h, w  = self.image.shape[:2]
        tmp   = output_path + "._tmp.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp, fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter failed to open: {tmp}")

        for i in range(n_frames):
            t     = i / n_frames
            frame = self.render_frame(t)
            writer.write(frame)
            if progress_callback:
                progress_callback(i + 1, n_frames)

        writer.release()

        # Re-encode to proper H.264 via ffmpeg (Lively needs yuv420p)
        final = self._reencode(tmp, output_path, fps)
        return final

    # ------------------------------------------------------------------
    @staticmethod
    def _reencode(src: str, dst: str, fps: int) -> str:
        """Attempt H.264 re-encode; fall back to raw mp4v if ffmpeg absent."""
        cmd = [
            "ffmpeg", "-y",
            "-i", src,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "slow",
            "-movflags", "+faststart",
            dst,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=300)
            os.remove(src)
            if result.returncode == 0:
                return dst
            # ffmpeg failed – keep the raw file
            print("[Exporter] ffmpeg re-encode failed:", result.stderr.decode())
            os.rename(src, dst)
            return dst
        except FileNotFoundError:
            print("[Exporter] ffmpeg not found – output uses mp4v codec.")
            os.rename(src, dst)
            return dst
        except Exception as e:
            print(f"[Exporter] Re-encode error: {e}")
            if os.path.exists(src):
                os.rename(src, dst)
            return dst

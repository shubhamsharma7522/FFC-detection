"""
video_io.py — Stage 1: Video inspection, streaming decode and coordinate helpers.

Responsibilities:
- Open and validate a video file; report metadata (FPS, size, frame count).
- Validate FPS (zero/NaN/absurd FPS is an error unless an override is given).
- Stream frames with zero-based original frame indices (no full-video buffer).
- Decode an arbitrary set of frames *sequentially* (no container seeking, which
  is frame-inaccurate for many H.264 files).
- Build a contact sheet while streaming.
- Parse / validate an ROI and map crop coordinates to original coordinates.

The old global Hough "ground line" was removed: one line for the whole video
does not describe the ground under a moving bowler (see ground.py).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MAX_PLAUSIBLE_FPS = 2000.0

Roi = Tuple[int, int, int, int]  # x, y, w, h in original pixels


@dataclass
class VideoMeta:
    """Metadata for an opened video file."""
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    fourcc_str: str
    duration_seconds: float
    fps_source: str = "container"
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fps_source": self.fps_source,
            "frame_count": self.frame_count,
            "fourcc_str": self.fourcc_str,
            "duration_seconds": self.duration_seconds,
            "notes": self.notes,
        }

    def timestamp(self, frame_idx: int) -> float:
        """Zero-based frame index -> seconds (NaN only if FPS is invalid)."""
        if is_valid_fps(self.fps):
            return frame_idx / self.fps
        return float("nan")


def is_valid_fps(fps: float) -> bool:
    return fps is not None and math.isfinite(fps) and 0 < fps <= MAX_PLAUSIBLE_FPS


def _fourcc_to_str(fourcc_int: int) -> str:
    """Decode an OpenCV integer FourCC code to a human-readable string."""
    try:
        return "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip()
    except Exception:
        return "unknown"


# ──────────────────────────────────────────────────────────────────────────────
# ROI helpers
# ──────────────────────────────────────────────────────────────────────────────

def parse_roi(text: Optional[str]) -> Optional[Roi]:
    """Parse "x,y,w,h" into an integer tuple. None/'' -> None."""
    if text is None or str(text).strip() == "":
        return None
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI must be 'x,y,w,h', got {text!r}")
    try:
        x, y, w, h = (int(float(p)) for p in parts)
    except ValueError as exc:
        raise ValueError(f"ROI values must be numbers, got {text!r}") from exc
    return x, y, w, h


def validate_roi(roi: Roi, frame_w: int, frame_h: int) -> Roi:
    """Raise ValueError unless the ROI lies inside the frame with positive size."""
    x, y, w, h = roi
    if w <= 0 or h <= 0:
        raise ValueError(f"ROI width/height must be positive: {roi}")
    if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
        raise ValueError(f"ROI {roi} exceeds frame bounds {frame_w}x{frame_h}")
    return roi


def crop_to_original(x: float, y: float, roi: Optional[Roi]) -> Tuple[float, float]:
    """Map crop-relative pixel coordinates to original-frame coordinates."""
    if roi is None:
        return x, y
    return x + roi[0], y + roi[1]


def original_to_crop(x: float, y: float, roi: Optional[Roi]) -> Tuple[float, float]:
    """Map original-frame pixel coordinates to crop-relative coordinates."""
    if roi is None:
        return x, y
    return x - roi[0], y - roi[1]


# ──────────────────────────────────────────────────────────────────────────────
# Contact sheet
# ──────────────────────────────────────────────────────────────────────────────

class ContactSheetBuilder:
    """Collect evenly spaced thumbnails while frames are streamed."""

    def __init__(self, meta: VideoMeta, n_samples: int = 24, cols: int = 4,
                 thumb_width: int = 320) -> None:
        fc = max(1, meta.frame_count)
        step = max(1, fc // n_samples)
        self.sample_set = set(sorted(range(0, fc, step))[:n_samples])
        self.cols = cols
        self.thumb_width = thumb_width
        self.meta = meta
        self.thumbs: List[np.ndarray] = []

    def offer(self, idx: int, frame: np.ndarray) -> None:
        if idx not in self.sample_set:
            return
        h, w = frame.shape[:2]
        th = max(1, int(h * self.thumb_width / max(w, 1)))
        thumb = cv2.resize(frame, (self.thumb_width, th))
        cv2.putText(thumb, f"#{idx}  t={self.meta.timestamp(idx):.3f}s", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        self.thumbs.append(thumb)

    def write(self, out_path: "str | Path") -> Path:
        if not self.thumbs:
            raise RuntimeError("No frames could be sampled for the contact sheet.")
        thumbs = list(self.thumbs)
        rows = (len(thumbs) + self.cols - 1) // self.cols
        blank = np.zeros_like(thumbs[0])
        while len(thumbs) < rows * self.cols:
            thumbs.append(blank.copy())
        sheet = np.vstack([np.hstack(thumbs[r * self.cols:(r + 1) * self.cols])
                           for r in range(rows)])
        out_path = Path(out_path)
        if not cv2.imwrite(str(out_path), sheet):
            raise RuntimeError(f"Could not write contact sheet: {out_path}")
        logger.info("Contact sheet saved: %s", out_path)
        return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Reader
# ──────────────────────────────────────────────────────────────────────────────

class VideoReader:
    """
    Open a video, expose validated metadata, and stream frames.

    All frame indices are zero-based in decode order.  Timestamps use the
    container FPS (or ``fps_override``); for high-speed footage re-encoded by
    a phone/messaging app this is the *reported* rate, not a verified capture
    rate.
    """

    def __init__(self, path: "str | Path", fps_override: Optional[float] = None) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        if not self.path.is_file():
            raise FileNotFoundError(f"Not a file: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open (unsupported or corrupt?): {self.path}")
        try:
            self._meta = self._read_meta(cap, str(self.path), fps_override)
        finally:
            cap.release()

    @property
    def meta(self) -> VideoMeta:
        return self._meta

    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (frame_idx, timestamp_s, bgr) for every decodable frame."""
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not re-open video: {self.path}")
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                yield idx, self._meta.timestamp(idx), frame
                idx += 1
        finally:
            cap.release()

    def read_frames(self, indices: Iterable[int]) -> Dict[int, np.ndarray]:
        """
        Decode only the requested frames (sequential decode, no seeking).
        Missing indices (beyond end of video) are simply absent from the result.
        """
        wanted = set(int(i) for i in indices if i >= 0)
        out: Dict[int, np.ndarray] = {}
        if not wanted:
            return out
        last = max(wanted)
        for idx, _, frame in self.iter_frames():
            if idx in wanted:
                out[idx] = frame
            if idx >= last:
                break
        return out

    @staticmethod
    def _read_meta(cap: cv2.VideoCapture, path: str,
                   fps_override: Optional[float]) -> VideoMeta:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_str = _fourcc_to_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
        notes: List[str] = []
        source = "container"

        if fps_override is not None:
            if not is_valid_fps(fps_override):
                raise ValueError(f"--fps-override must be in (0, {MAX_PLAUSIBLE_FPS}], got {fps_override}")
            notes.append(f"FPS overridden by user: container={fps:.3f}, used={fps_override:.3f}")
            fps, source = float(fps_override), "user_override"
        elif not is_valid_fps(fps):
            raise ValueError(
                f"Container reports invalid FPS ({fps}). Timestamps cannot be computed. "
                "Re-run with --fps-override <value> if the true frame rate is known."
            )
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid frame size {width}x{height} for {path}")
        if frame_count <= 0:
            notes.append("Frame count unavailable in container; frames are counted while decoding.")
        if fps > 120:
            notes.append(
                f"FPS={fps:.2f} is high. It may be genuine high-speed capture or a "
                "container value from a slow-motion export; not verified."
            )
        duration = frame_count / fps if frame_count > 0 else float("nan")
        meta = VideoMeta(path=path, width=width, height=height, fps=fps,
                         frame_count=frame_count, fourcc_str=fourcc_str,
                         duration_seconds=duration, fps_source=source, notes=notes)
        logger.info("Video: %dx%d  FPS=%.3f (%s)  frames=%d  duration=%.3fs  codec=%s",
                    width, height, fps, source, frame_count, duration, fourcc_str)
        for note in notes:
            logger.warning("%s", note)
        return meta

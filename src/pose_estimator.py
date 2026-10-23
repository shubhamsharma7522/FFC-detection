"""
pose_estimator.py — Stage 2: MediaPipe multi-person pose extraction.

Targets MediaPipe >= 1.0 (Tasks API, ``PoseLandmarker`` in VIDEO mode).
``num_poses`` > 1 makes the landmarker return a list of poses per frame.
The list position is NOT a persistent identity; identities are assigned by
tracker.py.

Coordinates: MediaPipe returns landmarks normalised to the image it was given.
If a pose ROI (crop) is used, landmarks are first scaled to crop pixels and
then shifted by the ROI origin, so every stored coordinate is in ORIGINAL
full-frame pixels.

Frames are processed one at a time from an iterator; no video buffer is kept.
"""
from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from tracker import PoseDetection, TargetTrack
from video_io import Roi, crop_to_original

logger = logging.getLogger(__name__)

_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
MODEL_FILES = {
    0: ("pose_landmarker_lite.task", f"{_MODEL_BASE}/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
    1: ("pose_landmarker_full.task", f"{_MODEL_BASE}/pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
    2: ("pose_landmarker_heavy.task", f"{_MODEL_BASE}/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"),
}
_DATA_DIR = Path(__file__).parent.parent / "data"

LANDMARK_IDS: Dict[str, int] = {
    "LEFT_KNEE": 25, "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27, "RIGHT_ANKLE": 28,
    "LEFT_HEEL": 29, "RIGHT_HEEL": 30,
    "LEFT_FOOT_INDEX": 31, "RIGHT_FOOT_INDEX": 32,
}

VISIBILITY_THRESHOLD = 0.25


def _ensure_model(model_path: Path, url: str) -> Path:
    """Return a usable model path, downloading it if absent; clear errors otherwise."""
    model_path = Path(model_path)
    if model_path.exists():
        if model_path.stat().st_size < 1024:
            raise RuntimeError(
                f"Model file {model_path} looks invalid ({model_path.stat().st_size} bytes). "
                f"Delete it and re-run, or download it manually from {url}"
            )
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe pose model -> %s", model_path)
    tmp = model_path.with_suffix(model_path.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(model_path)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Failed to download the MediaPipe pose model from {url}: {exc}\n"
            f"Recovery: download the file manually and save it as {model_path}, "
            "or pass --model-path to an existing .task file."
        ) from exc
    logger.info("Model downloaded (%d bytes).", model_path.stat().st_size)
    return model_path


@dataclass
class LandmarkRecord:
    """One frame's foot/knee landmarks for the TARGET person only."""
    frame_idx: int
    timestamp: float
    landmarks: Dict[str, Dict] = field(default_factory=dict)
    pose_detected: bool = False
    identity_status: str = "not_present"
    track_id: Optional[int] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    body_scale_px: float = float("nan")
    hip_x: float = float("nan")
    hip_y: float = float("nan")

    def get_xy(self, name: str) -> Optional[Tuple[float, float]]:
        """(x_px, y_px) for *name*, or None if missing/unreliable."""
        rec = self.landmarks.get(name)
        if rec is None or not rec["reliable"]:
            return None
        return rec["x_px"], rec["y_px"]

    def get_visibility(self, name: str) -> float:
        rec = self.landmarks.get(name)
        return rec["visibility"] if rec else 0.0

    def as_flat_dict(self) -> Dict:
        bbox = self.bbox or (float("nan"),) * 4
        row: Dict = {
            "frame_idx": self.frame_idx, "timestamp": self.timestamp,
            "pose_detected": self.pose_detected, "identity_status": self.identity_status,
            "track_id": self.track_id if self.track_id is not None else "",
            "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3],
            "body_scale_px": self.body_scale_px, "hip_x": self.hip_x, "hip_y": self.hip_y,
        }
        for name in LANDMARK_IDS:
            d = self.landmarks.get(name, {})
            p = name.lower()
            row[f"{p}_x_px"] = d.get("x_px", float("nan"))
            row[f"{p}_y_px"] = d.get("y_px", float("nan"))
            row[f"{p}_visibility"] = d.get("visibility", 0.0)
            row[f"{p}_reliable"] = d.get("reliable", False)
        return row


class PoseEstimator:
    """MediaPipe PoseLandmarker wrapper producing multi-person detections."""

    def __init__(
        self,
        model_complexity: int = 1,
        num_poses: int = 4,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        model_path: Optional[Path] = None,
    ) -> None:
        if num_poses < 1:
            raise ValueError("num_poses must be >= 1")
        if model_complexity not in MODEL_FILES:
            raise ValueError(f"model_complexity must be one of {sorted(MODEL_FILES)}")
        self.num_poses = num_poses
        self._det_conf = min_detection_confidence
        self._track_conf = min_tracking_confidence
        fname, url = MODEL_FILES[model_complexity]
        self._model_path = Path(model_path) if model_path else _ensure_model(_DATA_DIR / fname, url)
        if not self._model_path.exists():
            raise FileNotFoundError(f"Pose model not found: {self._model_path}")

    def _create(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise RuntimeError("MediaPipe is not installed. Run: pip install -r requirements.txt") from exc
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=self.num_poses,
            min_pose_detection_confidence=self._det_conf,
            min_pose_presence_confidence=self._det_conf,
            min_tracking_confidence=self._track_conf,
            output_segmentation_masks=False,
        )
        try:
            return mp, mp_vision.PoseLandmarker.create_from_options(opts)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialise MediaPipe PoseLandmarker with {self._model_path}: {exc}. "
                "The model file may be corrupt; delete it to force a re-download."
            ) from exc

    def extract(
        self,
        frames: Iterable[Tuple[int, float, np.ndarray]],
        fps: float,
        roi: Optional[Roi] = None,
        on_frame: Optional[Callable[[int, np.ndarray], None]] = None,
    ) -> Tuple[List[List[PoseDetection]], List[int], List[float]]:
        """
        Run pose estimation on a stream of (frame_idx, timestamp, bgr) tuples.

        Returns (detections_per_frame, frame_indices, timestamps).  ``on_frame``
        is called with every full original frame (e.g. contact-sheet builder).
        """
        mp, landmarker = self._create()
        all_dets: List[List[PoseDetection]] = []
        indices: List[int] = []
        stamps: List[float] = []
        last_ms = -1
        n_with = 0
        with landmarker:
            for idx, ts, frame in frames:
                if on_frame is not None:
                    on_frame(idx, frame)
                img = frame
                if roi is not None:
                    x, y, w, h = roi
                    img = frame[y:y + h, x:x + w]
                ih, iw = img.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                # VIDEO mode requires strictly increasing integer milliseconds.
                ts_ms = int(round(idx * 1000.0 / fps))
                if ts_ms <= last_ms:
                    ts_ms = last_ms + 1
                last_ms = ts_ms
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
                dets = []
                for slot, pose in enumerate(result.pose_landmarks or []):
                    arr = np.empty((33, 3))
                    for k, lm in enumerate(pose):
                        ox, oy = crop_to_original(float(lm.x) * iw, float(lm.y) * ih, roi)
                        arr[k] = (ox, oy, float(getattr(lm, "visibility", 0.0) or 0.0))
                    dets.append(PoseDetection.from_landmarks(idx, slot, arr))
                n_with += bool(dets)
                all_dets.append(dets)
                indices.append(idx)
                stamps.append(ts)
                if (len(indices)) % 250 == 0:
                    logger.info("Pose extraction: %d frames", len(indices))
        if not indices:
            raise RuntimeError("No frames were decoded from the video.")
        logger.info("Pose detected in %d / %d frames (num_poses=%d).",
                    n_with, len(indices), self.num_poses)
        return all_dets, indices, stamps


def _plausible(x: float, y: float, w: int, h: int, margin: float = 0.05) -> bool:
    return -w * margin <= x <= w * (1 + margin) and -h * margin <= y <= h * (1 + margin)


def build_target_records(
    target: Optional[TargetTrack],
    frame_indices: List[int],
    timestamps: List[float],
    frame_w: int,
    frame_h: int,
    visibility_threshold: float = VISIBILITY_THRESHOLD,
) -> List[LandmarkRecord]:
    """One LandmarkRecord per decoded frame, filled only from the target track."""
    records = []
    for idx, ts in zip(frame_indices, timestamps):
        rec = LandmarkRecord(frame_idx=idx, timestamp=ts)
        det = target.detection(idx) if target else None
        rec.identity_status = target.status(idx) if target else "not_present"
        if det is not None:
            rec.pose_detected = True
            rec.track_id = target.track_ids[0]
            rec.bbox = det.bbox
            rec.body_scale_px = det.scale
            rec.hip_x, rec.hip_y = det.center
            for name, lid in LANDMARK_IDS.items():
                x, y, vis = det.landmarks[lid]
                rec.landmarks[name] = {
                    "x_px": float(x), "y_px": float(y), "visibility": float(vis),
                    "reliable": bool(vis >= visibility_threshold and _plausible(x, y, frame_w, frame_h)),
                }
        records.append(rec)
    return records

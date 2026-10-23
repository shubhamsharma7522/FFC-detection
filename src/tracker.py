"""
tracker.py — Stage 2b: Multi-person target selection and temporal tracking.

MediaPipe's PoseLandmarker (Tasks API) returns, per frame, a *list* of poses
(``result.pose_landmarks[k]``).  The list position ``k`` is NOT a stable person
identity: the same slot can hold different people in different frames.  This
module turns per-frame detections into persistent tracks and selects one target
person (the bowler).

Pipeline
--------
1. ``PoseDetection`` summarises one detected pose: hip-centre, torso length
   (body scale, in pixels), bounding box and mean visibility.
2. ``build_tracklets`` links detections frame-to-frame with a gated, greedy
   association (centre jump limited by a maximum body speed, scale-ratio gate).
   A detection is never linked across a gap longer than ``max_gap_ms``.
3. ``select_target`` picks the seed tracklet (largest median body scale among
   tracklets that are long enough and travel horizontally — i.e. the
   near-camera bowler), or the tracklet indicated by a user-supplied
   ROI / frame hint, then links compatible tracklets before and after it.
4. ``TargetTrack`` gives per-frame status:
     "tracked"     — target detection assigned unambiguously,
     "uncertain"   — another detection was almost as good a match,
     "gap"         — target not detected in this frame (inside its time span),
     "not_present" — outside the target's time span.

All coordinates are original full-frame pixels; scales are torso lengths in
pixels.  Speeds in the gating logic are in body-lengths (BL) per second, so the
gates are independent of resolution and FPS.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# MediaPipe Pose landmark indices used for body geometry.
_L_SHOULDER, _R_SHOULDER = 11, 12
_L_HIP, _R_HIP = 23, 24

# Landmarks with visibility below this are ignored for the bounding box.
_BBOX_VIS_THRESHOLD = 0.3


@dataclass
class PoseDetection:
    """One detected pose in one frame (original-frame pixel coordinates)."""
    frame_idx: int
    slot: int                 # position in MediaPipe's result list (NOT identity)
    landmarks: np.ndarray     # (33, 3): x_px, y_px, visibility
    center: Tuple[float, float]
    scale: float              # torso length, pixels (>= 1)
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    mean_visibility: float

    @classmethod
    def from_landmarks(cls, frame_idx: int, slot: int, lms: np.ndarray) -> "PoseDetection":
        lms = np.asarray(lms, dtype=float)
        if lms.shape != (33, 3):
            raise ValueError(f"Expected (33, 3) landmark array, got {lms.shape}")
        hip = (lms[_L_HIP, :2] + lms[_R_HIP, :2]) / 2.0
        sh = (lms[_L_SHOULDER, :2] + lms[_R_SHOULDER, :2]) / 2.0
        scale = max(1.0, float(np.linalg.norm(sh - hip)))
        vis_mask = lms[:, 2] >= _BBOX_VIS_THRESHOLD
        pts = lms[vis_mask, :2] if vis_mask.sum() >= 8 else lms[:, :2]
        bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))
        return cls(
            frame_idx=frame_idx, slot=slot, landmarks=lms,
            center=(float(hip[0]), float(hip[1])), scale=scale, bbox=bbox,
            mean_visibility=float(np.clip(lms[:, 2], 0, 1).mean()),
        )


@dataclass
class TrackerConfig:
    max_gap_ms: float = 150.0          # longest gap a tracklet may bridge
    max_speed_bl_s: float = 15.0       # max plausible hip speed (body lengths / s)
    base_jump_bl: float = 0.35         # jitter allowance per association (BL)
    max_scale_ratio: float = 1.5       # scale gate between consecutive detections
    ambiguity_ratio: float = 1.5       # 2nd-best cost < ratio * best => "uncertain"
    min_track_s: float = 0.5           # minimum tracklet duration to be a target
    min_travel_bl: float = 2.0         # minimum horizontal travel to be a target
    link_gap_ms: float = 500.0         # max gap when chaining tracklets
    scale_ambiguity_ratio: float = 0.8  # rival with >= this * target scale => ambiguous


@dataclass
class Tracklet:
    track_id: int
    frames: List[int] = field(default_factory=list)
    dets: List[PoseDetection] = field(default_factory=list)
    ambiguous: List[bool] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def end(self) -> int:
        return self.frames[-1]

    @property
    def median_scale(self) -> float:
        return float(np.median([d.scale for d in self.dets]))

    def duration_s(self, fps: float) -> float:
        return (self.end - self.start + 1) / fps

    def horizontal_travel_bl(self) -> float:
        xs = np.array([d.center[0] for d in self.dets])
        return float((xs.max() - xs.min()) / max(self.median_scale, 1.0))


def _gate_cost(prev: PoseDetection, det: PoseDetection, gap_frames: int,
               fps: float, cfg: TrackerConfig) -> Optional[float]:
    """Normalised association cost, or None if the pair fails a gate."""
    ratio = max(prev.scale, det.scale) / min(prev.scale, det.scale)
    if ratio > cfg.max_scale_ratio:
        return None
    ref_scale = (prev.scale + det.scale) / 2.0
    jump_bl = float(np.hypot(det.center[0] - prev.center[0],
                             det.center[1] - prev.center[1])) / ref_scale
    max_jump = cfg.base_jump_bl + cfg.max_speed_bl_s * gap_frames / fps
    if jump_bl > max_jump:
        return None
    return jump_bl / max_jump + 0.25 * (ratio - 1.0)


def build_tracklets(
    detections: Sequence[Sequence[PoseDetection]],
    fps: float,
    cfg: Optional[TrackerConfig] = None,
) -> List[Tracklet]:
    """
    Link per-frame detections into tracklets.

    ``detections[i]`` holds the detections of the i-th decoded frame; each
    detection carries its own original ``frame_idx``.
    """
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError(f"fps must be positive and finite, got {fps}")
    cfg = cfg or TrackerConfig()
    max_gap_frames = max(1, int(round(cfg.max_gap_ms / 1000.0 * fps)))

    tracklets: List[Tracklet] = []
    active: List[Tracklet] = []
    for frame_dets in detections:
        if not frame_dets:
            continue
        fidx = frame_dets[0].frame_idx
        active = [t for t in active if fidx - t.end <= max_gap_frames]

        pairs = []  # (cost, tracklet_pos, det_pos)
        costs_by_track: Dict[int, List[float]] = {}
        for ti, trk in enumerate(active):
            gap = fidx - trk.end
            for di, det in enumerate(frame_dets):
                c = _gate_cost(trk.dets[-1], det, gap, fps, cfg)
                if c is not None:
                    pairs.append((c, ti, di))
                    costs_by_track.setdefault(ti, []).append(c)
        pairs.sort()
        used_t, used_d = set(), set()
        for c, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            others = sorted(costs_by_track[ti])
            ambiguous = len(others) > 1 and others[1] < cfg.ambiguity_ratio * others[0] + 0.05
            trk = active[ti]
            trk.frames.append(fidx)
            trk.dets.append(frame_dets[di])
            trk.ambiguous.append(bool(ambiguous))
        for di, det in enumerate(frame_dets):
            if di in used_d:
                continue
            trk = Tracklet(track_id=len(tracklets), frames=[fidx], dets=[det], ambiguous=[False])
            tracklets.append(trk)
            active.append(trk)

    logger.info("Built %d tracklets from %d frames.", len(tracklets), len(detections))
    return tracklets


@dataclass
class TargetTrack:
    """The selected target person across the video."""
    track_ids: List[int]
    frame_status: Dict[int, str]               # frame_idx -> status
    frame_det: Dict[int, PoseDetection]        # frame_idx -> detection (tracked/uncertain)
    selection_method: str
    selection_ambiguous: bool
    notes: List[str] = field(default_factory=list)

    def status(self, frame_idx: int) -> str:
        return self.frame_status.get(frame_idx, "not_present")

    def detection(self, frame_idx: int) -> Optional[PoseDetection]:
        return self.frame_det.get(frame_idx)

    @property
    def start(self) -> Optional[int]:
        return min(self.frame_det) if self.frame_det else None

    @property
    def end(self) -> Optional[int]:
        return max(self.frame_det) if self.frame_det else None

    def summary(self) -> Dict:
        counts: Dict[str, int] = {}
        for s in self.frame_status.values():
            counts[s] = counts.get(s, 0) + 1
        scales = [d.scale for d in self.frame_det.values()]
        return {
            "track_ids": self.track_ids,
            "first_frame": self.start,
            "last_frame": self.end,
            "status_counts": counts,
            "median_body_scale_px": float(np.median(scales)) if scales else None,
            "selection_method": self.selection_method,
            "selection_ambiguous": self.selection_ambiguous,
            "notes": self.notes,
        }


def _in_roi(det: PoseDetection, roi: Tuple[int, int, int, int]) -> bool:
    x, y, w, h = roi
    cx, cy = det.center
    return x <= cx <= x + w and y <= cy <= y + h


def _link(seed: Tracklet, pool: List[Tracklet], fps: float, cfg: TrackerConfig) -> List[Tracklet]:
    """Chain compatible tracklets before and after *seed* (non-overlapping)."""
    link_gap = max(1, int(round(cfg.link_gap_ms / 1000.0 * fps)))
    chain = [seed]
    used = {seed.track_id}
    # Forward.
    while True:
        last = chain[-1]
        best, best_cost = None, None
        for t in pool:
            if t.track_id in used or t.start <= last.end or t.start - last.end > link_gap:
                continue
            c = _gate_cost(last.dets[-1], t.dets[0], t.start - last.end, fps, cfg)
            if c is not None and (best_cost is None or c < best_cost):
                best, best_cost = t, c
        if best is None:
            break
        chain.append(best)
        used.add(best.track_id)
    # Backward.
    while True:
        first = chain[0]
        best, best_cost = None, None
        for t in pool:
            if t.track_id in used or t.end >= first.start or first.start - t.end > link_gap:
                continue
            c = _gate_cost(t.dets[-1], first.dets[0], first.start - t.end, fps, cfg)
            if c is not None and (best_cost is None or c < best_cost):
                best, best_cost = t, c
        if best is None:
            break
        chain.insert(0, best)
        used.add(best.track_id)
    return chain


def select_target(
    tracklets: List[Tracklet],
    fps: float,
    cfg: Optional[TrackerConfig] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    hint_frame: Optional[int] = None,
) -> Optional[TargetTrack]:
    """
    Select the target (bowler) track.

    Automatic rule: among tracklets lasting >= ``min_track_s`` and travelling
    >= ``min_travel_bl`` body lengths horizontally, choose the one with the
    largest median body scale (the near-camera person).  The selection is
    flagged ambiguous when a time-overlapping rival has a comparable scale.

    Manual rule: if ``roi`` (x, y, w, h) is given, the seed is the eligible
    tracklet whose hip centre lies inside the ROI at ``hint_frame`` (or at any
    frame, if no hint frame is given), preferring the largest scale.
    """
    cfg = cfg or TrackerConfig()
    if not tracklets:
        return None

    eligible = [t for t in tracklets
                if t.duration_s(fps) >= cfg.min_track_s
                and t.horizontal_travel_bl() >= cfg.min_travel_bl]
    notes: List[str] = []
    method = "auto_largest_scale_moving_track"

    if roi is not None:
        method = "manual_roi"
        def hit(t: Tracklet) -> bool:
            for f, d in zip(t.frames, t.dets):
                if (hint_frame is None or f == hint_frame) and _in_roi(d, roi):
                    return True
            return False
        roi_pool = [t for t in tracklets if hit(t)]
        if not roi_pool:
            notes.append("No detection matched the supplied ROI/frame; falling back to automatic selection.")
            method = "auto_largest_scale_moving_track (ROI unmatched)"
        else:
            eligible = roi_pool

    if not eligible:
        logger.warning("No tracklet satisfies the target criteria.")
        return None

    seed = max(eligible, key=lambda t: t.median_scale)
    chain = _link(seed, tracklets, fps, cfg)

    # Ambiguity: an eligible rival overlapping in time with similar scale.
    ambiguous = False
    chain_ids = {t.track_id for t in chain}
    for t in eligible:
        if t.track_id in chain_ids:
            continue
        overlaps = t.start <= seed.end and t.end >= seed.start
        if overlaps and t.median_scale >= cfg.scale_ambiguity_ratio * seed.median_scale:
            ambiguous = True
            notes.append(
                f"Rival track {t.track_id} has comparable body scale "
                f"({t.median_scale:.1f}px vs {seed.median_scale:.1f}px)."
            )

    frame_status: Dict[int, str] = {}
    frame_det: Dict[int, PoseDetection] = {}
    for t in chain:
        for f, d, amb in zip(t.frames, t.dets, t.ambiguous):
            frame_det[f] = d
            frame_status[f] = "uncertain" if amb else "tracked"
    first, last = min(frame_det), max(frame_det)
    for f in range(first, last + 1):
        frame_status.setdefault(f, "gap")

    target = TargetTrack(
        track_ids=[t.track_id for t in chain],
        frame_status=frame_status,
        frame_det=frame_det,
        selection_method=method,
        selection_ambiguous=ambiguous,
        notes=notes,
    )
    logger.info("Target track: %s", target.summary())
    return target

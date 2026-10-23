"""
ffc_detector.py — Stage 4: FFC candidate scoring, ranking and confidence.

Per-frame components for the selected front-foot track (all in [0, 1]):

  G  ground proximity   exp(-|d| / (ground_scale_bl * BL)), d = signed
                        foot-to-local-ground distance (px).  |d| is used, so a
                        landmark far *below* the ground estimate is not
                        rewarded; implausible d is already NaN (ground.py).
  A  approach           clip(mean foot speed over the pre window
                        / approach_ref_bl_s, 0, 1)            [BL/s / BL/s]
  S  stabilisation      exp(-mean foot speed over the post window
                        / still_ref_bl_s)                     [BL/s / BL/s]
  M  motion transition  A * S  — a product, so the term is high only when the
                        foot was moving before t AND is still after t.
  D  delivery stride    front-foot lead over the back foot, relative to the
                        longest stride of the track (0 if the foot is behind).
  q  quality factor     landmark visibility * identity factor
                        (tracked 1.0, uncertain 0.5, gap/not present 0).

  kinematic_t = q_t * (wG*G + wM*M + wD*D) / (wG + wM + wD)

Image evidence E (contact_verifier.py) is fused only where it is available:

  final_t = (1 - wE) * kinematic_t + wE * E_t

The weights are documented heuristics, NOT calibrated, and the score is a
ranking value, NOT a probability.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from features import ms_to_frames

logger = logging.getLogger(__name__)

IDENTITY_FACTOR = {"tracked": 1.0, "uncertain": 0.5}


@dataclass
class ScoringConfig:
    pre_ms: float = 40.0
    post_ms: float = 40.0
    approach_ref_bl_s: float = 10.0
    still_ref_bl_s: float = 2.0
    ground_scale_bl: float = 0.10
    w_ground: float = 0.30
    w_motion: float = 0.40
    w_stride: float = 0.30
    w_image: float = 0.35
    nms_ms: float = 150.0
    top_k: int = 10


def _window_mean(arr: np.ndarray, a: int, b: int) -> float:
    """Mean of finite values in arr[a:b]; NaN if fewer than half are finite."""
    if a < 0 or b > len(arr) or b <= a:
        return float("nan")
    seg = arr[a:b]
    fin = seg[np.isfinite(seg)]
    if len(fin) < max(1, (b - a) // 2):
        return float("nan")
    return float(fin.mean())


def compute_components(
    features: Dict,
    front: str,
    ground_distance_px: np.ndarray,
    ground_available: bool,
    fps: float,
    cfg: Optional[ScoringConfig] = None,
    search_window: Optional[Tuple[int, int]] = None,
) -> Dict[str, np.ndarray]:
    """
    Per-frame score components and the kinematic score (see module doc).
    ``search_window`` = [start, end) array indices; frames outside it get
    no kinematic score (components are still reported).
    """
    cfg = cfg or ScoringConfig()
    other = "B" if front == "A" else "A"
    ff, fo = features["feet"][front], features["feet"][other]
    n = len(features["frame_idx"])
    bl = features["body_scale_median_px"]
    pre = ms_to_frames(cfg.pre_ms, fps)
    post = ms_to_frames(cfg.post_ms, fps)
    speed = ff["speed_bl_s"]

    G = np.exp(-np.abs(ground_distance_px) / (cfg.ground_scale_bl * bl))
    A = np.full(n, np.nan)
    S = np.full(n, np.nan)
    for t in range(n):
        A[t] = np.clip(_window_mean(speed, t - pre + 1, t + 1) / cfg.approach_ref_bl_s, 0, 1)
        S[t] = np.exp(-_window_mean(speed, t + 1, t + 1 + post) / cfg.still_ref_bl_s)
    M = A * S

    hip = features["hip_x"]
    fin = np.where(np.isfinite(hip))[0]
    direction = float(np.sign(hip[fin[-1]] - hip[fin[0]])) if len(fin) >= 2 else 1.0
    direction = direction or 1.0
    lead = (ff["x"] - fo["x"]) * direction
    ok_id = features["identity_ok"]
    ref = lead[ok_id & np.isfinite(lead)]
    ref_stride = float(np.percentile(ref[ref > 0], 98)) if np.any(ref > 0) else float("nan")
    # A foot that never leads gets no stride credit (0), not a missing value.
    D = np.clip(lead / ref_stride, 0, 1) if np.isfinite(ref_stride) else np.zeros(n)
    D = np.where(np.isfinite(lead), D, np.nan)

    status = features["identity_status"]
    id_factor = np.array([IDENTITY_FACTOR.get(s, 0.0) for s in status])
    q = np.clip(ff["visibility"], 0, 1) * id_factor

    if ground_available:
        wsum = cfg.w_ground + cfg.w_motion + cfg.w_stride
        kin = q * (cfg.w_ground * G + cfg.w_motion * M + cfg.w_stride * D) / wsum
    else:
        # Ground term excluded globally (never silently zero for some frames).
        wsum = cfg.w_motion + cfg.w_stride
        kin = q * (cfg.w_motion * M + cfg.w_stride * D) / wsum
    valid = np.isfinite(kin) & ff["reliable"] & (id_factor > 0)
    if search_window is not None:
        in_win = np.zeros(n, dtype=bool)
        in_win[max(0, search_window[0]):min(n, search_window[1])] = True
        valid &= in_win
    kin = np.where(valid, kin, np.nan)

    return {"G": G, "A": A, "S": S, "M": M, "D": D, "q": q,
            "kinematic": kin, "valid": valid, "lead_px": lead,
            "ref_stride_px": ref_stride}


def rank_candidates(
    features: Dict,
    comps: Dict[str, np.ndarray],
    fps: float,
    cfg: Optional[ScoringConfig] = None,
) -> List[Dict]:
    """Top-k frames by kinematic score after temporal NMS (window in ms)."""
    cfg = cfg or ScoringConfig()
    nms = ms_to_frames(cfg.nms_ms, fps)
    kin = comps["kinematic"]
    order = [i for i in np.argsort(-np.nan_to_num(kin, nan=-1.0)) if np.isfinite(kin[i])]
    selected: List[int] = []
    for i in order:
        if all(abs(i - j) > nms for j in selected):
            selected.append(int(i))
        if len(selected) >= cfg.top_k:
            break
    cands = []
    for rank, i in enumerate(selected, start=1):
        cands.append(candidate_row(features, comps, i, rank=rank))
    if cands:
        logger.info("Ranked %d coarse candidates (top kinematic=%.3f at frame %d)",
                    len(cands), cands[0]["kinematic_score"], cands[0]["frame_idx"])
    return cands


def _f(v) -> Optional[float]:
    return float(v) if v is not None and np.isfinite(v) else None


def candidate_row(features: Dict, comps: Dict, i: int, rank: Optional[int] = None) -> Dict:
    return {
        "rank": rank,
        "frame_idx": int(features["frame_idx"][i]),
        "array_idx": int(i),
        "timestamp": float(features["timestamp"][i]),
        "identity_status": str(features["identity_status"][i]),
        "ground_proximity_G": _f(comps["G"][i]),
        "approach_A": _f(comps["A"][i]),
        "stabilisation_S": _f(comps["S"][i]),
        "motion_transition_M": _f(comps["M"][i]),
        "delivery_stride_D": _f(comps["D"][i]),
        "quality_q": _f(comps["q"][i]),
        "kinematic_score": _f(comps["kinematic"][i]),
    }


def fuse_image_evidence(kinematic: float, image_evidence: float, w_image: float) -> float:
    """final = (1-wE)*kin + wE*E; NaN when either input is unavailable."""
    if not (np.isfinite(kinematic) and np.isfinite(image_evidence)):
        return float("nan")
    return float((1.0 - w_image) * kinematic + w_image * image_evidence)


# ──────────────────────────────────────────────────────────────────────────────
# Confidence
# ──────────────────────────────────────────────────────────────────────────────

def assign_confidence(ev: Dict) -> Tuple[str, List[str]]:
    """
    Rule-based confidence category for a FIRST-CONTACT prediction.

    Keys (missing keys count as failed evidence):
        identity_window_ok, selection_ambiguous, front_foot_ambiguous,
        ground_available, first_contact_found (bools);
        image_available (bool) - sole-edge arrival evidence present;
        interval_width_frames - upper minus lower bound of the contact interval;
        landmark_image_agreement_frames - |image onset - landmark-only onset|;
        ground_independent (bool) - front foot's own plant excluded;
        ground_confidence (0..1), ground_sigma_bl, visibility (0..1).

    Returns (label, reasons); labels UNCERTAIN, LOW, MEDIUM, HIGH.  The label
    summarises evidence quality; it is NOT a calibrated probability.  A high
    kinematic or stabilisation score plays no part, so it can never raise
    the category.
    """
    reasons: List[str] = []
    if not ev.get("identity_window_ok", False):
        reasons.append("target identity not confirmed throughout the event window")
    if ev.get("selection_ambiguous", True):
        reasons.append("target-person selection is ambiguous")
    if ev.get("front_foot_ambiguous", True):
        reasons.append("front-foot track is ambiguous")
    if not ev.get("ground_available", False):
        reasons.append("local ground reference unavailable")
    if not ev.get("first_contact_found", False):
        reasons.append("no AIRBORNE -> FIRST_CONTACT transition was found")
    if reasons:
        return "UNCERTAIN", reasons

    def num(key):
        v = ev.get(key)
        return float(v) if v is not None and np.isfinite(v) else float("nan")

    width, agree = num("interval_width_frames"), num("landmark_image_agreement_frames")
    g, sig, vis = num("ground_confidence"), num("ground_sigma_bl"), num("visibility")

    low = []
    if not ev.get("image_available", False):
        low.append("image (sole-edge) contact evidence unavailable; landmark timing only")
    if not (width <= 3):
        low.append(f"contact interval wider than 3 frames ({width:.0f})")
    if not (agree <= 3):
        low.append(f"landmark and image onsets disagree by {agree:.0f} frames (or one is missing)")
    if not (vis >= 0.5):
        low.append(f"front-foot landmark visibility {vis:.2f} < 0.50")
    if low:
        return "LOW", low

    high = []
    if not (width <= 1):
        high.append(f"contact interval spans {width:.0f} frames (need <= 1)")
    if not (agree <= 1):
        high.append(f"landmark/image onset disagreement {agree:.0f} frames (need <= 1)")
    if not ev.get("ground_independent", False):
        high.append("ground near the landing spot is self-referenced")
    if not (g >= 0.6):
        high.append(f"ground confidence {g:.2f} < 0.60")
    if not (sig <= 0.05):
        high.append(f"ground uncertainty {sig:.3f} BL > 0.050 BL")
    if not (vis >= 0.7):
        high.append(f"visibility {vis:.2f} < 0.70")
    if high:
        return "MEDIUM", high
    return "HIGH", ["all HIGH criteria met (heuristic, not a calibrated probability)"]

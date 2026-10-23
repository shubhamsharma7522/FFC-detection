"""
contact_verifier.py — Stage 5: Fine temporal verification with image evidence.

For every original frame t in a short window around each top coarse
candidate, a crop is taken around the front-foot bottom position *at t*
(original pixels, size proportional to body scale) and motion inside that
fixed crop is measured on CONSECUTIVE original frames (stride 1):

    pre_t  = mean motion over pairs (j-1, j), j = t-k+1 .. t
    post_t = mean motion over pairs (j-1, j), j = t+1 .. t+k

Motion is measured two ways: mean absolute grey-level difference and mean
Farneback optical-flow magnitude (px/frame).  For each:

    e = clip((pre - post) / (pre + post + floor), 0, 1)

i.e. high when the shoe region was changing before t and is static after t,
as expected at ground contact.  E_t is the mean of the available e values.

If any frame needed for t's window is missing (video boundary, decode
failure) or the crop is empty, E_t is NaN and marked unavailable with a
reason — it is never replaced by 0.

Selection: the frame with the highest fused score
``final = (1-wE)*kinematic + wE*E`` among frames with available evidence.
Frames whose final score lies within ``tie_tolerance`` of the best are
reported as the uncertainty band.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from features import ms_to_frames
from ffc_detector import ScoringConfig, candidate_row, fuse_image_evidence

logger = logging.getLogger(__name__)


@dataclass
class VerifierConfig:
    window_ms: float = 60.0       # half-width of the fine search window
    motion_ms: float = 25.0       # k: pre/post motion window length
    top_n: int = 3                # coarse candidates to verify
    crop_half_w_bl: float = 0.45
    crop_up_bl: float = 0.45
    crop_down_bl: float = 0.15
    diff_floor: float = 0.5       # grey levels; noise floor for diff ratio
    flow_floor: float = 0.05      # px/frame; noise floor for flow ratio
    tie_tolerance: float = 0.01


def crop_box(cx: float, cy: float, scale: float, shape: Tuple[int, int],
             cfg: VerifierConfig) -> Optional[Tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) crop around a foot point in original pixels, clipped."""
    h, w = shape[:2]
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(scale)):
        return None
    x1 = max(0, int(round(cx - cfg.crop_half_w_bl * scale)))
    x2 = min(w, int(round(cx + cfg.crop_half_w_bl * scale)))
    y1 = max(0, int(round(cy - cfg.crop_up_bl * scale)))
    y2 = min(h, int(round(cy + cfg.crop_down_bl * scale)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def _diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.absdiff(a, b).mean())


def _flow(a: np.ndarray, b: np.ndarray) -> float:
    try:
        f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 9, 3, 5, 1.1, 0)
    except cv2.error as exc:
        logger.debug("Optical flow failed: %s", exc)
        return float("nan")
    return float(np.hypot(f[..., 0], f[..., 1]).mean())


def _ratio(pre: float, post: float, floor: float) -> float:
    if not (np.isfinite(pre) and np.isfinite(post)):
        return float("nan")
    return float(np.clip((pre - post) / (pre + post + floor), 0.0, 1.0))


def image_evidence_at(
    frames: Dict[int, np.ndarray],
    t: int,
    cx: float,
    cy: float,
    scale: float,
    k: int,
    cfg: Optional[VerifierConfig] = None,
) -> Dict:
    """
    Image evidence for contact at original frame *t* (see module doc).

    *frames* maps original frame index -> BGR image.  Returns a dict with
    keys evidence, available, reason, pre_diff, post_diff, pre_flow,
    post_flow.
    """
    cfg = cfg or VerifierConfig()
    out = {"evidence": float("nan"), "available": False, "reason": "",
           "pre_diff": float("nan"), "post_diff": float("nan"),
           "pre_flow": float("nan"), "post_flow": float("nan")}
    needed = range(t - k, t + k + 1)
    missing = [j for j in needed if j not in frames]
    if missing:
        out["reason"] = f"frames unavailable for comparison window ({len(missing)} missing)"
        return out
    box = crop_box(cx, cy, scale, frames[t].shape, cfg)
    if box is None:
        out["reason"] = "crop empty or foot position unavailable"
        return out
    x1, y1, x2, y2 = box
    gray = {j: cv2.cvtColor(frames[j][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) for j in needed}
    pre_pairs = [(j - 1, j) for j in range(t - k + 1, t + 1)]
    post_pairs = [(j - 1, j) for j in range(t + 1, t + k + 1)]
    pre_d = np.mean([_diff(gray[a], gray[b]) for a, b in pre_pairs])
    post_d = np.mean([_diff(gray[a], gray[b]) for a, b in post_pairs])
    pre_f = np.nanmean([_flow(gray[a], gray[b]) for a, b in pre_pairs])
    post_f = np.nanmean([_flow(gray[a], gray[b]) for a, b in post_pairs])
    parts = [p for p in (_ratio(pre_d, post_d, cfg.diff_floor),
                         _ratio(pre_f, post_f, cfg.flow_floor)) if np.isfinite(p)]
    out.update(pre_diff=float(pre_d), post_diff=float(post_d),
               pre_flow=float(pre_f), post_flow=float(post_f))
    if not parts:
        out["reason"] = "motion measures not computable"
        return out
    out["evidence"] = float(np.mean(parts))
    out["available"] = True
    return out


def frames_needed(candidate_array_idx: List[int], frame_indices: np.ndarray,
                  fps: float, cfg: Optional[VerifierConfig] = None) -> set:
    """Original frame indices to decode for fine verification."""
    cfg = cfg or VerifierConfig()
    w = ms_to_frames(cfg.window_ms, fps)
    k = ms_to_frames(cfg.motion_ms, fps)
    need = set()
    for i in candidate_array_idx:
        f = int(frame_indices[i])
        need.update(range(max(0, f - w - k), f + w + k + 1))
    return need


def verify_candidates(
    frames: Dict[int, np.ndarray],
    candidates: List[Dict],
    features: Dict,
    comps: Dict,
    front: str,
    fps: float,
    vcfg: Optional[VerifierConfig] = None,
    scfg: Optional[ScoringConfig] = None,
) -> Dict:
    """
    Evaluate fused scores on every frame in the fine window of the top-N
    coarse candidates and select the best frame.

    Returns a dict with: best (row or None), rows (all evaluated frames),
    alternatives (best row per other candidate window), tie_band (frames),
    image_available (bool), fallback_reason.
    """
    vcfg = vcfg or VerifierConfig()
    scfg = scfg or ScoringConfig()
    w = ms_to_frames(vcfg.window_ms, fps)
    k = ms_to_frames(vcfg.motion_ms, fps)
    ff = features["feet"][front]
    n = len(features["frame_idx"])
    scale = features["body_scale_median_px"]

    per_window: List[List[Dict]] = []
    for cand in candidates[: vcfg.top_n]:
        c = cand["array_idx"]
        rows = []
        for i in range(max(0, c - w), min(n, c + w + 1)):
            if not np.isfinite(comps["kinematic"][i]):
                continue
            t = int(features["frame_idx"][i])
            ev = image_evidence_at(frames, t, ff["x"][i], ff["y"][i], scale, k, vcfg)
            row = candidate_row(features, comps, i)
            row.update({
                "source_candidate_frame": cand["frame_idx"],
                "image_evidence_E": ev["evidence"] if ev["available"] else None,
                "image_available": ev["available"],
                "image_unavailable_reason": ev["reason"],
                "pre_diff": ev["pre_diff"], "post_diff": ev["post_diff"],
                "pre_flow": ev["pre_flow"], "post_flow": ev["post_flow"],
                "final_score": fuse_image_evidence(comps["kinematic"][i], ev["evidence"],
                                                   scfg.w_image),
            })
            rows.append(row)
        per_window.append(rows)

    def best_of(rows):
        ok = [r for r in rows if r["final_score"] is not None and np.isfinite(r["final_score"])]
        return max(ok, key=lambda r: r["final_score"]) if ok else None

    all_rows = [r for rows in per_window for r in rows]
    best = best_of(all_rows)
    result = {"rows": all_rows, "best": best, "alternatives": [], "tie_band": [],
              "image_available": best is not None, "fallback_reason": ""}

    if best is None:
        result["fallback_reason"] = ("no frame in the verification windows had image evidence; "
                                     "falling back to the top kinematic candidate")
        logger.warning(result["fallback_reason"])
        if candidates:
            fb = dict(candidates[0])
            fb["final_score"] = None
            fb["image_evidence_E"] = None
            fb["image_available"] = False
            result["best"] = fb
        return result

    best_window = next(wi for wi, rows in enumerate(per_window) if best in rows)
    for wi, rows in enumerate(per_window):
        if wi == best_window:
            continue
        b = best_of(rows)
        if b is not None and abs(b["frame_idx"] - best["frame_idx"]) > w:
            result["alternatives"].append(b)
    for c in candidates[vcfg.top_n:]:
        result["alternatives"].append(dict(c, final_score=None, unverified=True))

    result["tie_band"] = sorted(
        r["frame_idx"] for r in per_window[best_window]
        if r["final_score"] is not None and np.isfinite(r["final_score"])
        and best["final_score"] - r["final_score"] <= vcfg.tie_tolerance
    )
    logger.info("Fine verification: best frame=%d final=%.3f E=%.3f kin=%.3f tie_band=%s",
                best["frame_idx"], best["final_score"], best["image_evidence_E"],
                best["kinematic_score"], result["tie_band"])
    return result

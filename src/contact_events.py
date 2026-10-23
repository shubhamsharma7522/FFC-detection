"""
contact_events.py — Stage 5: first-contact event detection.

FFC is defined as the EARLIEST frame with physical contact between ANY part
of the front shoe (toe counts, heel may still be raised) and the pitch.  It
is NOT the lowest foot position, the flat-foot frame, or the frame at which
the foot stops moving; those happen later and are reported separately as
SETTLING.

Two independent kinds of evidence are used.

1. Sole-edge arrival (image, no pose landmarks)
   In fixed image columns across the toe zone, the lower boundary of the shoe
   is located in every consecutive original frame as the strongest vertical
   intensity edge of the shoe's polarity (bright shoe over darker pitch, or
   the reverse, chosen automatically from the settled frames).  A column has
   "arrived" at frame t when
     - its edge was at least ``descent_px`` above (smaller y than) its
       resting row ``descent_ms`` earlier (the shoe was descending), and
     - from t on it stays within ``tol`` px of the resting row for
       ``persist_ms``.
   The resting row is the column's edge position after the whole foot has
   settled.  It is used only as the arrest reference for that same column —
   the shoe boundary stops descending when it meets the ground — never as
   proof of contact by itself (descent and persistence are both required).
   Shadows are not used: the edge is searched only in the shoe's polarity
   and the descent test rejects static edges.
   Onsets: ``t_strict`` = k-th earliest column arrival with the strict
   tolerance (robust to one noisy column); ``t_early`` = earliest arrival
   with the relaxed tolerance.  [t_early, t_strict] is the image interval.

2. Landmark geometry and vertical arrest (pose)
   For the toe and the heel separately:
     geometry  g_p = exp(-max(d_p - tol_p, 0) / (0.05 BL)),
               d_p = ground_y(x_p) - y_p (+ve = above ground),
               tol_p = 0.05 BL + 2 * sigma_ground  (ground uncertainty
               widens the band, and lowers the cue's weight)
     arrest    a_p = clip(mean vy before t / 3 BL/s, 0, 1)
                     * exp(-mean |vy| after t / 1.5 BL/s)
   using the lightly smoothed per-landmark tracks (vy in px/s, +ve down).

State machine (per frame, original order):
    UNKNOWN -> AIRBORNE      when the lowest foot point is clearly above the
                             ground band (clearance > 0.15 BL beyond tolerance)
    AIRBORNE -> FIRST_CONTACT at the first frame whose contact score
                             S = sum(w_c * c) / sum(w_c) over AVAILABLE cues
                             is >= ``enter`` and stays >= ``enter`` for
                             ``persist_ms`` (rejects single-frame noise)
    FIRST_CONTACT -> CONTACT -> SETTLING  when the whole-foot speed stays
                             below 2 BL/s for 40 ms (reported, never replaces
                             the first-contact frame)
The uncertainty interval is spanned by the entry frames obtained with the
lower and upper thresholds ``enter_low`` / ``enter_high``.

Weights: image 0.5, geometry 0.25 x ground confidence, arrest 0.25.  They are
documented heuristics, not calibrated values.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from features import ms_to_frames

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Sole-edge arrival (image evidence)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SoleEdgeConfig:
    zone_bl: float = 0.35          # toe-zone width, from the toe towards the heel
    toe_margin_bl: float = 0.05    # columns slightly beyond the toe tip
    band_up_bl: float = 0.6        # search band above the resting toe row
    band_down_bl: float = 0.25     # search band below it
    edge_threshold: float = 12.0   # min |dI/dy| (grey levels / px, 3x3 blurred)
    tol_strict_px: float = 1.0
    tol_relaxed_px: float = 2.0
    descent_px: float = 3.0
    descent_ms: float = 10.0
    persist_ms: float = 20.0
    min_columns: int = 3
    robust_rank: int = 2


def _gray_dy(frame: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    return g[1:, :] - g[:-1, :]          # dy[y] = I(y+1) - I(y)


def edge_rows(dy: np.ndarray, columns: Sequence[int], y_lo: int, y_hi: int,
              threshold: float, polarity: int) -> np.ndarray:
    """
    Per column, the row (y + 0.5, original px) of the strongest edge of the
    given polarity (-1: bright above / dark below; +1: the reverse) within
    [y_lo, y_hi).  NaN where no edge exceeds ``threshold``.
    """
    y_lo = max(0, y_lo)
    y_hi = min(dy.shape[0], y_hi)
    out = np.full(len(columns), np.nan)
    if y_hi - y_lo < 2:
        return out
    for j, x in enumerate(columns):
        if not 0 <= x < dy.shape[1]:
            continue
        col = dy[y_lo:y_hi, x] * polarity
        k = int(np.argmax(col))
        if col[k] >= threshold:
            out[j] = y_lo + k + 0.5
    return out


def _auto_polarity(dys: List[np.ndarray], columns, y_lo, y_hi, threshold: float) -> int:
    """
    Sign of the sole boundary: in settled frames, the LOWEST edge above
    ``threshold`` in each column is taken as the shoe's lower boundary (the
    sole is the lowest boundary of the shoe; the shoe's upper outline and
    laces lie above it).  Majority sign over columns and frames.
    """
    votes = 0
    for dy in dys:
        for x in columns:
            if 0 <= x < dy.shape[1]:
                col = dy[max(0, y_lo):min(dy.shape[0], y_hi), x]
                strong = np.where(np.abs(col) >= threshold)[0]
                if strong.size:
                    votes += int(np.sign(col[strong[-1]]))
    return -1 if votes <= 0 else 1


def _arrival(edges: Dict[int, float], frames: List[int], rest: float, tol: float,
             descent_px: float, descent_frames: int, persist_frames: int) -> Optional[int]:
    for t in frames:
        e = edges.get(t, np.nan)
        if not (np.isfinite(e) and abs(e - rest) <= tol):
            continue
        before = edges.get(t - descent_frames, np.nan)
        if not (np.isfinite(before) and before <= rest - descent_px):
            continue
        after = [edges.get(t + j, np.nan) for j in range(1, persist_frames + 1)]
        if all(np.isfinite(a) and abs(a - rest) <= tol for a in after):
            return t
    return None


def sole_edge_arrival(
    frames: Dict[int, np.ndarray],
    frame_ids: Sequence[int],
    toe_rest: Tuple[float, float],
    heel_rest_x: float,
    rest_frames: Sequence[int],
    scale_px: float,
    fps: float,
    cfg: Optional[SoleEdgeConfig] = None,
) -> Dict:
    """Image-based first-arrival of the shoe's lower boundary in the toe zone."""
    cfg = cfg or SoleEdgeConfig()
    res = {"available": False, "reason": "", "t_strict": None, "t_early": None,
           "columns": [], "rest_rows": [], "arrivals_strict": {}, "arrivals_relaxed": {},
           "edges_by_frame": {}, "median_edge_by_frame": {}, "polarity": None}
    tx, ty = toe_rest
    if not (np.isfinite(tx) and np.isfinite(ty) and np.isfinite(scale_px)):
        res["reason"] = "resting toe position unavailable"
        return res
    rest_present = [f for f in rest_frames if f in frames]
    if len(rest_present) < 3:
        res["reason"] = "fewer than 3 settled frames available for the resting row"
        return res
    s = 1.0 if not np.isfinite(heel_rest_x) or heel_rest_x >= tx else -1.0
    c0 = int(round(tx - s * cfg.toe_margin_bl * scale_px))
    c1 = int(round(tx + s * cfg.zone_bl * scale_px))
    columns = list(range(min(c0, c1), max(c0, c1) + 1))
    y_lo = int(round(ty - cfg.band_up_bl * scale_px))
    y_hi = int(round(ty + cfg.band_down_bl * scale_px))
    dys = {f: _gray_dy(frames[f]) for f in sorted(set(frame_ids) | set(rest_present)) if f in frames}
    polarity = _auto_polarity([dys[f] for f in rest_present], columns, y_lo, y_hi, cfg.edge_threshold)
    edges = {f: edge_rows(dy, columns, y_lo, y_hi, cfg.edge_threshold, polarity)
             for f, dy in dys.items()}
    rest_rows = np.array([np.nanmedian([edges[f][j] for f in rest_present])
                          if np.sum(np.isfinite([edges[f][j] for f in rest_present])) >= 3 else np.nan
                          for j in range(len(columns))])
    desc = ms_to_frames(cfg.descent_ms, fps)
    pers = ms_to_frames(cfg.persist_ms, fps)
    order = sorted(f for f in frame_ids if f in frames)
    strict, relaxed = {}, {}
    for j, x in enumerate(columns):
        if not np.isfinite(rest_rows[j]):
            continue
        col = {f: float(edges[f][j]) for f in edges}
        a = _arrival(col, order, rest_rows[j], cfg.tol_strict_px, cfg.descent_px, desc, pers)
        b = _arrival(col, order, rest_rows[j], cfg.tol_relaxed_px, cfg.descent_px, desc, pers)
        if a is not None:
            strict[x] = a
        if b is not None:
            relaxed[x] = b
    res.update(columns=columns, rest_rows=[float(v) for v in rest_rows], polarity=polarity,
               arrivals_strict=strict, arrivals_relaxed=relaxed,
               edges_by_frame={f: [float(v) for v in edges[f]] for f in order},
               median_edge_by_frame={f: float(np.nanmedian(edges[f])) if np.any(np.isfinite(edges[f]))
                                     else float("nan") for f in order})
    if len(strict) < cfg.min_columns:
        res["reason"] = (f"only {len(strict)} toe-zone columns show a descending sole edge that "
                         f"arrives and persists (need {cfg.min_columns})")
        return res
    ts = sorted(strict.values())
    res["t_strict"] = int(ts[min(cfg.robust_rank, len(ts)) - 1])
    res["t_early"] = int(min(min(relaxed.values()), res["t_strict"])) if relaxed else res["t_strict"]
    res["available"] = True
    return res


# ──────────────────────────────────────────────────────────────────────────────
# State machine
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EventConfig:
    pre_ms: float = 25.0
    post_ms: float = 20.0
    descend_bl_s: float = 3.0
    arrest_bl_s: float = 1.5
    base_tol_bl: float = 0.05
    sigma_k: float = 2.0
    geom_decay_bl: float = 0.05
    implausible_below_bl: float = 0.5
    airborne_clear_bl: float = 0.15
    w_image: float = 0.5
    w_geom: float = 0.25
    w_arrest: float = 0.25
    enter: float = 0.5
    enter_low: float = 0.35
    enter_high: float = 0.65
    persist_ms: float = 20.0
    settle_still_bl_s: float = 2.0
    settle_ms: float = 40.0
    use_image: bool = True
    use_geometry: bool = True
    use_arrest: bool = True


def _mean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def settle_onset(speed_bl_s: np.ndarray, start: int, end: int, fps: float,
                 still_bl_s: float = 2.0, hold_ms: float = 40.0) -> Optional[int]:
    """First array index in [start, end) beginning >= hold_ms below still_bl_s."""
    hold = ms_to_frames(hold_ms, fps)
    run = 0
    for i in range(max(0, start), min(end, len(speed_bl_s))):
        run = run + 1 if (np.isfinite(speed_bl_s[i]) and speed_bl_s[i] < still_bl_s) else 0
        if run >= hold:
            return i - hold + 1
    return None


def _entry(score: np.ndarray, airborne_seen: np.ndarray, thr: float, persist: int) -> Optional[int]:
    n = len(score)
    for i in range(n):
        if not airborne_seen[i]:
            continue
        seg = score[i:i + persist + 1]
        if len(seg) == persist + 1 and np.all(np.isfinite(seg)) and np.all(seg >= thr):
            return i
    return None


def detect_first_contact(
    features: Dict,
    front: str,
    grounds: Dict[str, "object"],      # {"toe": ContactGround, "heel": ContactGround}
    window: Tuple[int, int],           # [start, end) array indices
    fps: float,
    image: Optional[Dict] = None,      # sole_edge_arrival result
    cfg: Optional[EventConfig] = None,
) -> Dict:
    """Run the AIRBORNE -> FIRST_CONTACT -> SETTLING state machine on a window."""
    cfg = cfg or EventConfig()
    ff = features["feet"][front]
    bl = features["body_scale_median_px"]
    fidx = features["frame_idx"]
    status = features["identity_status"]
    a, b = max(0, window[0]), min(len(fidx), window[1])
    idx = np.arange(a, b)
    m = len(idx)
    pre = ms_to_frames(cfg.pre_ms, fps)
    post = ms_to_frames(cfg.post_ms, fps)
    persist = ms_to_frames(cfg.persist_ms, fps)
    img_ok = bool(cfg.use_image and image is not None and image.get("available"))

    cues = {k: np.full(m, np.nan) for k in ("geom", "arrest", "image", "score", "clearance_bl",
                                            "gconf", "d_toe", "d_heel", "tol_px")}
    for j, i in enumerate(idx):
        if status[i] != "tracked":
            continue
        geoms, arrests, clears, confs = [], [], [], []
        for p in ("toe", "heel"):
            y = ff[f"{p}_y"][i]
            g = grounds[p]
            if np.isfinite(y) and np.isfinite(g.y[i]):
                d = g.y[i] - y
                tol = cfg.base_tol_bl * bl + cfg.sigma_k * g.sigma_px[i]
                cues[f"d_{p}"][j] = d
                if p == "toe":
                    cues["tol_px"][j] = tol
                if d >= -cfg.implausible_below_bl * bl:
                    geoms.append(float(np.exp(-max(d - tol, 0.0) / (cfg.geom_decay_bl * bl))))
                    clears.append((d - tol) / bl)
                    confs.append(float(g.confidence[i]))
            vy = ff[f"{p}_vy"]
            pre_v = _mean(vy[max(0, i - pre):i])
            post_v = _mean(np.abs(vy[i + 1:i + 1 + post]))
            if np.isfinite(pre_v) and np.isfinite(post_v):
                arrests.append(float(np.clip(pre_v / (cfg.descend_bl_s * bl), 0, 1)
                                     * np.exp(-post_v / (cfg.arrest_bl_s * bl))))
        num = den = 0.0
        if geoms and cfg.use_geometry:
            k = int(np.argmax(geoms))
            cues["geom"][j] = geoms[k]
            cues["gconf"][j] = confs[k]
            num += cfg.w_geom * confs[k] * geoms[k]
            den += cfg.w_geom * confs[k]
        if clears:
            cues["clearance_bl"][j] = min(clears)
        if arrests and cfg.use_arrest:
            cues["arrest"][j] = max(arrests)
            num += cfg.w_arrest * max(arrests)
            den += cfg.w_arrest
        if img_ok:
            t = int(fidx[i])
            c = 1.0 if t >= image["t_strict"] else (0.5 if t >= image["t_early"] else 0.0)
            cues["image"][j] = c
            num += cfg.w_image * c
            den += cfg.w_image
        if den > 0:
            cues["score"][j] = num / den

    airborne = np.nan_to_num(cues["clearance_bl"], nan=-np.inf) > cfg.airborne_clear_bl
    if img_ok:
        airborne &= np.nan_to_num(cues["image"], nan=1.0) == 0.0
    airborne_seen = np.maximum.accumulate(airborne) if m else airborne

    e_mid = _entry(cues["score"], airborne_seen, cfg.enter, persist)
    e_low = _entry(cues["score"], airborne_seen, cfg.enter_low, persist)
    e_high = _entry(cues["score"], airborne_seen, cfg.enter_high, persist)

    result: Dict = {"window_frames": [int(fidx[a]), int(fidx[b - 1])] if m else None,
                    "first_contact_frame": None, "interval": None, "settling_frame": None,
                    "image_used": img_ok, "reasons": []}
    if not airborne.any():
        result["reasons"].append("no AIRBORNE evidence in the window (foot never clearly above ground band)")
    if e_mid is None:
        result["reasons"].append("contact score never reached the entry threshold with persistence")
    states = np.array(["UNKNOWN"] * m, dtype=object)
    if airborne.any():
        states[np.argmax(airborne):] = "AIRBORNE"
    if e_mid is not None:
        fc = int(idx[e_mid])
        st = settle_onset(ff["speed_bl_s"], fc, b, fps, cfg.settle_still_bl_s, cfg.settle_ms)
        states[e_mid] = "FIRST_CONTACT"
        states[e_mid + 1:] = "CONTACT"
        if st is not None:
            states[st - a:] = "SETTLING"
            result["settling_frame"] = int(fidx[st])
        lo = e_low if e_low is not None else e_mid
        hi = e_high if e_high is not None else e_mid
        result["first_contact_frame"] = int(fidx[fc])
        result["interval"] = [int(fidx[idx[min(lo, e_mid)]]), int(fidx[idx[max(hi, e_mid)]])]
        result["score_at_contact"] = float(cues["score"][e_mid])

    rows = []
    for j, i in enumerate(idx):
        rows.append({
            "frame_idx": int(fidx[i]), "timestamp": float(features["timestamp"][i]),
            "identity_status": str(status[i]), "state": str(states[j]),
            "toe_x": float(ff["toe_x"][i]), "toe_y": float(ff["toe_y"][i]),
            "toe_y_raw": float(ff["toe_y_raw"][i]), "toe_visibility": float(ff["toe_visibility"][i]),
            "heel_x": float(ff["heel_x"][i]), "heel_y": float(ff["heel_y"][i]),
            "heel_visibility": float(ff["heel_visibility"][i]),
            "ground_y_toe": float(grounds["toe"].y[i]), "ground_sigma_px": float(grounds["toe"].sigma_px[i]),
            "ground_conf": float(grounds["toe"].confidence[i]),
            "d_toe_px": cues["d_toe"][j], "d_heel_px": cues["d_heel"][j], "tol_px": cues["tol_px"][j],
            "toe_vy_px_s": float(ff["toe_vy"][i]), "heel_vy_px_s": float(ff["heel_vy"][i]),
            "foot_speed_bl_s": float(ff["speed_bl_s"][i]),
            "geom_cue": cues["geom"][j], "arrest_cue": cues["arrest"][j],
            "image_cue": cues["image"][j], "contact_score": cues["score"][j],
            "sole_edge_median_y": (image or {}).get("median_edge_by_frame", {}).get(int(fidx[i]), float("nan")),
        })
    result["rows"] = rows
    return result


def method_configs() -> Dict[str, EventConfig]:
    """Detector variants used in the controlled comparison (same cues, subsets)."""
    base = EventConfig()
    return {
        "C_toe_ground_geometry": replace(base, use_image=False, use_arrest=False),
        "D_state_machine_landmarks": replace(base, use_image=False),
        "E_hybrid": base,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Per-candidate analysis
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class WindowConfig:
    before_ms: float = 100.0       # first contact precedes the coarse (settling) peak
    after_ms: float = 80.0
    settle_from_ms: float = -25.0  # settle search start relative to the candidate
    settle_to_ms: float = 150.0
    rest_start_ms: float = 40.0    # resting-row frames: after the settle onset ...
    rest_len_ms: float = 40.0      # ... for this long


def event_window(c: int, n: int, fps: float, wcfg: Optional[WindowConfig] = None) -> Tuple[int, int]:
    wcfg = wcfg or WindowConfig()
    return (max(0, c - ms_to_frames(wcfg.before_ms, fps)),
            min(n, c + ms_to_frames(wcfg.after_ms, fps) + 1))


def frames_for_events(cands_idx: Sequence[int], frame_indices: np.ndarray, fps: float,
                      wcfg: Optional[WindowConfig] = None, edge_cfg: Optional[SoleEdgeConfig] = None) -> set:
    """Original frame indices to decode for the event windows and resting rows."""
    wcfg = wcfg or WindowConfig()
    edge_cfg = edge_cfg or SoleEdgeConfig()
    pad = ms_to_frames(edge_cfg.descent_ms, fps) + 1
    tail = ms_to_frames(wcfg.settle_to_ms + wcfg.rest_start_ms + wcfg.rest_len_ms, fps)
    need = set()
    for c in cands_idx:
        a, _ = event_window(c, len(frame_indices), fps, wcfg)
        lo = int(frame_indices[a]) - pad
        hi = int(frame_indices[min(len(frame_indices) - 1, c)]) + tail
        need.update(range(max(0, lo), hi + 1))
    return need


def analyse_candidate(
    frames: Dict[int, np.ndarray],
    features: Dict,
    front: str,
    grounds: Dict,
    c: int,
    fps: float,
    wcfg: Optional[WindowConfig] = None,
    edge_cfg: Optional[SoleEdgeConfig] = None,
    configs: Optional[Dict[str, EventConfig]] = None,
) -> Dict:
    """Image arrival + every detector variant for coarse candidate array index *c*."""
    wcfg = wcfg or WindowConfig()
    ff = features["feet"][front]
    fidx = features["frame_idx"]
    n = len(fidx)
    a, b = event_window(c, n, fps, wcfg)
    onset = settle_onset(ff["speed_bl_s"], c + ms_to_frames(wcfg.settle_from_ms, fps) if wcfg.settle_from_ms >= 0
                         else c - ms_to_frames(-wcfg.settle_from_ms, fps),
                         c + ms_to_frames(wcfg.settle_to_ms, fps), fps)
    rest_idx: List[int] = []
    if onset is not None:
        r0 = onset + ms_to_frames(wcfg.rest_start_ms, fps)
        rest_idx = [i for i in range(r0, min(n, r0 + ms_to_frames(wcfg.rest_len_ms, fps)))]
    if rest_idx:
        toe_rest = (float(np.nanmedian(ff["toe_x"][rest_idx])), float(np.nanmedian(ff["toe_y"][rest_idx])))
        heel_rest_x = float(np.nanmedian(ff["heel_x"][rest_idx]))
    else:
        toe_rest, heel_rest_x = (float("nan"), float("nan")), float("nan")
    img = sole_edge_arrival(frames, [int(fidx[i]) for i in range(a, b)], toe_rest, heel_rest_x,
                            [int(fidx[i]) for i in rest_idx], features["body_scale_median_px"],
                            fps, edge_cfg)
    if not img["available"]:
        logger.warning("Sole-edge image evidence unavailable for candidate %d: %s",
                       int(fidx[c]), img["reason"])
    events = {name: detect_first_contact(features, front, grounds, (a, b), fps, img, cfg)
              for name, cfg in (configs or method_configs()).items()}
    return {"candidate_idx": int(c), "candidate_frame": int(fidx[c]),
            "window_frames": [int(fidx[a]), int(fidx[b - 1])],
            "settle_onset_frame": int(fidx[onset]) if onset is not None else None,
            "rest_frames": [int(fidx[i]) for i in rest_idx],
            "image": img, "events": events}

"""
features.py — Stage 3: Kinematic feature engineering for FFC detection.

Given the tracked bowler's per-frame landmarks (see tracker.py), computes for
each foot:
- Foot-bottom position (heel / foot-index / ankle fallback), original pixels.
- Smoothed trajectories (median pre-filter + Savitzky-Golay; windows in ms).
- Velocity (px/s), acceleration (px/s^2) and speed in body-lengths/second.

Units
-----
- Positions: original-frame pixels.  x to the right, y downward.
- Velocity: px/s = (y_t - y_{t-1}) * fps.  Positive vy => moving down.
- Acceleration: px/s^2 = (v_t - v_{t-1}) * fps.
- Speed in BL/s: px/s divided by the bowler's torso length in px.  Thresholds
  downstream are expressed in BL/s so they do not depend on resolution.
- Temporal windows are specified in milliseconds and converted to frames with
  ``ms_to_frames`` using the actual video FPS.

Foot identity
-------------
MediaPipe's LEFT/RIGHT foot labels swap frequently in side-on views (both
feet look alike).  ``resolve_foot_tracks`` re-assigns the two foot points to
two continuous tracks "A" and "B" by minimum frame-to-frame displacement, and
records which MediaPipe label fed each track.  Anatomical left/right is
reported only when one label dominates a track.

Missing values are NaN; short gaps (<= ``max_interp_ms``) are interpolated,
longer gaps stay NaN and are never bridged.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.signal import medfilt, savgol_filter
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

logger = logging.getLogger(__name__)

_DEFAULT_SMOOTH_WINDOW = 7   # frames (used when calling smooth_1d directly)
_DEFAULT_SAVGOL_ORDER = 2


def ms_to_frames(ms: float, fps: float, min_frames: int = 1, odd: bool = False) -> int:
    """Convert a duration in milliseconds to a frame count at *fps*."""
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be positive and finite, got {fps}")
    n = max(min_frames, int(round(ms / 1000.0 * fps)))
    if odd and n % 2 == 0:
        n += 1
    return n


def _fill_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN runs of length <= max_gap bounded on both sides."""
    out = values.astype(float).copy()
    n = len(out)
    finite = np.isfinite(out)
    i = 0
    while i < n:
        if finite[i]:
            i += 1
            continue
        j = i
        while j < n and not finite[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [out[i - 1], out[j]])
        i = j
    return out


def _segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    segs, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        segs.append((i, j))
        i = j
    return segs


def smooth_1d(
    values: np.ndarray,
    window: int = _DEFAULT_SMOOTH_WINDOW,
    polyorder: int = _DEFAULT_SAVGOL_ORDER,
    max_gap: Optional[int] = None,
    median_window: int = 0,
) -> np.ndarray:
    """
    Smooth a 1-D array that may contain NaN.

    1. Interpolate NaN gaps of at most ``max_gap`` frames (default: window).
    2. Optionally median-filter (``median_window`` frames, odd) to remove
       single-frame landmark spikes.
    3. Savitzky-Golay filter each contiguous finite segment separately
       (moving average if scipy is missing or the segment is short).
    Long gaps remain NaN; values are never carried across them.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 3:
        return values.copy()
    window = max(3, window | 1)
    polyorder = min(polyorder, window - 1)
    max_gap = window if max_gap is None else max_gap

    work = _fill_short_gaps(values, max_gap)
    out = np.full(n, np.nan)
    for a, b in _segments(np.isfinite(work)):
        seg = work[a:b]
        if median_window >= 3 and _HAS_SCIPY and len(seg) >= median_window:
            seg = medfilt(seg, kernel_size=median_window | 1)
        if len(seg) >= window and _HAS_SCIPY:
            out[a:b] = savgol_filter(seg, window_length=window, polyorder=polyorder)
        elif len(seg) >= 3:
            w = min(window, len(seg) if len(seg) % 2 else len(seg) - 1)
            out[a:b] = _moving_average(seg, w)
        else:
            out[a:b] = seg
    return out


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded uniform moving average."""
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def compute_velocity(position: np.ndarray, dt: float) -> np.ndarray:
    """First-order finite difference, units of position per second. NaN-safe."""
    if dt <= 0 or not np.isfinite(dt):
        logger.warning("dt=%s is not positive; velocity will be NaN.", dt)
        return np.full(len(position), float("nan"))
    vel = np.full(len(position), float("nan"))
    for i in range(1, len(position)):
        if np.isfinite(position[i]) and np.isfinite(position[i - 1]):
            vel[i] = (position[i] - position[i - 1]) / dt
    return vel


def compute_acceleration(velocity: np.ndarray, dt: float) -> np.ndarray:
    """First-order finite difference of velocity (units per second^2)."""
    if dt <= 0 or not np.isfinite(dt):
        return np.full(len(velocity), float("nan"))
    acc = np.full(len(velocity), float("nan"))
    for i in range(1, len(velocity)):
        if np.isfinite(velocity[i]) and np.isfinite(velocity[i - 1]):
            acc[i] = (velocity[i] - velocity[i - 1]) / dt
    return acc


def compute_motion_magnitude(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Frame-to-frame Euclidean displacement in pixels/frame. NaN-safe."""
    n = len(x)
    motion = np.full(n, float("nan"))
    for i in range(1, n):
        if np.isfinite(x[i]) and np.isfinite(x[i-1]) and \
           np.isfinite(y[i]) and np.isfinite(y[i-1]):
            motion[i] = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
    return motion


def reject_outliers(values: np.ndarray, window: int, n_sigma: float = 3.0,
                    floor: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hampel filter: set to NaN samples deviating from the rolling median by
    more than max(n_sigma * 1.4826 * MAD, floor).  Returns (cleaned, outlier_mask).
    Used to drop short landmark glitches (e.g. a foot point jumping onto the
    other foot for a few frames).
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    half = max(1, window // 2)
    out = values.copy()
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        if not np.isfinite(values[i]):
            continue
        seg = values[max(0, i - half):min(n, i + half + 1)]
        seg = seg[np.isfinite(seg)]
        if len(seg) < 3:
            continue
        med = float(np.median(seg))
        thr = max(n_sigma * 1.4826 * float(np.median(np.abs(seg - med))), floor)
        if abs(values[i] - med) > thr:
            out[i] = np.nan
            mask[i] = True
    return out, mask


def compute_speed(x: np.ndarray, y: np.ndarray, fps: float, baseline_frames: int) -> np.ndarray:
    """
    Speed (px/s) by central difference over ``baseline_frames`` frames:
    |p(t+h) - p(t-h)| / (2h/fps), h = baseline_frames // 2 (>= 1).
    A fixed time baseline keeps landmark jitter from being amplified at
    high FPS.  NaN where either endpoint is missing; one-sided at the edges.
    """
    n = len(x)
    h = max(1, baseline_frames // 2)
    sp = np.full(n, np.nan)
    for t in range(n):
        a, b = max(0, t - h), min(n - 1, t + h)
        if b == a:
            continue
        if np.isfinite(x[a]) and np.isfinite(x[b]) and np.isfinite(y[a]) and np.isfinite(y[b]):
            sp[t] = float(np.hypot(x[b] - x[a], y[b] - y[a])) * fps / (b - a)
    return sp


def central_velocity(values: np.ndarray, fps: float, baseline_frames: int) -> np.ndarray:
    """
    Signed central-difference velocity (units/s) over ``baseline_frames``:
    (v(t+h) - v(t-h)) / (2h/fps), h = max(1, baseline_frames // 2).
    NaN where an endpoint is missing; one-sided at the array edges.
    """
    n = len(values)
    h = max(1, baseline_frames // 2)
    out = np.full(n, np.nan)
    for t in range(n):
        a, b = max(0, t - h), min(n - 1, t + h)
        if b > a and np.isfinite(values[a]) and np.isfinite(values[b]):
            out[t] = (values[b] - values[a]) * fps / (b - a)
    return out


def estimate_foot_bottom(
    heel_xy: Optional[Tuple[float, float]],
    toe_xy: Optional[Tuple[float, float]],
    ankle_xy: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """
    Bottom-of-foot estimate: heel+toe (mean x, lowest y) > heel > toe > ankle.
    Returns (x, y) in pixels, or None if nothing is available.
    """
    if heel_xy is not None and toe_xy is not None:
        return ((heel_xy[0] + toe_xy[0]) / 2.0, max(heel_xy[1], toe_xy[1]))
    if heel_xy is not None:
        return heel_xy
    if toe_xy is not None:
        return toe_xy
    return ankle_xy


def resolve_foot_tracks(
    left: np.ndarray,
    right: np.ndarray,
    max_gap: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Re-assign per-frame LEFT/RIGHT foot points to two continuous tracks.

    Parameters
    ----------
    left, right : (n, 2) arrays of foot points labelled LEFT / RIGHT by
        MediaPipe (NaN when missing).
    max_gap : frames; after a longer gap the tracks are re-initialised from
        the labels (identity across that gap is unknown).

    Returns
    -------
    (track_a, track_b, label_a, swapped) where label_a[i] is "LEFT"/"RIGHT"/""
    — the MediaPipe label assigned to track A at frame i — and swapped[i] is
    True when the labels were exchanged relative to the previous frame.
    """
    n = len(left)
    a = np.full((n, 2), np.nan)
    b = np.full((n, 2), np.nan)
    label_a = np.array([""] * n, dtype=object)
    swapped = np.zeros(n, dtype=bool)
    last_a = last_b = None
    last_seen = -10 ** 9
    a_is_left = True

    for i in range(n):
        pl, pr = left[i], right[i]
        ok_l, ok_r = bool(np.all(np.isfinite(pl))), bool(np.all(np.isfinite(pr)))
        if not ok_l and not ok_r:
            continue
        if last_a is None or i - last_seen > max_gap:
            a_is_left = True
            if ok_l:
                a[i] = pl
            if ok_r:
                b[i] = pr
        else:
            def d(p, q):
                return float(np.hypot(*(p - q))) if q is not None else 0.0
            if ok_l and ok_r:
                straight = d(pl, last_a) + d(pr, last_b)
                crossed = d(pl, last_b) + d(pr, last_a)
                new_a_is_left = straight <= crossed
            else:
                p = pl if ok_l else pr
                near_a = d(p, last_a) <= d(p, last_b)
                new_a_is_left = near_a if ok_l else not near_a
            swapped[i] = new_a_is_left != a_is_left
            a_is_left = new_a_is_left
            src_a, src_b = (pl, pr) if a_is_left else (pr, pl)
            ok_a, ok_b = (ok_l, ok_r) if a_is_left else (ok_r, ok_l)
            if ok_a:
                a[i] = src_a
            if ok_b:
                b[i] = src_b
        if np.all(np.isfinite(a[i])):
            last_a = a[i].copy()
            label_a[i] = "LEFT" if a_is_left else "RIGHT"
        if np.all(np.isfinite(b[i])):
            last_b = b[i].copy()
        if last_a is None and last_b is not None:
            last_a = last_b.copy()
        if last_b is None and last_a is not None:
            last_b = last_a.copy()
        last_seen = i
    return a, b, label_a, swapped


def build_bowler_features(
    records: "List",          # List[LandmarkRecord] for the target only
    fps: float,
    smoothing_ms: float = 30.0,
    median_ms: float = 20.0,
    max_interp_ms: float = 25.0,
    outlier_window_ms: float = 60.0,
    outlier_floor_bl: float = 0.15,
    speed_baseline_ms: float = 20.0,
    contact_smoothing_ms: float = 15.0,
    contact_velocity_ms: float = 10.0,
) -> Dict:
    """
    Build per-foot kinematic tables for the tracked bowler.

    Returns a dict with frame-aligned arrays:
        frame_idx, timestamp, identity_status, identity_ok, body_scale_px
        (per frame), body_scale_median_px, hip_x, label_swaps,
        feet: {"A": table, "B": table}
    Each foot table has: frame_idx, x_raw, y_raw, x, y, vx, vy, ay
    (px/s, px/s^2), speed_px_s, speed_bl_s, visibility, reliable,
    mp_label ("LEFT"/"RIGHT"/"" per frame), and per-landmark contact tracks
    toe_x, toe_y, toe_y_raw, toe_vy, toe_visibility (same for heel).  The
    per-landmark tracks follow the same label-swap resolution as the foot
    track, are outlier-cleaned, and use lighter smoothing
    (``contact_smoothing_ms``) so the moment of contact is not blurred by the
    30 ms trajectory smoothing; their vertical velocity (px/s, +ve = down) is
    a central difference over ``contact_velocity_ms``.
    """
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be positive and finite, got {fps}")
    n = len(records)
    dt = 1.0 / fps
    win = ms_to_frames(smoothing_ms, fps, min_frames=3, odd=True)
    med = ms_to_frames(median_ms, fps, min_frames=1, odd=True)
    max_gap = ms_to_frames(max_interp_ms, fps)

    frame_idx = np.array([r.frame_idx for r in records], dtype=int)
    timestamps = np.array([r.timestamp for r in records], dtype=float)
    status = np.array([getattr(r, "identity_status", "tracked" if r.pose_detected else "gap")
                       for r in records], dtype=object)
    identity_ok = status == "tracked"
    scale = np.array([getattr(r, "body_scale_px", np.nan) or np.nan for r in records], dtype=float)
    hip_x = np.array([getattr(r, "hip_x", np.nan) for r in records], dtype=float)
    finite_scale = scale[np.isfinite(scale)]
    scale_med = float(np.median(finite_scale)) if len(finite_scale) else float("nan")

    pts = {}
    vis = {}
    for side in ("LEFT", "RIGHT"):
        p = np.full((n, 2), np.nan)
        v = np.zeros(n)
        for i, rec in enumerate(records):
            heel = rec.get_xy(f"{side}_HEEL")
            toe = rec.get_xy(f"{side}_FOOT_INDEX")
            ankle = rec.get_xy(f"{side}_ANKLE")
            bottom = estimate_foot_bottom(heel, toe, ankle)
            if bottom is not None:
                p[i] = bottom
                vals = [rec.get_visibility(f"{side}_{k}") for k in ("HEEL", "FOOT_INDEX")]
                v[i] = float(np.mean(vals))
        pts[side], vis[side] = p, v

    ta, tb, label_a, swapped = resolve_foot_tracks(pts["LEFT"], pts["RIGHT"], max_gap)
    label_b = np.array([("RIGHT" if l == "LEFT" else "LEFT") if l else "" for l in label_a],
                       dtype=object)
    vis_a = np.where(label_a == "LEFT", vis["LEFT"], vis["RIGHT"])
    vis_b = np.where(label_a == "LEFT", vis["RIGHT"], vis["LEFT"])

    out_win = ms_to_frames(outlier_window_ms, fps, min_frames=3, odd=True)
    floor_px = outlier_floor_bl * scale_med if np.isfinite(scale_med) else 0.0
    base = ms_to_frames(speed_baseline_ms, fps, min_frames=2)
    feet: Dict[str, Dict[str, np.ndarray]] = {}
    n_outliers = 0
    cwin = ms_to_frames(contact_smoothing_ms, fps, min_frames=3, odd=True)
    cbase = ms_to_frames(contact_velocity_ms, fps, min_frames=2)
    for name, raw, lab, v in (("A", ta, label_a, vis_a), ("B", tb, label_b, vis_b)):
        parts = {}
        for kind, lm in (("toe", "FOOT_INDEX"), ("heel", "HEEL")):
            px = np.full(n, np.nan)
            py = np.full(n, np.nan)
            pv = np.zeros(n)
            for i, rec in enumerate(records):
                if not lab[i]:
                    continue
                xy = rec.get_xy(f"{lab[i]}_{lm}")
                if xy is not None:
                    px[i], py[i] = xy
                    pv[i] = rec.get_visibility(f"{lab[i]}_{lm}")
            qx, ox = reject_outliers(px, out_win, floor=floor_px)
            qy, oy = reject_outliers(py, out_win, floor=floor_px)
            bad_p = ox | oy
            qx[bad_p] = np.nan
            qy[bad_p] = np.nan
            ys = smooth_1d(qy, window=cwin, max_gap=max_gap)
            parts.update({
                f"{kind}_x": smooth_1d(qx, window=cwin, max_gap=max_gap),
                f"{kind}_y": ys,
                f"{kind}_y_raw": py,
                f"{kind}_vy": central_velocity(ys, fps, cbase),
                f"{kind}_visibility": np.where(np.isfinite(qy), pv, 0.0),
            })
        cx, mx = reject_outliers(raw[:, 0], out_win, floor=floor_px)
        cy, my = reject_outliers(raw[:, 1], out_win, floor=floor_px)
        bad = mx | my
        cx[bad] = np.nan
        cy[bad] = np.nan
        n_outliers += int(bad.sum())
        x = smooth_1d(cx, window=win, max_gap=max_gap, median_window=med)
        y = smooth_1d(cy, window=win, max_gap=max_gap, median_window=med)
        vx = compute_velocity(x, dt)
        vy = compute_velocity(y, dt)
        speed = compute_speed(x, y, fps, base)
        feet[name] = {
            "frame_idx": frame_idx,
            "x_raw": raw[:, 0], "y_raw": raw[:, 1], "outlier": bad,
            "x": x, "y": y, "vx": vx, "vy": vy,
            "ay": compute_acceleration(vy, dt),
            "speed_px_s": speed,
            "speed_bl_s": speed / scale_med if np.isfinite(scale_med) else np.full(n, np.nan),
            "visibility": np.where(np.isfinite(raw[:, 0]), v, 0.0),
            "reliable": np.isfinite(raw[:, 0]) & np.isfinite(x),
            "mp_label": lab,
            **parts,
        }

    logger.info(
        "Bowler features: %d frames, identity-tracked=%d, body scale=%.1fpx, "
        "smoothing=%d frames (%.0f ms), MediaPipe L/R label swaps=%d, outlier foot points=%d",
        n, int(identity_ok.sum()), scale_med, win, smoothing_ms, int(swapped.sum()), n_outliers,
    )
    return {
        "frame_idx": frame_idx,
        "timestamp": timestamps,
        "identity_status": status,
        "identity_ok": identity_ok,
        "body_scale_px": scale,
        "body_scale_median_px": scale_med,
        "hip_x": hip_x,
        "label_swaps": int(swapped.sum()),
        "outlier_points": n_outliers,
        "smoothing_frames": win,
        "feet": feet,
    }


def _first_stance_onset(speed_bl_s: np.ndarray, dist_bl: np.ndarray, ok: np.ndarray,
                        start: int, still_bl_s: float, near_bl: float,
                        min_frames: int) -> Optional[int]:
    """First index >= start beginning a run of >= min_frames still, near-ground frames."""
    cond = ok & (np.nan_to_num(speed_bl_s, nan=np.inf) < still_bl_s) & \
        (np.abs(np.nan_to_num(dist_bl, nan=np.inf)) < near_bl)
    run = 0
    for i in range(start, len(cond)):
        run = run + 1 if cond[i] else 0
        if run >= min_frames:
            return i - min_frames + 1
    return None


def detect_delivery_phase(
    features: Dict,
    dist_px: Dict[str, np.ndarray],
    fps: float,
    bound_height_bl: float = 0.4,
    min_bound_ms: float = 40.0,
    still_bl_s: float = 2.0,
    near_ground_bl: float = 0.25,
    min_stance_ms: float = 40.0,
    window_ms: float = 500.0,
) -> Optional[Dict]:
    """
    Locate the pre-delivery bound and the order of the two landings after it.

    The bound is the identity-confirmed run (>= ``min_bound_ms``) in which BOTH
    feet are more than ``bound_height_bl`` body lengths above the local ground,
    choosing the run with the highest mean clearance.  After the bound, the
    first foot to settle (still and near the ground for ``min_stance_ms``) is
    the back foot; the other foot is the front foot, and FFC is searched in
    [bound end, bound end + ``window_ms``].

    ``dist_px[name]`` is the signed ground distance of foot track *name*
    (ground.signed_ground_distance).  Returns None if no bound is found.
    """
    bl = features["body_scale_median_px"]
    ok = features["identity_ok"]
    da, db = dist_px["A"] / bl, dist_px["B"] / bl
    clear = np.fmin(da, db)
    both_up = ok & np.isfinite(clear) & (clear > bound_height_bl)
    min_bound = ms_to_frames(min_bound_ms, fps)
    runs = [(a, b) for a, b in _segments(both_up) if b - a >= min_bound]
    if not runs:
        return None
    a, b = max(runs, key=lambda r: float(np.mean(clear[r[0]:r[1]])))
    min_st = ms_to_frames(min_stance_ms, fps)
    onset = {}
    for name, d in (("A", da), ("B", db)):
        ft = features["feet"][name]
        onset[name] = _first_stance_onset(ft["speed_bl_s"], d, ok & ft["reliable"], b,
                                          still_bl_s, near_ground_bl, min_st)
    if onset["A"] is None and onset["B"] is None:
        return None
    if onset["B"] is None or (onset["A"] is not None and onset["A"] < onset["B"]):
        back, front = "A", "B"
    else:
        back, front = "B", "A"
    n = len(features["frame_idx"])
    fi = features["frame_idx"]
    return {
        "bound_start_frame": int(fi[a]), "bound_end_frame": int(fi[b - 1]),
        "bound_mean_clearance_bl": round(float(np.mean(clear[a:b])), 3),
        "back_foot": back, "front_foot": front,
        "back_foot_stance_onset_frame": int(fi[onset[back]]) if onset[back] is not None else None,
        "front_foot_stance_onset_frame": int(fi[onset[front]]) if onset[front] is not None else None,
        "search_window_array": (int(b), int(min(n, b + ms_to_frames(window_ms, fps)))),
        "search_window_frames": [int(fi[b]), int(fi[min(n, b + ms_to_frames(window_ms, fps)) - 1])],
    }


def _anatomical_side(features: Dict, chosen: str, min_agreement: float) -> Tuple[str, Optional[float]]:
    labels = features["feet"][chosen]["mp_label"]
    lab = labels[labels != ""]
    frac_left = float(np.mean(lab == "LEFT")) if len(lab) else float("nan")
    if np.isfinite(frac_left) and frac_left >= min_agreement:
        return "LEFT", frac_left
    if np.isfinite(frac_left) and frac_left <= 1 - min_agreement:
        return "RIGHT", frac_left
    return "UNRESOLVED", frac_left if np.isfinite(frac_left) else None


def select_front_foot(features: Dict, delivery: Optional[Dict] = None,
                      top_fraction: float = 0.05,
                      min_agreement: float = 0.8) -> Tuple[Optional[str], Dict]:
    """
    Decide which foot track (A/B) is the front (landing) foot.

    Primary evidence (``delivery`` from detect_delivery_phase): the foot that
    lands second after the pre-delivery bound.  Fallback: which foot is ahead
    in the direction of travel at the longest strides (identity-confirmed
    frames only); returns (None, evidence) when agreement < ``min_agreement``.
    The anatomical side is reported only if one MediaPipe label dominates the
    chosen track.
    """
    if delivery is not None and delivery.get("front_foot"):
        chosen = delivery["front_foot"]
        anat, frac_left = _anatomical_side(features, chosen, min_agreement)
        return chosen, {
            "method": "second_landing_after_pre_delivery_bound",
            "decision": chosen,
            "delivery_phase": {k: v for k, v in delivery.items() if k != "search_window_array"},
            "mediapipe_label_fraction_left": round(frac_left, 3) if frac_left is not None else None,
            "mediapipe_label_majority": anat,
            "anatomical_side_status": "UNVERIFIED (MediaPipe left/right labels swap in side-on views)",
            "label_swaps_total": features["label_swaps"],
        }

    fa, fb = features["feet"]["A"], features["feet"]["B"]
    ok = features["identity_ok"] & np.isfinite(fa["x"]) & np.isfinite(fb["x"])
    hip = features["hip_x"]
    ev: Dict = {"method": "leading_foot_at_longest_strides"}
    fin = np.where(np.isfinite(hip))[0]
    if ok.sum() < 10 or len(fin) < 2:
        ev["decision"] = "AMBIGUOUS"
        ev["reason"] = "insufficient identity-confirmed frames with both feet"
        return None, ev
    direction = float(np.sign(hip[fin[-1]] - hip[fin[0]])) or 1.0
    lead = (fa["x"] - fb["x"]) * direction        # > 0 => A ahead
    sep = np.abs(fa["x"] - fb["x"])
    idx = np.where(ok)[0]
    k = max(5, int(round(top_fraction * len(idx))))
    top = idx[np.argsort(sep[idx])[-k:]]
    frac_a = float(np.mean(lead[top] > 0))
    ev.update({
        "travel_direction": "right_to_left" if direction < 0 else "left_to_right",
        "frames_considered": int(k),
        "frame_range_considered": [int(features["frame_idx"][top].min()),
                                   int(features["frame_idx"][top].max())],
        "fraction_track_A_leading": round(frac_a, 3),
        "max_stride_bl": round(float(sep[top].max() / features["body_scale_median_px"]), 3),
    })
    if frac_a >= min_agreement:
        chosen = "A"
    elif frac_a <= 1 - min_agreement:
        chosen = "B"
    else:
        ev["decision"] = "AMBIGUOUS"
        return None, ev

    anat, frac_left = _anatomical_side(features, chosen, min_agreement)
    ev.update({
        "decision": chosen,
        "warning": "no pre-delivery bound found; front foot from stride fallback",
        "mediapipe_label_fraction_left": round(frac_left, 3) if frac_left is not None else None,
        "mediapipe_label_majority": anat,
        "anatomical_side_status": "UNVERIFIED (MediaPipe left/right labels swap in side-on views)",
        "label_swaps_total": features["label_swaps"],
    })
    return chosen, ev

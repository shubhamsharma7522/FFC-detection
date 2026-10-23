"""
ground.py — Stage 3a: Local ground reference under the tracked bowler.

The ground under the bowler is NOT assumed to be one global horizontal line.
In a side-on clip filmed from an elevated position, the image row of the
ground changes with depth, and the bowler's path is rarely parallel to the
image plane.  We therefore estimate the ground *locally*, from the bowler's
own feet:

1. Stance detection: a foot whose smoothed speed stays below
   ``still_bl_s`` body-lengths/second for at least ``min_stance_ms`` is
   assumed to rest on the ground.  Its foot-bottom points are ground samples
   ``(x, y)`` in original-frame pixels.  Only frames where the target identity
   is confirmed ("tracked") are used, so feet of other players never enter
   the fit.
2. Local fit: ``LocalGroundModel.y_at(x)`` returns a Gaussian-kernel weighted
   linear (or constant, if samples have little x-spread) fit of the samples
   around ``x``, so the ground row may vary along the image.

Limitations (reported, not hidden):
- Near the landing spot, the ground samples often come mostly from the front
  foot's own post-contact stance.  The model reports how many independent
  stance segments support each estimate; with a single segment it is
  "self-referenced" and its confidence is halved.  Ground proximity alone must
  never decide the first contact frame — it is combined with motion and image
  evidence in later stages.
- Pose landmarks approximate the shoe bottom; they are not the exact shoe
  boundary.

Sign convention: ``d = y_ground(x) - y_foot``  (image y grows downward)
    d > 0  foot above the ground,  d ~ 0 at ground level,
    d < 0  landmark below the ground estimate.  Values below
    ``-max_below_bl`` body lengths are flagged implausible (NaN), never
    treated as contact.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GroundSample:
    x: float
    y: float
    frame_idx: int
    foot: str
    segment_id: int


@dataclass
class GroundEstimate:
    y: float               # ground row at x (pixels), NaN if unavailable
    confidence: float      # 0..1 heuristic quality, NOT a probability
    n_effective: float     # kernel-weighted effective sample count
    n_segments: int        # independent stance segments with weight > 5%
    residual_mad_px: float


def find_stance_runs(
    speed_bl_s: np.ndarray,
    valid: np.ndarray,
    still_bl_s: float,
    min_frames: int,
) -> List[Tuple[int, int]]:
    """
    Return [start, end) array-index runs where ``speed < still_bl_s`` and
    ``valid`` hold for at least ``min_frames`` consecutive frames.
    """
    ok = valid & np.isfinite(speed_bl_s) & (np.nan_to_num(speed_bl_s, nan=np.inf) < still_bl_s)
    runs: List[Tuple[int, int]] = []
    i, n = 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        if j - i >= min_frames:
            runs.append((i, j))
        i = j
    return runs


@dataclass
class LocalGroundModel:
    samples: List[GroundSample]
    bandwidth_px: float
    body_scale_px: float
    min_effective_samples: float = 5.0
    notes: List[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return len(self.samples) >= self.min_effective_samples

    def estimate(self, x: float) -> GroundEstimate:
        """Locally weighted ground row at image column *x*."""
        nan = GroundEstimate(float("nan"), 0.0, 0.0, 0, float("nan"))
        if not self.available or not np.isfinite(x):
            return nan
        xs = np.array([s.x for s in self.samples])
        ys = np.array([s.y for s in self.samples])
        seg = np.array([s.segment_id for s in self.samples])
        w = np.exp(-0.5 * ((xs - x) / self.bandwidth_px) ** 2)
        sw = w.sum()
        if sw <= 1e-9:
            return nan
        n_eff = float(sw ** 2 / np.sum(w ** 2))
        if n_eff < self.min_effective_samples:
            return GroundEstimate(float("nan"), 0.0, n_eff, 0, float("nan"))

        wn = w / sw
        mx = float(np.sum(wn * xs))
        my = float(np.sum(wn * ys))
        var_x = float(np.sum(wn * (xs - mx) ** 2))
        if np.sqrt(var_x) > 0.2 * self.bandwidth_px:
            slope = float(np.sum(wn * (xs - mx) * (ys - my)) / var_x)
        else:
            slope = 0.0  # too little x-spread: local constant
        y_hat = my + slope * (x - mx)
        resid = ys - (my + slope * (xs - mx))
        mad = float(np.median(np.abs(resid[w > 0.05 * w.max()])))

        seg_weight: Dict[int, float] = {}
        for s_id, wi in zip(seg, wn):
            seg_weight[int(s_id)] = seg_weight.get(int(s_id), 0.0) + float(wi)
        n_segments = sum(1 for v in seg_weight.values() if v > 0.05)

        conf = min(1.0, n_eff / 20.0) * float(np.exp(-mad / max(0.1 * self.body_scale_px, 1.0)))
        if n_segments < 2:
            conf *= 0.5
        return GroundEstimate(float(y_hat), float(np.clip(conf, 0, 1)), n_eff, n_segments, mad)

    def summary(self) -> Dict:
        return {
            "method": "local_kernel_fit_of_bowler_stance_samples",
            "n_samples": len(self.samples),
            "n_segments": len({s.segment_id for s in self.samples}),
            "bandwidth_px": round(self.bandwidth_px, 2),
            "body_scale_px": round(self.body_scale_px, 2),
            "available": self.available,
            "notes": self.notes,
        }


def fit_local_ground(
    feet: Dict[str, Dict[str, np.ndarray]],
    identity_ok: np.ndarray,
    body_scale_px: float,
    fps: float,
    still_bl_s: float = 2.0,
    min_stance_ms: float = 40.0,
    bandwidth_bl: float = 1.5,
    exclude: Optional[Callable[[GroundSample], bool]] = None,
) -> LocalGroundModel:
    """
    Build a ``LocalGroundModel`` from stance phases of the bowler's feet.

    ``feet[name]`` must provide "x", "y" (smoothed foot-bottom, px),
    "speed_bl_s" and "reliable" arrays aligned with ``identity_ok``.
    ``exclude(sample) -> True`` drops samples, e.g. the front foot's own
    post-landing plant, to obtain an estimate that is independent of the
    contact being measured.
    """
    from features import ms_to_frames  # local import avoids a cycle

    min_frames = ms_to_frames(min_stance_ms, fps)
    samples: List[GroundSample] = []
    seg_id = 0
    for name, ft in feet.items():
        valid = ft["reliable"] & identity_ok & np.isfinite(ft["x"]) & np.isfinite(ft["y"])
        for a, b in find_stance_runs(ft["speed_bl_s"], valid, still_bl_s, min_frames):
            seg = [GroundSample(float(ft["x"][i]), float(ft["y"][i]),
                                int(ft["frame_idx"][i]), name, seg_id) for i in range(a, b)]
            if exclude is not None:
                seg = [s for s in seg if not exclude(s)]
            if seg:
                samples.extend(seg)
                seg_id += 1

    model = LocalGroundModel(samples=samples,
                             bandwidth_px=bandwidth_bl * body_scale_px,
                             body_scale_px=body_scale_px)
    if not model.available:
        model.notes.append("Too few stance samples; ground reference unavailable.")
        logger.warning("Local ground model unavailable (%d samples).", len(samples))
    else:
        logger.info("Local ground model: %d samples from %d stance segments.",
                    len(samples), seg_id)
    return model


def signed_ground_distance(
    model: LocalGroundModel,
    foot_x: np.ndarray,
    foot_y: np.ndarray,
    max_below_bl: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-frame signed distance ``d = y_ground(x) - y_foot`` in pixels.

    Returns (distance_px, ground_y_px, ground_confidence).  Distances below
    ``-max_below_bl * body_scale`` are implausible and set to NaN
    (confidence 0).
    """
    n = len(foot_x)
    dist = np.full(n, np.nan)
    gy = np.full(n, np.nan)
    conf = np.zeros(n)
    limit = -max_below_bl * model.body_scale_px
    for i in range(n):
        if not (np.isfinite(foot_x[i]) and np.isfinite(foot_y[i])):
            continue
        est = model.estimate(float(foot_x[i]))
        if not np.isfinite(est.y):
            continue
        d = est.y - float(foot_y[i])
        gy[i] = est.y
        if d < limit:
            continue
        dist[i] = d
        conf[i] = est.confidence
    return dist, gy, conf


@dataclass
class ContactGround:
    """Ground row used for contact decisions, with its uncertainty."""
    y: np.ndarray            # px, NaN where unavailable
    sigma_px: np.ndarray     # 1-sigma uncertainty, px
    confidence: np.ndarray   # 0..1 heuristic
    independent: bool        # True if the front foot's own plant was excluded
    notes: List[str] = field(default_factory=list)


def contact_ground(
    full: LocalGroundModel,
    independent: Optional[LocalGroundModel],
    xs: np.ndarray,
    min_sigma_px: float = 1.0,
) -> ContactGround:
    """
    Ground row and uncertainty along foot positions *xs* for contact tests.

    Uses the independent model (own landing plant excluded) where it has an
    estimate, otherwise the full model (flagged "self-referenced").  The
    uncertainty combines the fit's residual MAD with half the disagreement
    between the two models:  sigma = sqrt(mad^2 + (dy/2)^2), floored at
    ``min_sigma_px``.  Where only one model exists, sigma = max(mad, 0.1 BL).
    """
    n = len(xs)
    y = np.full(n, np.nan)
    sig = np.full(n, np.nan)
    conf = np.zeros(n)
    used_indep = False
    for i, x in enumerate(xs):
        ef = full.estimate(float(x)) if np.isfinite(x) else None
        ei = independent.estimate(float(x)) if (independent is not None and np.isfinite(x)) else None
        if ei is not None and np.isfinite(ei.y):
            used_indep = True
            d = (ef.y - ei.y) if (ef is not None and np.isfinite(ef.y)) else float("nan")
            s = np.sqrt(ei.residual_mad_px ** 2 + (d / 2.0) ** 2) if np.isfinite(d) \
                else max(ei.residual_mad_px, 0.1 * full.body_scale_px)
            y[i], sig[i], conf[i] = ei.y, max(s, min_sigma_px), ei.confidence
        elif ef is not None and np.isfinite(ef.y):
            y[i] = ef.y
            sig[i] = max(ef.residual_mad_px, 0.1 * full.body_scale_px, min_sigma_px)
            conf[i] = ef.confidence * 0.5
    notes = [] if used_indep else ["ground near landing is self-referenced (own plant included)"]
    return ContactGround(y=y, sigma_px=sig, confidence=conf, independent=used_indep, notes=notes)

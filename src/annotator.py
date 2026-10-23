"""
annotator.py — Stage 6: Annotated video, contact clip, diagnostic images and plots.

Text drawn with OpenCV's Hershey fonts supports ASCII only, so overlay text
is restricted to ASCII ("+/-" instead of the plus-minus sign, "-" instead
of dashes).  The input video is never modified.

Annotated video timing: frames are written at the source FPS.  The predicted
frame is additionally repeated for ``hold_seconds`` and labelled "HOLD" so it
is visible during playback; the frame number and original timestamp shown on
every frame are the ORIGINAL values.  A separate slow-motion contact clip is
written for the interval around the prediction.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def _label(img: np.ndarray, text: str, org: Tuple[int, int], scale: float = 0.5,
           color=(255, 255, 255), thick: int = 1) -> None:
    text = _ascii(text)
    (tw, th), _ = cv2.getTextSize(text, _FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), _FONT, scale, color, thick, cv2.LINE_AA)


def _open_writer(path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    if not path.parent.exists():
        raise RuntimeError(f"Output directory does not exist: {path.parent}")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path} (codec mp4v unavailable?)")
    return writer


def _check_written(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Video writer produced no data: {path}")


def draw_overlay(frame: np.ndarray, frame_idx: int, ts: float, record, front_xy,
                 ground_y: Optional[float], event: Optional[Dict] = None,
                 ground_sigma: Optional[float] = None) -> np.ndarray:
    """
    Draw the tracked bowler box, the front-toe point, the local ground estimate
    (with its +/- sigma band) and the event labels.

    ``event`` = {"predicted", "interval" [lo, hi], "settling", "confidence"}.
    The predicted first-contact frame, the other frames of its uncertainty
    interval and the (later) settling frame get distinct labels, so settling
    is never shown as the contact event.
    """
    img = frame.copy()
    if record is not None and record.bbox is not None:
        x1, y1, x2, y2 = (int(v) for v in record.bbox)
        color = (0, 200, 0) if record.identity_status == "tracked" else (0, 165, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        _label(img, f"bowler [{record.identity_status}]", (x1, max(14, y1 - 6)), 0.4, color)
    if front_xy is not None and all(np.isfinite(front_xy)):
        fx, fy = int(front_xy[0]), int(front_xy[1])
        cv2.circle(img, (fx, fy), 5, (0, 255, 255), 1, cv2.LINE_AA)
        if ground_y is not None and np.isfinite(ground_y):
            gy = int(round(ground_y))
            cv2.line(img, (fx - 35, gy), (fx + 35, gy), (255, 128, 0), 1, cv2.LINE_AA)
            if ground_sigma is not None and np.isfinite(ground_sigma):
                for yy in (gy - int(round(ground_sigma)), gy + int(round(ground_sigma))):
                    cv2.line(img, (fx - 35, yy), (fx + 35, yy), (170, 90, 0), 1, cv2.LINE_AA)
            _label(img, "ground est. +/- sigma", (fx + 40, gy + 4), 0.35, (255, 170, 60))
    _label(img, f"frame {frame_idx}  t={ts:.4f}s (container FPS)", (10, 22), 0.5)
    if event is None or event.get("predicted") is None:
        return img
    pred = event["predicted"]
    lo, hi = (event.get("interval") or [pred, pred])
    conf = event.get("confidence", "?")
    if frame_idx == pred:
        _label(img, f"PREDICTED FIRST CONTACT  frame {pred}  confidence {conf}", (10, 48),
               0.6, (60, 255, 60), 2)
        _label(img, f"interval {lo}-{hi}; settling at {event.get('settling')} is reported separately",
               (10, 72), 0.45)
    elif lo <= frame_idx <= hi:
        _label(img, f"within contact uncertainty interval {lo}-{hi} (prediction: {pred})",
               (10, 48), 0.5, (120, 230, 120))
    elif event.get("settling") is not None and frame_idx == event["settling"]:
        _label(img, "SETTLING: foot flat and still - later than first contact, not FFC",
               (10, 48), 0.5, (0, 200, 255))
    return img


def write_annotated_outputs(
    frame_iter: Iterable[Tuple[int, float, np.ndarray]],
    records_by_frame: Dict[int, object],
    front_xy_by_frame: Dict[int, Tuple[float, float]],
    ground_y_by_frame: Dict[int, float],
    event: Optional[Dict],
    fps: float,
    size: Tuple[int, int],
    video_path: Path,
    clip_path: Optional[Path],
    ground_sigma_by_frame: Optional[Dict[int, float]] = None,
    hold_seconds: float = 1.0,
    clip_half_ms: float = 250.0,
    clip_fps: float = 30.0,
) -> Dict[str, str]:
    """
    Stream frames once, writing the annotated video and the slow-motion contact
    clip.  The predicted frame is repeated for ``hold_seconds`` (labelled HOLD);
    all frame numbers and timestamps drawn are the original ones.
    """
    predicted = event.get("predicted") if event else None
    sig = ground_sigma_by_frame or {}
    writer = _open_writer(video_path, fps, size)
    clip_writer = None
    clip_lo = clip_hi = None
    if clip_path is not None and predicted is not None:
        half = int(round(clip_half_ms / 1000.0 * fps))
        clip_lo, clip_hi = predicted - half, predicted + half
        clip_writer = _open_writer(clip_path, clip_fps, size)
    hold_n = int(round(hold_seconds * fps)) if predicted is not None else 0
    try:
        for idx, ts, frame in frame_iter:
            img = draw_overlay(frame, idx, ts, records_by_frame.get(idx),
                               front_xy_by_frame.get(idx), ground_y_by_frame.get(idx),
                               event, sig.get(idx))
            writer.write(img)
            if idx == predicted and hold_n > 0:
                held = img.copy()
                _label(held, f"HOLD {hold_seconds:.1f}s on predicted frame (playback pause only)",
                       (10, 96), 0.5, (60, 255, 60))
                for _ in range(hold_n):
                    writer.write(held)
            if clip_writer is not None and clip_lo <= idx <= clip_hi:
                c = img.copy()
                _label(c, f"slow motion x{fps / clip_fps:.1f}", (10, size[1] - 12), 0.5)
                clip_writer.write(c)
    finally:
        writer.release()
        if clip_writer is not None:
            clip_writer.release()
    _check_written(video_path)
    out = {"annotated_video": str(video_path)}
    if clip_writer is not None:
        _check_written(clip_path)
        out["contact_clip"] = str(clip_path)
    logger.info("Annotated outputs written: %s", out)
    return out


def _grid(tiles: List[np.ndarray], cols: int) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    padded = []
    for t in tiles:
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:t.shape[0], :t.shape[1]] = t
        padded.append(canvas)
    while len(padded) % cols:
        padded.append(np.zeros((h, w, 3), np.uint8))
    return np.vstack([np.hstack(padded[r:r + cols]) for r in range(0, len(padded), cols)])


def save_tracking_diagnostics(
    frames: Dict[int, np.ndarray],
    detections_by_frame: Dict[int, list],
    target,
    out_path: Path,
    cols: int = 3,
) -> Optional[Path]:
    """Grid: all detections (grey) and the selected target (green bbox + feet)."""
    tiles = []
    for idx in sorted(frames):
        img = frames[idx].copy()
        tdet = target.detection(idx) if target else None
        for det in detections_by_frame.get(idx, []):
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            is_t = tdet is not None and det is tdet
            color = (0, 220, 0) if is_t else (160, 160, 160)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if is_t else 1)
            for k in range(23, 33):
                x, y, v = det.landmarks[k]
                if v >= 0.25:
                    cv2.circle(img, (int(x), int(y)), 3, color, -1)
            _label(img, f"slot {det.slot} scale {det.scale:.0f}px", (x1, max(12, y1 - 4)), 0.35, color)
        status = target.status(idx) if target else "no target"
        _label(img, f"frame {idx}  target: {status}", (8, 20), 0.55)
        tiles.append(img)
    if not tiles:
        return None
    if not cv2.imwrite(str(out_path), _grid(tiles, cols)):
        raise RuntimeError(f"Could not write {out_path}")
    logger.info("Tracking diagnostics saved: %s", out_path)
    return out_path


def save_inspection_strip(
    frames: Dict[int, np.ndarray],
    start: int,
    end: int,
    crop: Optional[Tuple[int, int, int, int]],
    out_prefix: Path,
    per_image: int = 24,
    cols: int = 6,
    upscale: float = 2.0,
    note: str = "search range only - not a ground-truth label",
) -> List[Path]:
    """Consecutive original frames [start, end] (cropped/zoomed) with frame numbers."""
    idxs = [i for i in range(start, end + 1) if i in frames]
    paths = []
    for p in range(0, len(idxs), per_image):
        tiles = []
        for i in idxs[p:p + per_image]:
            img = frames[i]
            if crop is not None:
                x, y, w, h = crop
                img = img[y:y + h, x:x + w]
            img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
            _label(img, f"frame {i}", (6, 20), 0.6, (0, 255, 255), 2)
            tiles.append(img)
        grid = _grid(tiles, cols)
        _label(grid, note, (6, grid.shape[0] - 10), 0.5)
        path = Path(f"{out_prefix}_{idxs[p]:05d}-{idxs[min(p + per_image, len(idxs)) - 1]:05d}.jpg")
        if not cv2.imwrite(str(path), grid):
            raise RuntimeError(f"Could not write {path}")
        paths.append(path)
    return paths


def save_predicted_frame(frame: np.ndarray, frame_idx: int, ts: float, record, front_xy,
                         ground_y, scale_px: float, out_path: Path,
                         event: Optional[Dict] = None, ground_sigma: Optional[float] = None) -> Path:
    """Full frame with overlay plus a 3x zoom inset of the front foot."""
    img = draw_overlay(frame, frame_idx, ts, record, front_xy, ground_y,
                       event or {"predicted": frame_idx}, ground_sigma)
    if front_xy is not None and all(np.isfinite(front_xy)) and np.isfinite(scale_px):
        r = int(scale_px * 0.8)
        fx, fy = int(front_xy[0]), int(front_xy[1])
        h, w = frame.shape[:2]
        x1, y1 = max(0, fx - r), max(0, fy - r)
        x2, y2 = min(w, fx + r), min(h, fy + r // 2)
        if x2 - x1 > 4 and y2 - y1 > 4:
            # Inset from the clean original frame (no overlays on the shoe), nearest-neighbour.
            zoom = cv2.resize(frame[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            _label(zoom, "original pixels, 3x", (6, 16), 0.45)
            zh, zw = zoom.shape[:2]
            zh, zw = min(zh, h - 10), min(zw, w // 2)
            img[h - zh - 5:h - 5, w - zw - 5:w - 5] = zoom[:zh, :zw]
            cv2.rectangle(img, (w - zw - 5, h - zh - 5), (w - 5, h - 5), (0, 255, 255), 1)
    if not cv2.imwrite(str(out_path), img):
        raise RuntimeError(f"Could not write {out_path}")
    return out_path


def save_diagnostic_plots(
    features: Dict,
    front: str,
    comps: Dict,
    ground_y: np.ndarray,
    event_rows: List[Dict],
    predicted: Optional[int],
    ground_truth: Optional[int],
    out_path: Path,
    settling: Optional[int] = None,
) -> Optional[Path]:
    """
    Five panels over the target track: foot heights with local ground, ground
    distance, foot speed, coarse (discovery-only) score components, and the
    first-contact state machine's contact score and image cue (event window).
    """
    if not _HAS_MPL:
        logger.warning("matplotlib not available; skipping diagnostic plots.")
        return None
    fidx = features["frame_idx"]
    ok = features["identity_status"] != "not_present"
    if not ok.any():
        return None
    ff = features["feet"][front]
    other = features["feet"]["B" if front == "A" else "A"]
    gd = ground_y - ff["y"]

    fig, axes = plt.subplots(5, 1, figsize=(13, 14), sharex=True)
    fig.suptitle("FFC detection diagnostics (tracked bowler only; scores are heuristic, "
                 "not probabilities)", fontsize=11)

    def vlines(ax):
        if predicted is not None:
            ax.axvline(predicted, color="tab:green", ls="--", lw=1.4, label="predicted FFC")
        if ground_truth is not None:
            ax.axvline(ground_truth, color="tab:red", ls="--", lw=1.4, label="ground truth")

    ax = axes[0]
    ax.plot(fidx[ok], ff["y"][ok], label=f"front foot track {front} y")
    ax.plot(fidx[ok], other["y"][ok], alpha=0.5, label="other foot y")
    ax.plot(fidx[ok], ground_y[ok], color="tab:brown", lw=1, label="local ground y")
    ax.invert_yaxis()
    ax.set_ylabel("y (px, up = up)")
    vlines(ax)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ax.plot(fidx[ok], gd[ok], color="tab:orange", label="d = ground_y - foot_y (px)")
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_ylabel("ground dist (px)")
    vlines(ax)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    ax.plot(fidx[ok], ff["speed_bl_s"][ok], color="tab:purple", label="front foot speed (BL/s)")
    ax.set_ylabel("speed (BL/s)")
    ax.set_ylim(0, np.nanpercentile(ff["speed_bl_s"][ok], 99) * 1.1 + 1)
    vlines(ax)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[3]
    for key, lab in (("G", "G ground"), ("M", "M motion"), ("D", "D stride")):
        ax.plot(fidx[ok], comps[key][ok], lw=1, label=lab)
    ax.plot(fidx[ok], comps["kinematic"][ok], color="k", lw=1.4, label="kinematic score")
    ax.set_ylabel("component")
    ax.set_ylim(-0.02, 1.05)
    vlines(ax)
    ax.legend(fontsize=8, loc="upper right", ncol=4)

    ax = axes[4]
    if event_rows:
        er = sorted(event_rows, key=lambda r: r["frame_idx"])
        x = [r["frame_idx"] for r in er]
        ax.plot(x, [r["contact_score"] for r in er], color="k", lw=1.4,
                label="contact score S (E_hybrid)")
        ax.plot(x, [r["image_cue"] for r in er], color="#2a78d6", lw=1.2,
                drawstyle="steps-post", label="sole-edge image cue")
        ax.axhline(0.5, color="#898781", lw=0.8, ls=":", label="entry threshold 0.5")
    if settling is not None:
        ax.axvline(settling, color="#eb6834", ls="--", lw=1.2, label="settling (not FFC)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("first contact")
    ax.set_xlabel("original frame index (zero-based)")
    vlines(ax)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Panel 4 is the coarse candidate search only; panel 5 decides the frame",
                 fontsize=8, loc="left")

    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(str(out_path), dpi=110)
    plt.close(fig)
    logger.info("Diagnostic plots saved: %s", out_path)
    return out_path


def save_contact_diagnostic(
    frames: Dict[int, np.ndarray],
    start: int,
    end: int,
    rows_by_frame: Dict[int, Dict],
    image: Optional[Dict],
    center: Tuple[float, float],
    scale_px: float,
    out_path: Path,
    full_frames_dir: Optional[Path] = None,
    zoom: int = 4,
    cols: int = 4,
) -> Optional[Path]:
    """
    Zoomed shoe crops for frames [start, end] (nearest-neighbour, no smoothing).

    Overlays (original-pixel geometry): toe landmark (green), heel landmark
    (magenta), local ground row at the toe (orange) with its +/- tolerance
    band (thin orange), resting rows of the sole-edge columns (cyan dots),
    detector state and cues.  Full original frames are written losslessly to
    ``full_frames_dir`` when given.
    """
    cx, cy = center
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return None
    x0 = int(max(0, cx - 0.7 * scale_px))
    y0 = int(max(0, cy - 0.8 * scale_px))
    x1, y1 = int(cx + 0.9 * scale_px), int(cy + 0.35 * scale_px)
    if full_frames_dir is not None:
        full_frames_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for f in range(start, end + 1):
        if f not in frames:
            continue
        fr = frames[f]
        if full_frames_dir is not None:
            cv2.imwrite(str(full_frames_dir / f"frame_{f:05d}.png"), fr)
        h, w = fr.shape[:2]
        crop = fr[y0:min(h, y1), x0:min(w, x1)]
        img = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)

        def P(x, y):
            return int(round((x - x0) * zoom)), int(round((y - y0) * zoom))

        r = rows_by_frame.get(f, {})
        gy, tol = r.get("ground_y_toe"), r.get("tol_px")
        if gy is not None and np.isfinite(gy):
            cv2.line(img, P(x0, gy), P(x1, gy), (0, 140, 255), 1)
            if tol is not None and np.isfinite(tol):
                for yy in (gy - tol, gy + tol):
                    cv2.line(img, P(x0, yy), P(x1, yy), (0, 90, 170), 1)
        if image and image.get("columns"):
            for x, ry in zip(image["columns"], image["rest_rows"]):
                if np.isfinite(ry):
                    cv2.circle(img, P(x, ry), 1, (255, 255, 0), -1)
        for key, color in (("toe", (0, 255, 0)), ("heel", (255, 0, 255))):
            x, y = r.get(f"{key}_x"), r.get(f"{key}_y")
            if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                cv2.drawMarker(img, P(x, y), color, cv2.MARKER_CROSS, 12, 2)
        _label(img, f"frame {f}", (4, 16), 0.5, (0, 255, 255))
        _label(img, f"{r.get('state', '-')}", (4, 36), 0.45, (255, 255, 255))
        sc, ic = r.get("contact_score"), r.get("image_cue")
        _label(img, "S=" + (f"{sc:.2f}" if sc is not None and np.isfinite(sc) else "n/a")
               + " img=" + (f"{ic:.1f}" if ic is not None and np.isfinite(ic) else "n/a"),
               (4, img.shape[0] - 8), 0.45)
        tiles.append(img)
    if not tiles:
        return None
    grid = _grid(tiles, cols)
    _label(grid, "green=toe  magenta=heel  orange=local ground +/- tol  cyan=sole-edge rest rows",
           (4, grid.shape[0] - 26), 0.45)
    if not cv2.imwrite(str(out_path), grid):
        raise RuntimeError(f"Could not write {out_path}")
    logger.info("Contact diagnostic saved: %s", out_path)
    return out_path


def save_contact_evidence_plot(
    image: Dict,
    event_rows: List[Dict],
    predicted: Optional[int],
    interval: Optional[List[int]],
    settling: Optional[int],
    out_path: Path,
    frame_range: Optional[Tuple[int, int]] = None,
) -> Optional[Path]:
    """
    Why this frame: three panels from measured data only.

    1. Sole-edge row minus its resting row for every toe-zone image column
       (light = toe end, dark = heel end).  0 means the shoe boundary is at its
       resting row; the dotted lines are the 1 px (strict) and 2 px (relaxed)
       arrival tolerances.  Toe-side columns reaching 0 first and heel-side
       columns later is the toe-first contact followed by settling.
    2. Toe and heel landmark y with the independent local ground +/- sigma, to
       show how much (or little) the ground geometry can resolve.
    3. Contact score and its cues with the entry threshold.
    """
    if not _HAS_MPL or not event_rows:
        return None
    rows = sorted(event_rows, key=lambda r: r["frame_idx"])
    lo, hi = frame_range or (rows[0]["frame_idx"], rows[-1]["frame_idx"])
    rows = [r for r in rows if lo <= r["frame_idx"] <= hi]
    x = np.array([r["frame_idx"] for r in rows])
    ink, muted, grid = "#0b0b0b", "#898781", "#e1e0d9"
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 10), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    outside = dict(fontsize=9.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    def marks(ax, labelled=True):
        if interval:
            ax.axvspan(interval[0] - 0.5, interval[1] + 0.5, color="#2a78d6", alpha=0.10, lw=0,
                       label=f"contact interval {interval[0]}-{interval[1]}" if labelled else None)
        if predicted is not None:
            ax.axvline(predicted, color="#2a78d6", lw=1.6,
                       label=f"predicted first contact {predicted}" if labelled else None)
        if settling is not None:
            ax.axvline(settling, color="#eb6834", lw=1.4, ls="--",
                       label=f"settling {settling} (not FFC)" if labelled else None)

    ax = axes[0]
    cols = image.get("columns") or []
    rest = np.array(image.get("rest_rows") or [], dtype=float)
    edges = image.get("edges_by_frame") or {}
    if cols and edges:
        ramp = plt.get_cmap("Blues")
        n = len(cols)
        for j in range(n):
            if not np.isfinite(rest[j]):
                continue
            ys = [edges.get(int(f), [np.nan] * n)[j] - rest[j] for f in x]
            ax.plot(x, ys, color=ramp(0.35 + 0.6 * j / max(n - 1, 1)), lw=1.0)
        for t in (-1, 1):
            ax.axhline(t, color=muted, lw=0.8, ls=":")
        for t in (-2, 2):
            ax.axhline(t, color=muted, lw=0.6, ls=":")
        ax.set_ylim(-25, 6)
        ax.text(0.62, 0.32, "one line per image column:\nlight = toe end, dark = heel end",
                transform=ax.transAxes, fontsize=9.5, color=ink, va="top")
    else:
        ax.text(0.5, 0.5, f"sole-edge evidence unavailable: {image.get('reason', '')}",
                transform=ax.transAxes, ha="center", fontsize=9, color=ink)
    ax.set_ylabel("sole edge - resting row (px)\n(negative = above)")
    marks(ax)
    ax.legend(**outside)

    ax = axes[1]
    toe = np.array([r["toe_y"] for r in rows])
    heel = np.array([r["heel_y"] for r in rows])
    gy = np.array([r["ground_y_toe"] for r in rows])
    gs = np.array([r["ground_sigma_px"] for r in rows])
    ax.fill_between(x, gy - gs, gy + gs, color=muted, alpha=0.25, lw=0, label="local ground +/- sigma")
    ax.plot(x, gy, color=muted, lw=1.0)
    ax.plot(x, toe, color="#1baf7a", lw=1.6, label="toe landmark y")
    ax.plot(x, heel, color="#e87ba4", lw=1.6, label="heel landmark y")
    ax.invert_yaxis()
    ax.set_ylabel("image y (px, down = lower)")
    marks(ax, labelled=False)
    ax.legend(**outside)

    ax = axes[2]
    for key, color, lab, lw in (("geom_cue", "#1baf7a", "geometry cue", 1.2),
                                ("arrest_cue", "#eda100", "vertical-arrest cue", 1.2),
                                ("image_cue", "#2a78d6", "sole-edge image cue", 2.2),
                                ("contact_score", ink, "contact score S", 1.8)):
        ys = [r[key] for r in rows]
        ax.plot(x, ys, color=color, lw=lw, label=lab,
                drawstyle="steps-mid" if key == "image_cue" else "default")
    ax.axhline(0.5, color=muted, lw=0.8, ls=":", label="entry threshold 0.5")
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("cue / score (0-1, heuristic)")
    ax.set_xlabel("original frame index (zero-based)")
    marks(ax, labelled=False)
    ax.legend(**outside)

    for a in axes:
        a.grid(color=grid, lw=0.6)
        a.set_facecolor("#fcfcfb")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for a in axes:
        a.tick_params(labelsize=10)
        a.yaxis.label.set_size(10.5)
    axes[2].xaxis.label.set_size(10.5)
    fig.suptitle("First-contact evidence (measured on consecutive original frames)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.78, 0.97])
    fig.savefig(str(out_path), dpi=110)
    plt.close(fig)
    logger.info("Contact evidence plot saved: %s", out_path)
    return out_path

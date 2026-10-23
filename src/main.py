"""
main.py — FFC detection pipeline: CLI entry point and orchestration.

Usage (PowerShell or any shell; one line):
    python src/main.py --input "PATH\\TO\\video.mp4" --output outputs

    # with an independently, manually verified label:
    python src/main.py --input VIDEO --ground-truth FRAME --gt-provenance manual_visual_inspection

Decode passes (no full-video frame buffer):
    1. pose extraction (+ contact-sheet thumbnails, diagnostic frames)
    2. frames around the top candidates (fine verification, inspection strip)
    3. annotated video + slow-motion contact clip

Exit codes: 0 ok, 2 video/input error, 3 no frames decoded, 4 no target /
candidate (prediction.json still written with status FAILED), 5 output
writer failure, 6 invalid ground-truth argument, 7 pose model error.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger("ffc")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        stream=sys.stdout)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Front Foot Contact (FFC) detection for a side-on bowling video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", "-i", type=Path, required=True, help="Input video path.")
    ap.add_argument("--output", "-o", type=Path, default=Path("outputs"), help="Output directory.")
    ap.add_argument("--fps-override", type=float, default=None,
                    help="Use this FPS instead of the container value (only if known).")
    ap.add_argument("--model-complexity", type=int, choices=[0, 1, 2], default=1,
                    help="Pose model: 0=lite, 1=full, 2=heavy.")
    ap.add_argument("--model-path", type=Path, default=None, help="Explicit .task model file.")
    ap.add_argument("--num-poses", type=int, default=4, help="Max people per frame for MediaPipe.")
    ap.add_argument("--pose-roi", default=None,
                    help="Optional 'x,y,w,h' crop (original px) given to the pose model.")
    ap.add_argument("--target-roi", default=None,
                    help="Optional 'x,y,w,h': choose the person whose hip centre is inside it.")
    ap.add_argument("--target-frame", type=int, default=None,
                    help="Frame at which --target-roi applies (default: any frame).")
    ap.add_argument("--side", choices=["auto", "left", "right"], default="auto",
                    help="Front foot by MediaPipe label (auto = leading foot at longest stride).")
    ap.add_argument("--smoothing-ms", type=float, default=30.0, help="Trajectory smoothing window.")
    ap.add_argument("--top-k", type=int, default=10, help="Coarse candidates to keep.")
    ap.add_argument("--hold-seconds", type=float, default=1.0,
                    help="Hold duration of the predicted frame in annotated_video.mp4.")
    ap.add_argument("--diag-frames", default=None,
                    help="Comma-separated frames for tracking_diagnostics.jpg.")
    ap.add_argument("--ground-truth", type=int, default=None, metavar="FRAME",
                    help="Independently, manually verified FFC frame (never the prediction).")
    ap.add_argument("--gt-provenance", default=None,
                    help="Required with --ground-truth: manual_visual_inspection | independent_annotator.")
    ap.add_argument("--gt-confirmed", action="store_true",
                    help="State that the label was confirmed on consecutive original-resolution "
                         "frames (otherwise the evaluation is reported as PROVISIONAL).")
    ap.add_argument("--method", default="E_hybrid",
                    choices=["E_hybrid", "D_state_machine_landmarks", "C_toe_ground_geometry"],
                    help="First-contact detector used for the primary prediction.")
    ap.add_argument("--contact-diag-range", default=None, metavar="START,END",
                    help="Frames for contact_diagnostic.jpg (default: prediction +/- 5).")
    ap.add_argument("--no-video", action="store_true", help="Skip annotated video and contact clip.")
    ap.add_argument("--verbose", "-v", action="store_true", help="DEBUG logging.")
    return ap.parse_args(argv)


def _clean(obj):
    """Recursively convert numpy types / NaN to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _clean(r.get(k)) for k in keys})
    logger.info("%s written (%d rows)", path.name, len(rows))


def _versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("cv2", "mediapipe", "numpy", "scipy", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "unavailable"
    return out


def run_pipeline(args: argparse.Namespace) -> int:
    from video_io import ContactSheetBuilder, VideoReader, parse_roi, validate_roi
    from pose_estimator import PoseEstimator, build_target_records
    from tracker import TrackerConfig, build_tracklets, select_target
    from features import build_bowler_features, detect_delivery_phase, select_front_foot
    from ground import contact_ground, fit_local_ground, signed_ground_distance
    from contact_events import analyse_candidate, event_window, frames_for_events
    from ffc_detector import ScoringConfig, assign_confidence, compute_components, rank_candidates
    from contact_verifier import VerifierConfig, frames_needed, verify_candidates
    from evaluation import (GroundTruthError, build_evaluation, validate_ground_truth,
                            write_evaluation_csv, write_prediction_json)
    import annotator

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: List[str] = []
    artifacts: Dict[str, object] = {}

    # ── Stage 1: video ──────────────────────────────────────────────────────
    try:
        reader = VideoReader(args.input, fps_override=args.fps_override)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    meta = reader.meta
    fps = meta.fps
    (out_dir / "video_metadata.json").write_text(json.dumps(_clean(meta.as_dict()), indent=2),
                                                 encoding="utf-8")
    artifacts["video_metadata"] = str(out_dir / "video_metadata.json")

    try:
        gt = validate_ground_truth(args.ground_truth, args.gt_provenance, meta.frame_count,
                                   confirmed=args.gt_confirmed)
        pose_roi = parse_roi(args.pose_roi)
        target_roi = parse_roi(args.target_roi)
        if pose_roi:
            validate_roi(pose_roi, meta.width, meta.height)
        if target_roi:
            validate_roi(target_roi, meta.width, meta.height)
    except GroundTruthError as exc:
        logger.error("%s", exc)
        return 6
    except ValueError as exc:
        logger.error("Invalid ROI: %s", exc)
        return 2

    # ── Stage 2: pose (streaming) + contact sheet + diagnostic frames ──────
    sheet = ContactSheetBuilder(meta, n_samples=24, cols=4)
    diag_req = set()
    if args.diag_frames:
        diag_req = {int(v) for v in args.diag_frames.split(",") if v.strip()}
    else:
        fc = max(1, meta.frame_count)
        diag_req = {int(round(v)) for v in np.linspace(0, fc - 1, 8)}
    diag_frames: Dict[int, np.ndarray] = {}

    def on_frame(idx, frame):
        sheet.offer(idx, frame)
        if idx in diag_req:
            diag_frames[idx] = frame.copy()

    try:
        estimator = PoseEstimator(model_complexity=args.model_complexity,
                                  num_poses=args.num_poses, model_path=args.model_path)
        dets, frame_indices, timestamps = estimator.extract(reader.iter_frames(), fps,
                                                            roi=pose_roi, on_frame=on_frame)
    except (RuntimeError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 7 if "model" in str(exc).lower() or "mediapipe" in str(exc).lower() else 3
    try:
        sheet.write(out_dir / "contact_sheet.jpg")
        artifacts["contact_sheet"] = str(out_dir / "contact_sheet.jpg")
    except RuntimeError as exc:
        warnings.append(f"contact sheet: {exc}")

    det_rows = [{"frame_idx": d.frame_idx, "slot": d.slot, "center_x": d.center[0],
                 "center_y": d.center[1], "body_scale_px": d.scale, "bbox_x1": d.bbox[0],
                 "bbox_y1": d.bbox[1], "bbox_x2": d.bbox[2], "bbox_y2": d.bbox[3],
                 "mean_visibility": d.mean_visibility} for fd in dets for d in fd]

    # ── Stage 2b: tracking and target selection ────────────────────────────
    tcfg = TrackerConfig()
    tracklets = build_tracklets(dets, fps, tcfg)
    det_track = {(d.frame_idx, d.slot): t.track_id for t in tracklets for d in t.dets}
    for r in det_rows:
        r["track_id"] = det_track.get((r["frame_idx"], r["slot"]))
    target = select_target(tracklets, fps, tcfg, roi=target_roi, hint_frame=args.target_frame)
    for r in det_rows:
        r["is_target"] = bool(target and r["track_id"] in target.track_ids)
    _write_csv(det_rows, out_dir / "detections.csv")
    artifacts["detections_csv"] = str(out_dir / "detections.csv")

    records = build_target_records(target, frame_indices, timestamps, meta.width, meta.height)
    _write_csv([r.as_flat_dict() for r in records], out_dir / "landmarks.csv")
    artifacts["landmarks_csv"] = str(out_dir / "landmarks.csv")

    base_record = {
        "input_video": str(args.input),
        "video": meta.as_dict(),
        "run": {"args": {k: v for k, v in vars(args).items()}, "versions": _versions()},
        "target_track": target.summary() if target else None,
    }

    def fail(reason: str) -> int:
        logger.error("Pipeline could not produce a prediction: %s", reason)
        rec = dict(base_record, status="FAILED", failure_reason=reason, prediction=None,
                   confidence={"category": "UNCERTAIN", "reasons": [reason]},
                   evaluation=build_evaluation(None, gt), artifacts=artifacts, warnings=warnings)
        write_prediction_json(_clean(rec), out_dir / "prediction.json")
        write_evaluation_csv(_clean(rec), out_dir / "evaluation.csv")
        return 4

    if target is None:
        return fail("no person track satisfied the bowler-selection criteria")

    # ── Stage 3: features, front foot, local ground ────────────────────────
    feats = build_bowler_features(records, fps, smoothing_ms=args.smoothing_ms)
    ground = fit_local_ground(feats["feet"], feats["identity_ok"],
                              feats["body_scale_median_px"], fps)
    dist_by_foot = {k: signed_ground_distance(ground, feats["feet"][k]["x"], feats["feet"][k]["y"])[0]
                    for k in ("A", "B")}
    delivery = detect_delivery_phase(feats, dist_by_foot, fps) if ground.available else None
    if delivery is None:
        warnings.append("pre-delivery bound not detected; FFC searched over the whole target track")
    if args.side == "auto":
        front, foot_ev = select_front_foot(feats, delivery)
    else:
        want = args.side.upper()
        fr = {k: float(np.mean(feats["feet"][k]["mp_label"][feats["feet"][k]["mp_label"] != ""] == want))
              for k in ("A", "B")}
        front = max(fr, key=fr.get)
        foot_ev = {"method": "user_side_by_majority_label", "decision": front,
                   "fraction_label_match": fr, "mediapipe_label_majority": want,
                   "anatomical_side_status": "USER_SUPPLIED (mapped via MediaPipe labels)"}
    if front is None:
        return fail("front-foot track is ambiguous: " + json.dumps(_clean(foot_ev)))

    ff = feats["feet"][front]
    gdist, gy, gconf = signed_ground_distance(ground, ff["x"], ff["y"])
    window = delivery["search_window_array"] if (delivery and delivery["front_foot"] == front) else None

    # ── Stage 4: kinematic scoring ──────────────────────────────────────────
    scfg = ScoringConfig(top_k=args.top_k)
    comps = compute_components(feats, front, gdist, ground.available, fps, scfg,
                               search_window=window)
    cands = rank_candidates(feats, comps, fps, scfg)
    if not cands:
        return fail("no frame of the tracked bowler had a valid kinematic score")

    # ── Stage 5: first-contact event detection on consecutive frames ──────
    # Ground for contact decisions: exclude the front foot's own landing plant
    # (samples after the bound within 0.75 BL of where it settles) so contact
    # is never inferred from the foot's final resting position alone.
    bl = feats["body_scale_median_px"]
    indep_ground = None
    if delivery and delivery.get("front_foot_stance_onset_frame") is not None:
        on_i = int(np.where(feats["frame_idx"] == delivery["front_foot_stance_onset_frame"])[0][0])
        x_land, t_bound = float(ff["x"][on_i]), delivery["bound_end_frame"]
        indep_ground = fit_local_ground(
            feats["feet"], feats["identity_ok"], bl, fps,
            exclude=lambda s_: s_.foot == front and s_.frame_idx > t_bound and abs(s_.x - x_land) < 0.75 * bl)
    grounds = {p: contact_ground(ground, indep_ground, ff[f"{p}_x"]) for p in ("toe", "heel")}

    n_event = 2
    vcfg = VerifierConfig()
    need = frames_for_events([c["array_idx"] for c in cands[:n_event]], feats["frame_idx"], fps)
    need |= frames_needed([c["array_idx"] for c in cands[: vcfg.top_n]], feats["frame_idx"], fps, vcfg)
    strip_half = 24
    need.update(range(cands[0]["frame_idx"] - strip_half - 30, cands[0]["frame_idx"] + strip_half + 1))
    if args.contact_diag_range:
        d0, d1 = (int(v) for v in args.contact_diag_range.split(","))
        need.update(range(d0, d1 + 1))
    window_frames = reader.read_frames(need)
    logger.info("Decoded %d frames for verification (of %d).", len(window_frames), len(frame_indices))

    analyses = [analyse_candidate(window_frames, feats, front, grounds, c["array_idx"], fps)
                for c in cands[:n_event]]
    method = args.method
    chosen = next((an for an in analyses if an["events"][method]["first_contact_frame"] is not None), None)

    # Baseline (A) and kinematic-only (B), kept for the controlled comparison.
    ver = verify_candidates(window_frames, cands, feats, comps, front, fps, vcfg, scfg)
    experiments = [
        {"method": "A_baseline_fused_stabilisation", "predicted_frame": ver["best"]["frame_idx"],
         "interval": ver["tie_band"],
         "components": "final={} kin={} E={}".format(ver["best"].get("final_score"),
                                                     ver["best"].get("kinematic_score"),
                                                     ver["best"].get("image_evidence_E"))},
        {"method": "B_kinematic_only", "predicted_frame": cands[0]["frame_idx"], "interval": None,
         "components": "kin={:.3f} G={:.3f} M={:.3f} D={:.3f}".format(
             cands[0]["kinematic_score"], cands[0]["ground_proximity_G"],
             cands[0]["motion_transition_M"], cands[0]["delivery_stride_D"])},
    ]
    first_an = analyses[0]
    for name, evr in first_an["events"].items():
        experiments.append({"method": name, "predicted_frame": evr["first_contact_frame"],
                            "interval": evr["interval"], "settling_frame": evr["settling_frame"],
                            "components": "score_at_contact={}".format(evr.get("score_at_contact")),
                            "reasons": "; ".join(evr["reasons"])})
    for e_ in experiments:
        f_ = e_["predicted_frame"]
        e_["timestamp_s"] = meta.timestamp(f_) if f_ is not None else None
        ev_ = build_evaluation(f_, gt)
        e_.update(error_vs_label=ev_["absolute_frame_error"], within_1=ev_["within_plus_minus_1_frame"],
                  label_status=ev_.get("label_status"))

    if chosen is None:
        warnings.append(f"method {method} found no first-contact transition; falling back to the "
                        "top coarse candidate (confidence UNCERTAIN)")
        chosen = first_an
        pred_frame = cands[0]["frame_idx"]
    else:
        pred_frame = int(chosen["events"][method]["first_contact_frame"])
    evres = chosen["events"][method]
    pi = int(np.where(feats["frame_idx"] == pred_frame)[0][0])
    img = chosen["image"]
    land_only = chosen["events"].get("D_state_machine_landmarks", {}).get("first_contact_frame")
    interval = evres["interval"] or [pred_frame, pred_frame]

    # ── Stage 6: confidence ────────────────────────────────────────────────
    a_w, b_w = event_window(chosen["candidate_idx"], len(feats["frame_idx"]), fps)
    conf_ev = {
        "identity_window_ok": bool(np.all(feats["identity_status"][a_w:b_w] == "tracked")),
        "selection_ambiguous": target.selection_ambiguous,
        "front_foot_ambiguous": front is None,
        "ground_available": bool(np.isfinite(grounds["toe"].y[pi])),
        "first_contact_found": evres["first_contact_frame"] is not None,
        "image_available": bool(img["available"]) and method == "E_hybrid",
        "interval_width_frames": interval[1] - interval[0],
        "landmark_image_agreement_frames": abs(land_only - img["t_strict"])
        if (land_only is not None and img["available"]) else None,
        "ground_independent": grounds["toe"].independent,
        "ground_confidence": float(grounds["toe"].confidence[pi]),
        "ground_sigma_bl": float(grounds["toe"].sigma_px[pi] / bl),
        "visibility": float(min(ff["toe_visibility"][pi], ff["heel_visibility"][pi])),
    }
    category, reasons = assign_confidence(conf_ev)

    # ── Outputs ─────────────────────────────────────────────────────────────
    _write_csv(cands, out_dir / "candidates.csv")
    _write_csv(sorted(ver["rows"], key=lambda r: r["frame_idx"]), out_dir / "fine_verification.csv")
    _write_csv(evres["rows"], out_dir / "contact_events.csv")
    _write_csv(experiments, out_dir / "experiments.csv")
    for k_ in ("candidates", "fine_verification", "contact_events", "experiments"):
        artifacts[f"{k_}_csv"] = str(out_dir / f"{k_}.csv")

    rec_by_frame = {r.frame_idx: r for r in records}
    front_xy = {int(f): (float(ff["toe_x"][i]), float(ff["toe_y"][i])) for i, f in enumerate(feats["frame_idx"])}
    # The contact ground is drawn only inside the event window, where it is used.
    win_frames = range(chosen["window_frames"][0], chosen["window_frames"][1] + 1)
    gy_by = {int(f): float(grounds["toe"].y[i]) for i, f in enumerate(feats["frame_idx"]) if f in win_frames}
    gsig_by = {int(f): float(grounds["toe"].sigma_px[i]) for i, f in enumerate(feats["frame_idx"])
               if f in win_frames}
    event_info = {"predicted": pred_frame, "interval": interval,
                  "settling": evres["settling_frame"], "confidence": category}
    row_at = next((r for r in evres["rows"] if r["frame_idx"] == pred_frame), {})
    image_summary = {k_: img[k_] for k_ in ("available", "reason", "t_strict", "t_early", "polarity")}
    image_summary.update(n_columns=len(img["columns"]), n_columns_arrived=len(img["arrivals_strict"]))

    record = dict(base_record)
    record.update({
        "status": "PREDICTED",
        "definition": "earliest frame with visible contact between ANY part of the front shoe "
                      "(toe counts) and the pitch; settling is reported separately",
        "front_foot": dict(foot_ev, track=front),
        "ground": dict(ground.summary(), contact_ground={
            "independent_of_own_plant": grounds["toe"].independent,
            "independent_model": indep_ground.summary() if indep_ground else None,
            "ground_y_at_toe_px": float(grounds["toe"].y[pi]),
            "sigma_px": float(grounds["toe"].sigma_px[pi]),
            "confidence": float(grounds["toe"].confidence[pi]),
            "full_model_y_at_toe_px": ground.estimate(float(ff["toe_x"][pi])).y,
            "notes": grounds["toe"].notes,
            "sign_convention": "d = ground_y - y_point; positive = point above ground"}),
        "prediction": {
            "method": method,
            "frame": pred_frame,
            "timestamp_seconds": meta.timestamp(pred_frame),
            "uncertainty_interval_frames": interval,
            "settling_frame": evres["settling_frame"],
            "contact_score": evres.get("score_at_contact"),
            "cues_at_frame": {k_: row_at.get(k_) for k_ in (
                "toe_x", "toe_y", "heel_y", "d_toe_px", "d_heel_px", "tol_px", "toe_vy_px_s",
                "geom_cue", "arrest_cue", "image_cue", "contact_score")},
            "image_sole_edge": image_summary,
            "landmark_only_first_contact": land_only,
            "coarse_candidate_frame": chosen["candidate_frame"],
            "event_window_frames": chosen["window_frames"],
            "other_candidates": [{"frame": an["candidate_frame"],
                                  "first_contact": an["events"][method]["first_contact_frame"]}
                                 for an in analyses if an is not chosen],
            "identity_status_at_frame": str(feats["identity_status"][pi]),
            "reasons": evres["reasons"],
            "score_note": "Contact score is a heuristic evidence combination, NOT a probability.",
        },
        "confidence": {"category": category, "reasons": reasons, "evidence": conf_ev,
                       "note": "Rule-based category from evidence quality; not a probability."},
        "evaluation": build_evaluation(pred_frame, gt),
        "method_development_note": (
            "The first-contact detector (sole-edge arrival + state machine) was designed after "
            "inspecting this same clip; agreement with a label from this clip is NOT independent "
            "validation."),
        "artifacts": artifacts,
        "warnings": warnings,
    })

    # Images and plots.
    try:
        tdiag = dict(diag_frames)
        for f in [pred_frame] + [c["frame_idx"] for c in cands[:2]]:
            if f in window_frames:
                tdiag[f] = window_frames[f]
        dets_by_frame = {fd[0].frame_idx: fd for fd in dets if fd}
        p = annotator.save_tracking_diagnostics(tdiag, dets_by_frame, target,
                                                out_dir / "tracking_diagnostics.jpg")
        artifacts["tracking_diagnostics"] = str(p)
        if pred_frame in window_frames:
            artifacts["predicted_frame_image"] = str(annotator.save_predicted_frame(
                window_frames[pred_frame], pred_frame, meta.timestamp(pred_frame),
                rec_by_frame.get(pred_frame), front_xy.get(pred_frame), gy_by.get(pred_frame),
                bl, out_dir / "predicted_frame.jpg", event=event_info,
                ground_sigma=gsig_by.get(pred_frame)))
            fx, fy = front_xy[pred_frame]
            cx, cy = int(max(0, fx - 1.6 * bl)), int(max(0, fy - 1.6 * bl))
            crop = (cx, cy, int(min(meta.width - cx, 3.2 * bl)), int(min(meta.height - cy, 2.0 * bl)))
            for old in out_dir.glob("inspection_strip_*.jpg"):
                old.unlink()
            artifacts["inspection_strips"] = [str(x) for x in annotator.save_inspection_strip(
                window_frames, pred_frame - strip_half, pred_frame + strip_half, crop,
                out_dir / "inspection_strip", per_image=25, cols=5, upscale=1.5,
                note="around PREDICTION - for manual labelling, not ground truth")]
        if args.contact_diag_range:
            d0, d1 = (int(v) for v in args.contact_diag_range.split(","))
        else:
            d0, d1 = pred_frame - 5, pred_frame + 5
        rows_by = {r["frame_idx"]: r for r in evres["rows"]}
        toe_c = (float(np.nanmedian(ff["toe_x"][pi:pi + 10])), float(np.nanmedian(ff["toe_y"][pi:pi + 10])))
        p = annotator.save_contact_diagnostic(window_frames, d0, d1, rows_by, img, toe_c, bl,
                                              out_dir / "contact_diagnostic.jpg",
                                              full_frames_dir=out_dir / "contact_frames")
        if p:
            artifacts["contact_diagnostic"] = str(p)
            artifacts["contact_full_frames_dir"] = str(out_dir / "contact_frames")
        p = annotator.save_contact_evidence_plot(
            img, evres["rows"], pred_frame, interval, evres["settling_frame"],
            out_dir / "contact_evidence.png", frame_range=(pred_frame - 15, pred_frame + 15))
        if p:
            artifacts["contact_evidence_plot"] = str(p)
        p = annotator.save_diagnostic_plots(feats, front, comps, grounds["toe"].y, evres["rows"], pred_frame,
                                            gt["frame"] if gt else None,
                                            out_dir / "diagnostic_plots.png",
                                            settling=evres["settling_frame"])
        if p:
            artifacts["diagnostic_plots"] = str(p)
    except RuntimeError as exc:
        logger.error("Image output failed: %s", exc)
        warnings.append(str(exc))

    exit_code = 0
    if not args.no_video:
        try:
            artifacts.update(annotator.write_annotated_outputs(
                reader.iter_frames(), rec_by_frame, front_xy, gy_by, event_info,
                fps, (meta.width, meta.height),
                out_dir / "annotated_video.mp4", out_dir / "contact_clip.mp4",
                ground_sigma_by_frame=gsig_by, hold_seconds=args.hold_seconds))
        except RuntimeError as exc:
            logger.error("Annotated video failed: %s", exc)
            warnings.append(f"annotated video failed: {exc}")
            exit_code = 5

    write_prediction_json(_clean(record), out_dir / "prediction.json")
    write_evaluation_csv(_clean(record), out_dir / "evaluation.csv")

    ev = record["evaluation"]
    logger.info("=" * 60)
    for e_ in experiments:
        logger.info("Experiment %-32s frame=%s interval=%s error=%s within1=%s", e_["method"],
                    e_["predicted_frame"], e_["interval"], e_["error_vs_label"], e_["within_1"])
    logger.info("Predicted FFC frame : %d  (t=%.4f s)  interval=%s  settling=%s  method=%s",
                pred_frame, meta.timestamp(pred_frame), interval, evres["settling_frame"], method)
    logger.info("Confidence          : %s  %s", category, reasons)
    logger.info("Ground truth        : %s (%s)  evaluation=%s  error=%s", ev["ground_truth_status"],
                ev.get("label_status"), ev["evaluation_status"], ev["absolute_frame_error"])
    logger.info("Outputs             : %s", out_dir.resolve())
    return exit_code


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    _setup_logging(args.verbose)
    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()

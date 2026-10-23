"""
evaluation.py — Stage 6: Ground-truth integrity and ±1-frame evaluation.

Rules enforced here:
- A ground-truth frame is accepted only together with a provenance from
  ``ALLOWED_PROVENANCE`` (e.g. "manual_visual_inspection").  Without both,
  the ground-truth status is NOT_PROVIDED and the evaluation status is
  NOT_EVALUATED; no error or pass/fail value is produced.
- The predicted frame is never copied into the ground-truth field.
- evaluation.csv is written only when a valid label exists.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

ALLOWED_PROVENANCE = ("manual_visual_inspection", "independent_annotator")
TOLERANCE_FRAMES = 1


class GroundTruthError(ValueError):
    """Raised when a ground-truth label is supplied without valid provenance."""


def compute_absolute_error(predicted_frame: int, ground_truth_frame: int) -> int:
    """Return abs(predicted_frame - ground_truth_frame)."""
    return abs(int(predicted_frame) - int(ground_truth_frame))


def within_tolerance(absolute_error: int, tolerance: int = TOLERANCE_FRAMES) -> bool:
    """Return True if absolute_error <= tolerance."""
    return absolute_error <= tolerance


def validate_ground_truth(frame: Optional[int], provenance: Optional[str],
                          frame_count: Optional[int] = None,
                          confirmed: bool = False) -> Optional[Dict]:
    """
    Return {"frame", "provenance", "label_status"} for a valid label, None if
    no label given.  label_status is "CONFIRMED" only when the caller states
    the label was confirmed on consecutive original-resolution frames;
    otherwise "PROVISIONAL".
    Raises GroundTruthError for a label without allowed provenance or out of range.
    """
    if frame is None:
        if provenance:
            raise GroundTruthError("--gt-provenance given without --ground-truth.")
        return None
    if provenance not in ALLOWED_PROVENANCE:
        raise GroundTruthError(
            f"Ground truth {frame} rejected: provenance must be one of {ALLOWED_PROVENANCE} "
            f"(got {provenance!r}). Labels must be independently produced, never copied "
            "from the prediction."
        )
    if frame < 0 or (frame_count and frame_count > 0 and frame >= frame_count):
        raise GroundTruthError(f"Ground-truth frame {frame} is outside the video range.")
    return {"frame": int(frame), "provenance": provenance,
            "label_status": "CONFIRMED" if confirmed else "PROVISIONAL"}


def build_evaluation(predicted_frame: Optional[int], ground_truth: Optional[Dict]) -> Dict:
    """Evaluation block for prediction.json."""
    if ground_truth is None:
        return {
            "ground_truth_status": "NOT_PROVIDED",
            "ground_truth_frame": None,
            "ground_truth_provenance": None,
            "evaluation_status": "NOT_EVALUATED",
            "absolute_frame_error": None,
            "within_plus_minus_1_frame": None,
            "tolerance_frames": TOLERANCE_FRAMES,
            "label_status": None,
        }
    status = ground_truth.get("label_status", "PROVISIONAL")
    note = ("" if status == "CONFIRMED" else
            "PROVISIONAL: the label has not been confirmed on consecutive original-resolution "
            "frames; this result is not a validated accuracy measurement.")
    if predicted_frame is None:
        return {
            "ground_truth_status": "PROVIDED",
            "ground_truth_frame": ground_truth["frame"],
            "ground_truth_provenance": ground_truth["provenance"],
            "evaluation_status": "NOT_EVALUATED_NO_PREDICTION",
            "absolute_frame_error": None,
            "within_plus_minus_1_frame": None,
            "tolerance_frames": TOLERANCE_FRAMES,
            "label_status": status,
            "note": note,
        }
    err = compute_absolute_error(predicted_frame, ground_truth["frame"])
    passed = within_tolerance(err)
    logger.info("Evaluation: predicted=%d gt=%d (%s) error=%d pass=%s",
                predicted_frame, ground_truth["frame"], ground_truth["provenance"], err, passed)
    return {
        "ground_truth_status": "PROVIDED",
        "ground_truth_frame": ground_truth["frame"],
        "ground_truth_provenance": ground_truth["provenance"],
        "evaluation_status": "PASS" if passed else "FAIL",
        "absolute_frame_error": err,
        "within_plus_minus_1_frame": passed,
        "tolerance_frames": TOLERANCE_FRAMES,
        "label_status": status,
        "note": note,
    }


def write_prediction_json(record: Dict, out_path: "str | Path") -> Path:
    out_path = Path(out_path)
    out_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    logger.info("prediction.json written: %s", out_path)
    return out_path


def write_evaluation_csv(record: Dict, out_path: "str | Path") -> Optional[Path]:
    """
    Write evaluation.csv only if a valid ground-truth label exists; otherwise
    remove any stale file so no old PASS/FAIL claim survives.
    """
    out_path = Path(out_path)
    ev = record["evaluation"]
    if ev["ground_truth_status"] != "PROVIDED" or ev["absolute_frame_error"] is None:
        if out_path.exists():
            out_path.unlink()
            logger.info("Removed stale %s (no valid ground truth in this run).", out_path.name)
        return None
    row = {
        "video": record["input_video"],
        "ground_truth_frame": ev["ground_truth_frame"],
        "ground_truth_provenance": ev["ground_truth_provenance"],
        "label_status": ev.get("label_status"),
        "predicted_frame": record["prediction"]["frame"],
        "absolute_error": ev["absolute_frame_error"],
        "within_plus_minus_1": ev["within_plus_minus_1_frame"],
        "confidence": record["confidence"]["category"],
        "method": record["prediction"].get("method"),
    }
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    logger.info("evaluation.csv written: %s", out_path)
    return out_path

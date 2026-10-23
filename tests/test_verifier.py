"""Image verifier: consecutive-frame evidence, boundaries, unavailable evidence, selection."""
from __future__ import annotations

import numpy as np

from conftest import make_features
from contact_verifier import VerifierConfig, crop_box, image_evidence_at, verify_candidates
from ffc_detector import compute_components, rank_candidates

SCALE = 60.0
CX, CY = 200.0, 300.0


def _frames(n=80, stop=40, speed=4):
    """Textured block slides into the crop and stops at frame `stop`."""
    rng = np.random.default_rng(1)
    tex = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    out = {}
    for f in range(n):
        img = np.full((480, 640, 3), 90, np.uint8)
        x = int(CX - 15 + speed * max(0, stop - f))
        if x + 30 < 640:
            img[int(CY) - 25:int(CY) + 5, x:x + 30] = tex
        out[f] = img
    return out


def test_evidence_high_at_stop_low_while_moving():
    fr = _frames()
    k = 6
    at_stop = image_evidence_at(fr, 40, CX, CY, SCALE, k)
    moving = image_evidence_at(fr, 25, CX, CY, SCALE, k)
    still = image_evidence_at(fr, 70, CX, CY, SCALE, k)
    assert at_stop["available"] and at_stop["evidence"] > 0.6
    assert moving["evidence"] < at_stop["evidence"]
    assert still["evidence"] < 0.3, "no motion before or after is not contact evidence"


def test_window_at_video_start_is_unavailable_not_zero():
    ev = image_evidence_at(_frames(), 2, CX, CY, SCALE, 6)
    assert ev["available"] is False
    assert np.isnan(ev["evidence"])
    assert "unavailable" in ev["reason"]


def test_missing_frame_marks_unavailable():
    fr = _frames()
    del fr[38]
    ev = image_evidence_at(fr, 40, CX, CY, SCALE, 6)
    assert not ev["available"] and np.isnan(ev["evidence"])


def test_crop_box_invalid_point():
    assert crop_box(float("nan"), 10, SCALE, (480, 640), VerifierConfig()) is None
    assert crop_box(0, 0, 2.0, (480, 640), VerifierConfig()) is None


def _scene_features(n=80, contact=40):
    t = np.arange(n)
    ax = CX + np.clip(contact - t, 0, None) * 6.0
    ay = CY - np.clip(contact - t, 0, None) * 1.0
    return make_features(ax, ay, np.full(n, CX + 200), np.full(n, CY), fps=100.0, scale=SCALE), CY - ay


def test_verify_selects_best_fused_frame_and_reports_band():
    f, gd = _scene_features()
    c = compute_components(f, "A", gd, True, 100.0)
    cands = rank_candidates(f, c, 100.0)
    res = verify_candidates(_frames(speed=6), cands, f, c, "A", 100.0,
                            VerifierConfig(window_ms=100, motion_ms=60))
    assert res["image_available"]
    best = res["best"]
    finals = [r["final_score"] for r in res["rows"] if r["final_score"] is not None]
    assert best["final_score"] == max(finals)
    assert abs(best["frame_idx"] - 40) <= 3
    assert best["frame_idx"] in res["tie_band"]


def test_verify_without_frames_falls_back_explicitly():
    f, gd = _scene_features()
    c = compute_components(f, "A", gd, True, 100.0)
    cands = rank_candidates(f, c, 100.0)
    res = verify_candidates({}, cands, f, c, "A", 100.0)
    assert res["image_available"] is False
    assert res["best"]["image_evidence_E"] is None
    assert res["best"]["frame_idx"] == cands[0]["frame_idx"]
    assert res["fallback_reason"]

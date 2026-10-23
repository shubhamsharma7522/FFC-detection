"""Candidate scoring, ranking, fusion and confidence assignment."""
from __future__ import annotations

import numpy as np

from conftest import make_features
from ffc_detector import (ScoringConfig, assign_confidence, compute_components,
                          fuse_image_evidence, rank_candidates)

FPS = 100.0
SCALE = 60.0


def _landing_scene(n=200, contact=100):
    """Front foot A swings forward/down and plants at `contact`; B planted behind."""
    t = np.arange(n)
    ax = 500 + np.clip(contact - t, 0, None) * 6.0                 # 6 px/frame = 10 BL/s
    ay = 400 - np.clip(contact - t, 0, None) * 1.5                 # descending onto ground
    bx = np.full(n, 640.0)                                         # back foot behind (right)
    by = np.full(n, 400.0)
    f = make_features(ax, ay, bx, by, fps=FPS, scale=SCALE)
    gd = 400.0 - ay
    return f, gd


def test_kinematic_peak_at_contact():
    f, gd = _landing_scene()
    c = compute_components(f, "A", gd, True, FPS)
    peak = int(np.nanargmax(c["kinematic"]))
    assert abs(peak - 100) <= 2


def test_stationary_foot_does_not_saturate():
    """A foot resting on the ground the whole time must not score ~1 anywhere."""
    n = 200
    f = make_features(np.full(n, 500.0), np.full(n, 400.0), np.full(n, 640.0), np.full(n, 400.0),
                      fps=FPS, scale=SCALE)
    c = compute_components(f, "A", np.zeros(n), True, FPS)
    assert np.nanmax(c["M"]) < 0.05
    assert np.nanmax(c["kinematic"]) < 0.75


def test_back_foot_gets_no_stride_credit():
    f, gd = _landing_scene()
    c = compute_components(f, "B", np.zeros(200), True, FPS)
    # From frame 80 on, A (x <= 620) is ahead of B (x = 640) in the travel direction.
    assert not np.any(c["D"][80:] > 0)


def test_identity_gap_removes_score():
    f, gd = _landing_scene()
    f["identity_status"][95:106] = "gap"
    f["identity_ok"] = f["identity_status"] == "tracked"
    c = compute_components(f, "A", gd, True, FPS)
    assert np.all(np.isnan(c["kinematic"][95:106]))


def test_search_window_restricts_candidates():
    f, gd = _landing_scene()
    c = compute_components(f, "A", gd, True, FPS, search_window=(150, 200))
    assert np.all(np.isnan(c["kinematic"][:150]))


def test_ground_unavailable_excluded_not_zeroed():
    f, gd = _landing_scene()
    c = compute_components(f, "A", np.full(200, np.nan), False, FPS)
    assert np.isfinite(np.nanmax(c["kinematic"]))


def test_rank_candidates_nms_in_ms():
    f, gd = _landing_scene()
    c = compute_components(f, "A", gd, True, FPS)
    cands = rank_candidates(f, c, FPS, ScoringConfig(nms_ms=150, top_k=5))
    frames = [x["frame_idx"] for x in cands]
    assert frames == sorted(frames, key=lambda fr: -c["kinematic"][fr])
    assert all(abs(a - b) > 15 for i, a in enumerate(frames) for b in frames[i + 1:])
    assert cands[0]["rank"] == 1


def test_fuse_requires_both_terms():
    assert np.isnan(fuse_image_evidence(0.9, float("nan"), 0.35))
    assert abs(fuse_image_evidence(0.8, 0.4, 0.25) - 0.7) < 1e-9


GOOD = dict(identity_window_ok=True, selection_ambiguous=False, front_foot_ambiguous=False,
            ground_available=True, first_contact_found=True, image_available=True,
            interval_width_frames=1, landmark_image_agreement_frames=1, ground_independent=True,
            ground_confidence=0.8, ground_sigma_bl=0.03, visibility=0.9)


class TestConfidence:
    def test_all_good_is_high(self):
        assert assign_confidence(GOOD)[0] == "HIGH"

    def test_landmarks_only_is_low(self):
        label, reasons = assign_confidence(dict(GOOD, image_available=False))
        assert label == "LOW" and any("image" in r for r in reasons)

    def test_no_transition_is_uncertain(self):
        assert assign_confidence(dict(GOOD, first_contact_found=False))[0] == "UNCERTAIN"

    def test_identity_problem_is_uncertain(self):
        assert assign_confidence(dict(GOOD, identity_window_ok=False))[0] == "UNCERTAIN"
        assert assign_confidence(dict(GOOD, selection_ambiguous=True))[0] == "UNCERTAIN"
        assert assign_confidence(dict(GOOD, ground_available=False))[0] == "UNCERTAIN"

    def test_wide_interval_is_low(self):
        assert assign_confidence(dict(GOOD, interval_width_frames=5))[0] == "LOW"

    def test_signal_disagreement_is_low(self):
        assert assign_confidence(dict(GOOD, landmark_image_agreement_frames=6))[0] == "LOW"
        assert assign_confidence(dict(GOOD, landmark_image_agreement_frames=None))[0] == "LOW"

    def test_low_ground_reliability_blocks_high(self):
        label, reasons = assign_confidence(dict(GOOD, ground_confidence=0.41, ground_sigma_bl=0.096))
        assert label == "MEDIUM" and len(reasons) == 2
        assert assign_confidence(dict(GOOD, ground_independent=False))[0] == "MEDIUM"

    def test_kinematic_score_is_not_an_input(self):
        """A huge heuristic/stabilisation score must not change the category."""
        weak = dict(GOOD, image_available=False)
        assert assign_confidence(dict(weak, kinematic_score=0.9999, image_evidence=1.0))[0] == "LOW"

    def test_missing_keys_never_high(self):
        assert assign_confidence({})[0] == "UNCERTAIN"

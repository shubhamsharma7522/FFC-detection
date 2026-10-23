"""Local ground model, sign convention and invalid estimates."""
from __future__ import annotations

import numpy as np

from ground import (GroundSample, LocalGroundModel, find_stance_runs, fit_local_ground,
                    signed_ground_distance)


def _model(points, scale=60.0, bandwidth=90.0):
    samples = [GroundSample(x, y, i, "A", seg) for i, (x, y, seg) in enumerate(points)]
    return LocalGroundModel(samples=samples, bandwidth_px=bandwidth, body_scale_px=scale)


def test_find_stance_runs():
    speed = np.array([5, 1, 1, 1, 5, 1, 1, 1, 1, 5], float)
    runs = find_stance_runs(speed, np.ones(10, bool), still_bl_s=2.0, min_frames=4)
    assert runs == [(5, 9)]


def test_local_fit_follows_sloped_ground():
    pts = [(x, 400 + 0.1 * x, 0) for x in range(0, 100, 5)] + \
          [(x, 400 + 0.1 * x, 1) for x in range(100, 200, 5)]
    est = _model(pts).estimate(120.0)
    assert abs(est.y - 412.0) < 0.5
    assert est.n_segments == 2
    assert est.confidence > 0.5


def test_unavailable_when_no_nearby_samples():
    pts = [(x, 400, 0) for x in range(0, 30)]
    est = _model(pts, bandwidth=20).estimate(800.0)
    assert np.isnan(est.y) and est.confidence == 0.0


def test_single_segment_is_self_referenced_low_confidence():
    pts = [(x, 400, 0) for x in range(0, 60, 2)]
    est = _model(pts).estimate(30.0)
    assert est.n_segments == 1
    assert est.confidence <= 0.5


def test_sign_convention_and_implausible_below():
    pts = [(x, 400, 0) for x in range(0, 100, 4)] + [(x, 400, 1) for x in range(100, 200, 4)]
    m = _model(pts, scale=60)
    d, gy, conf = signed_ground_distance(m, np.array([100.0, 100.0, 100.0, 100.0]),
                                         np.array([370.0, 400.0, 410.0, 450.0]))
    assert d[0] > 0, "foot above ground must be positive"
    assert abs(d[1]) < 1e-6
    assert d[2] < 0
    assert np.isnan(d[3]) and conf[3] == 0.0, "50 px (0.83 BL) below ground is implausible"


def test_fit_from_still_feet_only_uses_identity_frames():
    n = 60
    x = np.full(n, 100.0)
    y = np.full(n, 400.0)
    foot = {"frame_idx": np.arange(n), "x": x, "y": y,
            "speed_bl_s": np.zeros(n), "reliable": np.ones(n, bool)}
    ok = np.zeros(n, bool)
    ok[:30] = True
    m = fit_local_ground({"A": foot}, ok, 60.0, fps=100.0)
    assert all(s.frame_idx < 30 for s in m.samples)
    m2 = fit_local_ground({"A": foot}, np.zeros(n, bool), 60.0, fps=100.0)
    assert not m2.available

"""Kinematic features: units, FPS-scaled windows, smoothing, foot identity, delivery phase."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_features
from features import (compute_acceleration, compute_motion_magnitude, compute_speed,
                      compute_velocity, detect_delivery_phase, estimate_foot_bottom, ms_to_frames,
                      reject_outliers, resolve_foot_tracks, select_front_foot, smooth_1d)


class TestMsToFrames:
    def test_high_fps(self):
        assert ms_to_frames(40, 239.4875) == 10
        assert ms_to_frames(30, 239.4875, odd=True) == 7

    def test_low_fps(self):
        assert ms_to_frames(40, 25.0) == 1

    def test_min_frames(self):
        assert ms_to_frames(1, 25.0, min_frames=3) == 3

    @pytest.mark.parametrize("fps", [0.0, -5.0, float("nan"), float("inf")])
    def test_invalid_fps_raises(self, fps):
        with pytest.raises(ValueError):
            ms_to_frames(10, fps)


class TestSmooth1D:
    def test_constant_signal_unchanged(self):
        arr = np.full(20, 5.0)
        np.testing.assert_allclose(smooth_1d(arr, window=5), arr, atol=1e-6)

    def test_single_nan_interpolated(self):
        out = smooth_1d(np.array([1.0, 2.0, np.nan, 4.0, 5.0]), window=3)
        assert np.isfinite(out).all()

    def test_long_gap_stays_nan(self):
        arr = np.arange(60, dtype=float)
        arr[20:40] = np.nan
        out = smooth_1d(arr, window=5, max_gap=5)
        assert np.all(np.isnan(out[20:40])), "long gaps must not be bridged"
        assert np.isfinite(out[:20]).all() and np.isfinite(out[40:]).all()

    def test_all_nan_returns_nan(self):
        assert np.all(np.isnan(smooth_1d(np.full(10, np.nan), window=3)))

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(42)
        clean = np.linspace(0, 10, 80)
        noisy = clean + rng.normal(0, 2.0, 80)
        sm = smooth_1d(noisy, window=9)
        assert np.sqrt(np.mean((sm - clean) ** 2)) < np.sqrt(np.mean((noisy - clean) ** 2))


class TestUnits:
    def test_velocity_px_per_second(self):
        # 5 px/frame at 25 fps -> 125 px/s
        vel = compute_velocity(np.arange(10, dtype=float) * 5.0, dt=1 / 25)
        assert np.isnan(vel[0])
        np.testing.assert_allclose(vel[1:], 125.0)

    def test_velocity_same_motion_different_fps(self):
        # The same physical motion (100 px/s) sampled at 25 and 240 fps.
        for fps in (25.0, 240.0):
            pos = np.arange(50) * (100.0 / fps)
            np.testing.assert_allclose(compute_velocity(pos, 1 / fps)[1:], 100.0)

    def test_acceleration_px_per_s2(self):
        acc = compute_acceleration(np.arange(10, dtype=float) * 10.0, dt=1 / 25)
        np.testing.assert_allclose(acc[1:], 250.0)

    def test_zero_dt_nan(self):
        assert np.all(np.isnan(compute_velocity(np.arange(5.0), 0.0)))
        assert np.all(np.isnan(compute_acceleration(np.ones(5), 0.0)))

    def test_nan_propagates(self):
        vel = compute_velocity(np.array([1.0, np.nan, 3.0, 4.0]), 0.04)
        assert np.isnan(vel[1]) and np.isnan(vel[2])

    def test_motion_magnitude(self):
        m = compute_motion_magnitude(np.array([0.0, 3.0]), np.array([0.0, 4.0]))
        assert abs(m[1] - 5.0) < 1e-9

    def test_speed_fixed_baseline(self):
        fps = 240.0
        x = np.arange(100) * 2.0          # 2 px/frame = 480 px/s
        sp = compute_speed(x, np.zeros(100), fps, baseline_frames=5)
        np.testing.assert_allclose(sp, 480.0)

    def test_speed_baseline_reduces_jitter(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1.0, 500)        # stationary foot, 1 px jitter
        fast = compute_speed(x, np.zeros(500), 240.0, 2)
        slow = compute_speed(x, np.zeros(500), 240.0, 10)
        assert np.nanmean(slow) < np.nanmean(fast)


def test_reject_outliers_removes_spike():
    v = np.full(40, 380.0)
    v[20:23] = [340, 320, 330]
    out, mask = reject_outliers(v, window=15, floor=10.0)
    assert mask[20:23].all() and not mask[:20].any()
    assert np.isnan(out[21])


class TestFootBottom:
    def test_heel_and_toe(self):
        assert estimate_foot_bottom((10.0, 400.0), (50.0, 410.0), (30.0, 380.0)) == (30.0, 410.0)

    def test_fallbacks(self):
        assert estimate_foot_bottom((20.0, 390.0), None, (20.0, 370.0)) == (20.0, 390.0)
        assert estimate_foot_bottom(None, (30.0, 400.0), None) == (30.0, 400.0)
        assert estimate_foot_bottom(None, None, (25.0, 380.0)) == (25.0, 380.0)
        assert estimate_foot_bottom(None, None, None) is None


def test_resolve_foot_tracks_undoes_label_swaps():
    n = 40
    left = np.tile([0.0, 400.0], (n, 1))
    right = np.tile([100.0, 400.0], (n, 1))
    swap = np.arange(n) % 3 == 0
    left[swap], right[swap] = right[swap].copy(), left[swap].copy()
    a, b, label_a, swapped = resolve_foot_tracks(left, right, max_gap=5)
    # Which foot becomes "A" at initialisation is arbitrary; each track must stay on one foot.
    assert np.ptp(a[:, 0]) == 0 and np.ptp(b[:, 0]) == 0
    assert {a[0, 0], b[0, 0]} == {0.0, 100.0}
    assert swapped.sum() > 0
    assert set(label_a) == {"LEFT", "RIGHT"}


def _delivery_scene():
    """Run-up -> bound (both feet up) -> B lands first (back foot) -> A lands (front)."""
    n, scale = 200, 60.0
    ax = np.linspace(700, 200, n)
    bx = np.linspace(720, 260, n)
    ay = np.full(n, 400.0)
    by = np.full(n, 400.0)
    ay[50:120] = 340.0            # A up from bound until frame 120
    by[50:90] = 340.0             # B up until frame 90
    ax[120:] = ax[120]            # A planted
    bx[90:] = bx[90]              # B planted
    f = make_features(ax, ay, bx, by, scale=scale)
    dist = {"A": 400.0 - ay, "B": 400.0 - by}
    return f, dist


def test_detect_delivery_phase_orders_landings():
    f, dist = _delivery_scene()
    d = detect_delivery_phase(f, dist, fps=100.0)
    assert d is not None
    assert d["bound_start_frame"] == 50 and d["bound_end_frame"] == 89
    assert d["back_foot"] == "B" and d["front_foot"] == "A"
    assert d["search_window_frames"][0] == 90


def test_no_bound_returns_none():
    f, _ = _delivery_scene()
    zero = {"A": np.zeros(200), "B": np.zeros(200)}
    assert detect_delivery_phase(f, zero, fps=100.0) is None


def test_select_front_foot_uses_delivery_and_marks_side_unverified():
    f, dist = _delivery_scene()
    front, ev = select_front_foot(f, detect_delivery_phase(f, dist, fps=100.0))
    assert front == "A"
    assert ev["method"] == "second_landing_after_pre_delivery_bound"
    assert ev["anatomical_side_status"].startswith("UNVERIFIED")

"""First-contact event detection: state machine, sole-edge arrival, regressions."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from contact_events import (EventConfig, SoleEdgeConfig, detect_first_contact, method_configs,
                            sole_edge_arrival)
from features import central_velocity, compute_speed, smooth_1d
from ground import ContactGround

FPS = 240.0
BL = 60.0
TC = 60          # array index of the true toe contact in the synthetic scenes
GROUND = 400.0


def _scene(n=130, tc=TC, heel_lag=10, heel_raise=15.0, toe_speed=3.0, start=0,
           noise=0.0, seed=0, heel_stays_up=False):
    """Toe descends at `toe_speed` px/frame and touches at `tc`; heel lands `heel_lag` later."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    toe_y = GROUND - np.clip(tc - t, 0, None) * toe_speed
    heel_land = n + 100 if heel_stays_up else tc + heel_lag
    heel_y = np.where(t < tc, toe_y - heel_raise,
                      np.minimum(GROUND, GROUND - heel_raise + (t - tc) * heel_raise / max(heel_lag, 1)))
    if heel_stays_up:
        heel_y = np.where(t < tc, toe_y - heel_raise, GROUND - heel_raise)
    heel_y = np.where(t >= heel_land, GROUND, heel_y)
    toe_x = np.full(n, 300.0)
    heel_x = np.full(n, 340.0)
    if noise:
        toe_y = smooth_1d(toe_y + rng.normal(0, noise, n), window=5)
        heel_y = smooth_1d(heel_y + rng.normal(0, noise, n), window=5)
    foot_y = (toe_y + heel_y) / 2.0
    foot_x = (toe_x + heel_x) / 2.0
    ft = {
        "x": foot_x, "y": foot_y,
        "speed_bl_s": compute_speed(foot_x, foot_y, FPS, 4) / BL,
        "toe_x": toe_x, "toe_y": toe_y, "toe_y_raw": toe_y, "toe_visibility": np.ones(n),
        "toe_vy": central_velocity(toe_y, FPS, 2),
        "heel_x": heel_x, "heel_y": heel_y, "heel_visibility": np.ones(n),
        "heel_vy": central_velocity(heel_y, FPS, 2),
    }
    status = np.array(["tracked"] * n, dtype=object)
    return {"feet": {"A": ft}, "frame_idx": np.arange(start, start + n),
            "timestamp": np.arange(start, start + n) / FPS, "identity_status": status,
            "body_scale_median_px": BL}


def _grounds(n=130, sigma=1.0, conf=0.8, y=GROUND):
    g = ContactGround(y=np.full(n, y), sigma_px=np.full(n, sigma), confidence=np.full(n, conf),
                      independent=True)
    return {"toe": g, "heel": g}


def _image(t_strict, t_early=None):
    return {"available": True, "t_strict": t_strict,
            "t_early": t_strict if t_early is None else t_early, "median_edge_by_frame": {}}


def _run(feats, grounds=None, image=None, cfg=None, window=(0, 130)):
    return detect_first_contact(feats, "A", grounds or _grounds(), window, FPS, image,
                                cfg or EventConfig())


# ── first contact vs stabilisation ───────────────────────────────────────────

def test_first_contact_precedes_and_is_not_replaced_by_settling():
    f = _scene()
    r = _run(f, image=_image(TC))
    assert r["first_contact_frame"] == TC
    assert r["settling_frame"] is not None and r["settling_frame"] >= TC + 8
    states = [row["state"] for row in r["rows"]]
    assert states.count("FIRST_CONTACT") == 1
    assert states.index("FIRST_CONTACT") < states.index("SETTLING")


def test_landmark_only_detector_is_not_pulled_to_settling():
    f = _scene()
    r = _run(f, cfg=replace(EventConfig(), use_image=False))
    assert r["first_contact_frame"] is not None
    assert abs(r["first_contact_frame"] - TC) <= 2
    assert r["first_contact_frame"] < r["settling_frame"]


def test_raised_heel_with_toe_contact_counts():
    f = _scene(heel_stays_up=True)
    r = _run(f, image=_image(TC))
    assert r["first_contact_frame"] == TC
    row = next(x for x in r["rows"] if x["frame_idx"] == TC)
    assert row["d_heel_px"] > 10, "heel is still raised at the toe-contact frame"


# ── robustness ───────────────────────────────────────────────────────────────

def test_noisy_landmarks():
    f = _scene(noise=0.6, seed=3)
    r = _run(f, cfg=replace(EventConfig(), use_image=False))
    assert r["first_contact_frame"] is not None
    assert abs(r["first_contact_frame"] - TC) <= 3


def test_identity_gap_blocks_contact_inside_gap():
    f = _scene()
    f["identity_status"][TC - 1:TC + 4] = "gap"
    r = _run(f, image=_image(TC))
    fc = r["first_contact_frame"]
    assert fc is None or fc >= TC + 4
    gap_rows = [x for x in r["rows"] if x["identity_status"] == "gap"]
    assert all(not np.isfinite(x["contact_score"]) for x in gap_rows)


def test_missing_toe_landmarks_fall_back_to_heel_or_image():
    f = _scene()
    f["feet"]["A"]["toe_y"][:] = np.nan
    f["feet"]["A"]["toe_vy"][:] = np.nan
    r = _run(f, image=_image(TC))
    assert r["first_contact_frame"] is not None


def test_low_ground_confidence_widens_tolerance_and_geometry_alone_fires_early():
    f = _scene()
    loose = _grounds(sigma=12.0, conf=0.05)
    geo = _run(f, grounds=loose, cfg=method_configs()["C_toe_ground_geometry"])
    hyb = _run(f, grounds=loose, image=_image(TC))
    assert geo["first_contact_frame"] is not None and geo["first_contact_frame"] < TC - 3
    assert abs(hyb["first_contact_frame"] - TC) <= 1
    row = next(x for x in hyb["rows"] if x["frame_idx"] == TC)
    assert row["tol_px"] > 20


def test_missing_image_evidence_is_nan_not_zero():
    f = _scene()
    r = _run(f, image={"available": False, "reason": "test"})
    assert r["image_used"] is False
    assert all(not np.isfinite(x["image_cue"]) for x in r["rows"])
    assert r["first_contact_frame"] is not None


def test_original_frame_numbering_preserved():
    f = _scene(start=1500)
    r = _run(f, image=_image(1500 + TC))
    assert r["first_contact_frame"] == 1500 + TC
    assert r["rows"][0]["frame_idx"] == 1500


def test_requires_airborne_before_contact():
    f = _scene()
    r = _run(f, image=_image(TC), window=(TC + 5, 130))   # starts with the foot already down
    assert r["first_contact_frame"] is None
    assert any("AIRBORNE" in s for s in r["reasons"])


def test_uncertain_interval_from_image_bounds():
    f = _scene()
    cfg = replace(EventConfig(), use_geometry=False, use_arrest=False)
    r = _run(f, image=_image(TC + 1, t_early=TC - 1), cfg=cfg)
    assert r["interval"] == [TC - 1, TC + 1]
    assert r["interval"][0] <= r["first_contact_frame"] <= r["interval"][1]


# ── sole-edge arrival (image) ────────────────────────────────────────────────

def _shoe_frames(n=60, contact=20, heel_lag=6, speed=3, rest=200):
    """Bright shoe descending onto a darker pitch; toe side lands first, heel side later."""
    frames = {}
    for f in range(n):
        img = np.full((300, 300, 3), 90, np.uint8)
        for x in range(100, 160):
            lag = (x - 100) / 60.0 * heel_lag          # toe at x=100, heel at x=160
            bottom = rest - max(0.0, (contact + lag - f) * speed)
            img[int(bottom) - 25:int(bottom), x] = 220
        frames[f] = img
    return frames


def test_sole_edge_arrival_finds_toe_first():
    fr = _shoe_frames()
    res = sole_edge_arrival(fr, list(range(0, 45)), (100.0, 198.0), 160.0, list(range(45, 60)),
                            BL, FPS, SoleEdgeConfig(zone_bl=0.35))
    assert res["available"], res["reason"]
    assert res["polarity"] == -1
    assert abs(res["t_strict"] - 20) <= 1
    assert res["t_early"] <= res["t_strict"]


def test_sole_edge_static_edge_is_not_contact():
    fr = {f: _shoe_frames(n=1, contact=-100)[0] for f in range(60)}    # shoe never moves
    res = sole_edge_arrival(fr, list(range(0, 45)), (100.0, 198.0), 160.0, list(range(45, 60)),
                            BL, FPS)
    assert not res["available"]
    assert "descending" in res["reason"]


def test_sole_edge_missing_rest_frames_unavailable():
    fr = _shoe_frames()
    res = sole_edge_arrival(fr, list(range(0, 45)), (100.0, 198.0), 160.0, [100, 101],
                            BL, FPS)
    assert not res["available"] and "settled" in res["reason"]


@pytest.mark.parametrize("fps", [120.0, 240.0])
def test_windows_scale_with_fps(fps):
    """Same physical motion at a different frame rate gives the same contact time."""
    k = fps / 240.0
    n = int(130 * k)
    tc = int(TC * k)
    f = _scene(n=n, tc=tc, heel_lag=int(10 * k), toe_speed=3.0 / k)
    f["timestamp"] = f["frame_idx"] / fps
    for p in ("toe", "heel"):
        f["feet"]["A"][f"{p}_vy"] = central_velocity(f["feet"]["A"][f"{p}_y"], fps, 2)
    f["feet"]["A"]["speed_bl_s"] = compute_speed(f["feet"]["A"]["x"], f["feet"]["A"]["y"], fps, 4) / BL
    r = detect_first_contact(f, "A", _grounds(n), (0, n), fps, _image(tc),
                             replace(EventConfig()))
    assert abs(r["first_contact_frame"] / fps - TC / 240.0) <= 1.5 / fps


def test_no_pose_detections_gives_no_contact():
    """All frames without a target detection: no score, no transition, explicit reason."""
    f = _scene()
    f["identity_status"][:] = "not_present"
    r = _run(f, image=_image(TC))
    assert r["first_contact_frame"] is None
    assert all(not np.isfinite(x["contact_score"]) for x in r["rows"])
    assert r["reasons"]


def test_contact_evidence_plot_uses_measured_rows(tmp_path):
    from annotator import save_contact_evidence_plot
    fr = _shoe_frames()
    img = sole_edge_arrival(fr, list(range(0, 45)), (100.0, 198.0), 160.0, list(range(45, 60)),
                            BL, FPS)
    assert len(img["edges_by_frame"][20]) == len(img["columns"])
    r = _run(_scene(), image=_image(TC))
    out = save_contact_evidence_plot(img, r["rows"], r["first_contact_frame"], r["interval"],
                                     r["settling_frame"], tmp_path / "e.png")
    assert out is not None and out.stat().st_size > 10_000

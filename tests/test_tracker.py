"""Multi-person target selection and tracking continuity."""
from __future__ import annotations

from conftest import make_pose_array
from tracker import PoseDetection, TrackerConfig, build_tracklets, select_target

FPS = 100.0


def _scene(n=100, near_gap=None, swap_slots=True):
    """Near person (scale 60) moves left 3 px/frame; far person (scale 30) drifts 1 px/frame."""
    frames = []
    for f in range(n):
        near = PoseDetection.from_landmarks(f, 0, make_pose_array(700 - 3 * f, 300, 60))
        far = PoseDetection.from_landmarks(f, 1, make_pose_array(250 + 1.0 * f, 200, 30))
        dets = [far]
        if near_gap is None or not (near_gap[0] <= f < near_gap[1]):
            dets.append(near)
        if swap_slots and f % 2:
            dets = dets[::-1]
        for slot, d in enumerate(dets):
            d.slot = slot
        frames.append(dets)
    return frames


def test_detection_geometry():
    d = PoseDetection.from_landmarks(5, 0, make_pose_array(100, 200, 50))
    assert d.center == (100.0, 200.0)
    assert abs(d.scale - 50.0) < 1e-9
    assert d.bbox[1] <= 150 and d.bbox[3] >= 275


def test_slot_order_does_not_change_identity():
    tr = build_tracklets(_scene(), FPS)
    long = [t for t in tr if len(t.frames) > 50]
    assert len(long) == 2
    for t in long:
        scales = {round(d.scale) for d in t.dets}
        assert len(scales) == 1, "a tracklet mixed two people"


def test_auto_selects_near_camera_person():
    target = select_target(build_tracklets(_scene(), FPS), FPS)
    assert target is not None
    assert target.summary()["median_body_scale_px"] == 60.0
    assert set(target.frame_status.values()) == {"tracked"}
    assert not target.selection_ambiguous


def test_short_gap_kept_as_gap_not_filled_with_other_person():
    target = select_target(build_tracklets(_scene(near_gap=(40, 45)), FPS), FPS)
    for f in range(40, 45):
        assert target.status(f) == "gap"
        assert target.detection(f) is None
    assert target.status(46) == "tracked"


def test_long_gap_not_bridged_by_tracklet():
    cfg = TrackerConfig(max_gap_ms=150, link_gap_ms=200)
    tr = build_tracklets(_scene(n=160, near_gap=(40, 80)), FPS, cfg)
    near = [t for t in tr if round(t.median_scale) == 60]
    assert len(near) == 2, "a 400 ms gap must split the track"


def test_never_switches_to_distant_person_when_target_missing():
    target = select_target(build_tracklets(_scene(near_gap=(40, 45)), FPS), FPS)
    for det in target.frame_det.values():
        assert round(det.scale) == 60


def test_roi_overrides_automatic_choice():
    target = select_target(build_tracklets(_scene(), FPS), FPS, roi=(200, 150, 150, 100), hint_frame=10)
    assert target.selection_method == "manual_roi"
    assert target.summary()["median_body_scale_px"] == 30.0


def test_comparable_rival_flags_ambiguity():
    frames = []
    for f in range(100):
        a = PoseDetection.from_landmarks(f, 0, make_pose_array(700 - 3 * f, 300, 60))
        b = PoseDetection.from_landmarks(f, 1, make_pose_array(100 + 3 * f, 300, 58))
        frames.append([a, b])
    target = select_target(build_tracklets(frames, FPS), FPS)
    assert target.selection_ambiguous

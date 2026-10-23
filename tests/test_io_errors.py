"""Model-file handling, output-writer failures and CLI ground-truth guard."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from annotator import write_annotated_outputs
from pose_estimator import _ensure_model


def test_model_download_failure_has_recovery_hint(tmp_path):
    target = tmp_path / "pose.task"
    with pytest.raises(RuntimeError) as exc:
        _ensure_model(target, "file:///definitely/missing/pose.task")
    assert "Recovery" in str(exc.value)
    assert not target.exists() and not target.with_suffix(".task.part").exists()


def test_tiny_model_file_rejected(tmp_path):
    target = tmp_path / "pose.task"
    target.write_bytes(b"x" * 10)
    with pytest.raises(RuntimeError, match="invalid"):
        _ensure_model(target, "file:///unused")


def test_existing_model_returned(tmp_path):
    target = tmp_path / "pose.task"
    target.write_bytes(b"x" * 4096)
    assert _ensure_model(target, "file:///unused") == target


def test_writer_failure_raises(tmp_path):
    frames = [(0, 0.0, np.zeros((48, 64, 3), np.uint8))]
    with pytest.raises(RuntimeError):
        write_annotated_outputs(iter(frames), {}, {}, {}, {"predicted": 0}, 30.0, (64, 48),
                                tmp_path / "missing_dir" / "out.mp4", None)


def test_annotated_video_holds_predicted_frame(tmp_path):
    import cv2
    frames = [(i, i / 30.0, np.zeros((48, 64, 3), np.uint8)) for i in range(10)]
    out = write_annotated_outputs(iter(frames), {}, {}, {}, {"predicted": 5}, 30.0, (64, 48),
                                  tmp_path / "a.mp4", tmp_path / "c.mp4", hold_seconds=1.0)
    cap = cv2.VideoCapture(out["annotated_video"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == 10 + 30, "1 s hold at 30 fps adds 30 frames"
    assert Path(out["contact_clip"]).stat().st_size > 0


def test_cli_rejects_ground_truth_without_provenance(tmp_path):
    import cv2
    from main import _parse_args, run_pipeline
    v = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    args = _parse_args(["--input", str(v), "--output", str(tmp_path / "o"), "--ground-truth", "3"])
    assert run_pipeline(args) == 6


def test_cli_missing_video_exit_code(tmp_path):
    from main import _parse_args, run_pipeline
    args = _parse_args(["--input", str(tmp_path / "nope.mp4"), "--output", str(tmp_path / "o")])
    assert run_pipeline(args) == 2


def test_hold_is_placed_on_the_predicted_frame_and_order_is_preserved(tmp_path):
    """Frame i has grey level 20*i; the held copies must be frame 5, then frame 6 follows."""
    import cv2
    size = (96, 160)
    frames = [(i, i / 30.0, np.full((size[1], size[0], 3), 20 * i, np.uint8)) for i in range(10)]
    out = write_annotated_outputs(iter(frames), {}, {}, {}, {"predicted": 5}, 30.0, size,
                                  tmp_path / "a.mp4", None, hold_seconds=0.5)
    cap = cv2.VideoCapture(out["annotated_video"])
    levels = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        levels.append(float(fr[130:150, 70:90].mean()))     # corner without labels
    cap.release()
    hold = 15
    assert len(levels) == 10 + hold
    assert abs(levels[5] - 100) < 8
    assert all(abs(v - 100) < 8 for v in levels[6:6 + hold]), "held copies are the predicted frame"
    assert abs(levels[6 + hold] - 120) < 8, "original frame 6 follows the hold"


def test_overlay_marks_interval_and_settling_differently():
    from annotator import draw_overlay
    base = np.zeros((120, 640, 3), np.uint8)
    ev = {"predicted": 10, "interval": [9, 10], "settling": 13, "confidence": "MEDIUM"}
    imgs = {f: draw_overlay(base, f, f / 240.0, None, None, None, ev) for f in (8, 9, 10, 13)}
    band = lambda im: im[36:80].astype(int)
    assert np.array_equal(band(imgs[8]), band(base)), "no event label outside interval/settling"
    for f in (9, 10, 13):
        assert not np.array_equal(band(imgs[f]), band(base))
    assert not np.array_equal(band(imgs[9]), band(imgs[10]))
    assert not np.array_equal(band(imgs[13]), band(imgs[10]))

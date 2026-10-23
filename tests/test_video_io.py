"""Video metadata, FPS validation, ROI/crop mapping, decoding and I/O error handling."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_io import (VideoMeta, VideoReader, _fourcc_to_str, crop_to_original, is_valid_fps,
                      original_to_crop, parse_roi, validate_roi)


def _meta(fps, frame_count=100):
    return VideoMeta(path="t.mp4", width=640, height=480, fps=fps, frame_count=frame_count,
                     fourcc_str="mp4v", duration_seconds=frame_count / fps if fps > 0 else math.nan)


def _write_video(path: Path, n=12, fps=30.0, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for i in range(n):
        img = np.full((size[1], size[0], 3), i * 20 % 255, np.uint8)
        w.write(img)
    w.release()
    return path


class TestTimestamps:
    def test_frame_to_seconds(self):
        assert abs(_meta(25.0).timestamp(25) - 1.0) < 1e-12
        assert _meta(30.0).timestamp(0) == 0.0
        assert abs(_meta(239.4875).timestamp(1630) - 1630 / 239.4875) < 1e-12

    def test_zero_fps_gives_nan(self):
        assert math.isnan(_meta(0.0).timestamp(10))

    @pytest.mark.parametrize("fps,ok", [(30, True), (239.5, True), (0, False), (-1, False),
                                        (float("nan"), False), (1e6, False)])
    def test_is_valid_fps(self, fps, ok):
        assert is_valid_fps(fps) is ok


class TestRoi:
    def test_parse(self):
        assert parse_roi("10, 20, 30, 40") == (10, 20, 30, 40)
        assert parse_roi(None) is None and parse_roi("") is None

    @pytest.mark.parametrize("bad", ["1,2,3", "a,b,c,d"])
    def test_parse_invalid(self, bad):
        with pytest.raises(ValueError):
            parse_roi(bad)

    @pytest.mark.parametrize("roi", [(0, 0, 0, 10), (-1, 0, 10, 10), (600, 0, 100, 10)])
    def test_validate_rejects(self, roi):
        with pytest.raises(ValueError):
            validate_roi(roi, 640, 480)

    def test_crop_round_trip(self):
        roi = (100, 50, 200, 200)
        assert crop_to_original(10.0, 20.0, roi) == (110.0, 70.0)
        assert original_to_crop(110.0, 70.0, roi) == (10.0, 20.0)
        assert crop_to_original(5.0, 6.0, None) == (5.0, 6.0)


def test_fourcc():
    code = ord("m") | (ord("p") << 8) | (ord("4") << 16) | (ord("v") << 24)
    assert _fourcc_to_str(code) == "mp4v"
    assert isinstance(_fourcc_to_str(0), str)


class TestReader:
    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            VideoReader(Path("definitely_missing_abc123.mp4"))

    def test_unreadable_file(self, tmp_path):
        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"not a video")
        with pytest.raises((RuntimeError, ValueError)):
            VideoReader(bad)

    def test_streaming_and_indices(self, tmp_path):
        r = VideoReader(_write_video(tmp_path / "v.mp4"))
        idx = [i for i, _, _ in r.iter_frames()]
        assert idx == list(range(len(idx))) and len(idx) == 12

    def test_read_selected_frames(self, tmp_path):
        r = VideoReader(_write_video(tmp_path / "v.mp4"))
        got = r.read_frames([3, 7, 50])
        assert sorted(got) == [3, 7], "frames beyond the end are absent, not invented"

    def test_fps_override(self, tmp_path):
        r = VideoReader(_write_video(tmp_path / "v.mp4"), fps_override=120.0)
        assert r.meta.fps == 120.0 and r.meta.fps_source == "user_override"
        with pytest.raises(ValueError):
            VideoReader(tmp_path / "v.mp4", fps_override=0.0)

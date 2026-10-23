"""Shared test setup: make src/ importable and provide synthetic builders."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def make_pose_array(cx: float, cy: float, scale: float, vis: float = 1.0) -> np.ndarray:
    """(33, 3) landmark array: hips at (cx, cy), shoulders one scale above, feet below."""
    arr = np.zeros((33, 3))
    arr[:, 0] = cx
    arr[:, 1] = cy
    arr[:, 2] = vis
    arr[[11, 12], 1] = cy - scale
    arr[25:33, 1] = cy + 1.5 * scale
    arr[[27, 29, 31], 0] = cx - 0.2 * scale
    arr[[28, 30, 32], 0] = cx + 0.2 * scale
    return arr


def make_features(front_x, front_y, other_x, other_y, fps=100.0, scale=60.0, vis=1.0,
                  status=None):
    """Minimal feature dict (as built by features.build_bowler_features)."""
    from features import compute_speed
    n = len(front_x)
    st = np.array(status if status is not None else ["tracked"] * n, dtype=object)
    feet = {}
    for name, x, y in (("A", front_x, front_y), ("B", other_x, other_y)):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        feet[name] = {
            "frame_idx": np.arange(n), "x": x, "y": y,
            "speed_bl_s": compute_speed(x, y, fps, 2) / scale,
            "visibility": np.full(n, vis), "reliable": np.isfinite(x),
            "mp_label": np.array(["LEFT" if name == "A" else "RIGHT"] * n, dtype=object),
        }
    return {
        "frame_idx": np.arange(n), "timestamp": np.arange(n) / fps,
        "identity_status": st, "identity_ok": st == "tracked",
        "body_scale_median_px": scale,
        "hip_x": np.linspace(800, 200, n),       # travelling right -> left
        "label_swaps": 0, "feet": feet,
    }

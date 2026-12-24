"""Wrist search windows used to find a hand near a pose wrist."""
from __future__ import annotations

import numpy as np

L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
WRIST_CONF = 0.50
ELBOW_CONF = 0.30
MIN_SIDE_PX = 24

V2_LEAD = 0.40
V2_SCALE = 2.0
V2_MIN_FRAC = 0.14
V2_MAX_FRAC = 0.28
V2_WIDE_FRAC = 0.50
V2_WIDE_SCALE = 2.4
V2_NOELBOW_FRAC = 0.20


def square_in_frame(cx: float, cy: float, side: float, fw: int, fh: int) -> tuple[int, int, int, int]:
    """Square window centered on (cx, cy), shifted inward so it is never clipped."""
    side = int(round(min(max(side, MIN_SIDE_PX), fw, fh)))
    x1 = int(round(min(max(cx - side / 2.0, 0), fw - side)))
    y1 = int(round(min(max(cy - side / 2.0, 0), fh - side)))
    return x1, y1, x1 + side, y1 + side


def hand_window_v2(
    wrist_xy: np.ndarray,
    elbow_xy: np.ndarray | None,
    box_h: float,
    fw: int,
    fh: int,
) -> tuple[int, int, int, int]:
    lo, hi = V2_MIN_FRAC * box_h, V2_MAX_FRAC * box_h
    if elbow_xy is not None:
        forearm = wrist_xy - elbow_xy
        length = float(np.linalg.norm(forearm))
        if length >= 4.0:
            center = wrist_xy + forearm / length * (V2_LEAD * length)
            side = float(np.clip(V2_SCALE * length, lo, hi))
            return square_in_frame(center[0], center[1], side, fw, fh)
    return square_in_frame(wrist_xy[0], wrist_xy[1], V2_NOELBOW_FRAC * box_h, fw, fh)


def hand_window_wide(
    wrist_xy: np.ndarray,
    elbow_xy: np.ndarray | None,
    box_h: float,
    fw: int,
    fh: int,
) -> tuple[int, int, int, int]:
    """Fallback search window for hands that fill more of the frame than the clamp allows."""
    if elbow_xy is not None:
        forearm = wrist_xy - elbow_xy
        length = float(np.linalg.norm(forearm))
        if length >= 4.0:
            center = wrist_xy + forearm / length * (V2_LEAD * length)
            side = float(min(V2_WIDE_SCALE * length, V2_WIDE_FRAC * box_h))
            return square_in_frame(center[0], center[1], side, fw, fh)
    return square_in_frame(wrist_xy[0], wrist_xy[1], 0.35 * box_h, fw, fh)

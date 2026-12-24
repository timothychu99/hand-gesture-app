"""Box helpers for the live gesture app."""
from __future__ import annotations

import cv2
import numpy as np


def padded_crop(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    H, W = img.shape[:2]
    canvas = np.full((y2 - y1, x2 - x1, 3), 114, np.uint8)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    canvas[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return canvas


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def sharpness(img: np.ndarray, x: float, y: float, w: float, h: float) -> float:
    """Laplacian variance of the hand box resized to 64x64."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(int(x), 0), max(int(y), 0), min(int(x + w), W), min(int(y + h), H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    g = cv2.cvtColor(cv2.resize(img[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

"""Low-light enhancement: CLAHE (OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np


def clahe(img_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8, gray_sat_thr: float = 0.08):
    """CLAHE on gray if the image is ~grayscale (IR), else on the L channel of LAB. Same shape out."""
    a = np.ascontiguousarray(img_rgb, dtype=np.uint8)
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    sat = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255.0
    if sat < gray_sat_thr:
        g = eq.apply(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
        return np.stack([g, g, g], -1)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    lab[..., 0] = eq.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

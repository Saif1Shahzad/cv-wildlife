"""Segment-uniform frame sampling.

Baseline protocol after Deng et al., "Real-Wild-VLM", CVPRW 2026 (Eq. 1): split a clip of T
frames into N equal segments and take the centre frame of each.
"""
from __future__ import annotations

from pathlib import Path

from src.common.images import load_rgb, resize_long_side


def segment_uniform_indices(T: int, N: int = 10) -> list[int]:
    return [min(T - 1, int(i * T / N + 0.5 * T / N)) for i in range(N)]  # clamp for T < N


def load_clip_frames(frame_dir, N: int = 10, long_side: int | None = 512):
    paths = sorted(Path(frame_dir).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frames in {frame_dir}")
    return [resize_long_side(load_rgb(paths[i]), long_side)
            for i in segment_uniform_indices(len(paths), N)]

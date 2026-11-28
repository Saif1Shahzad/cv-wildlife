"""Minimal greedy IoU tracker (3 fps frame stream) used for counting and per-track crops."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.improved.detector import Box


def iou_xyxy(a, b) -> float:
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = iw * ih
    u = a.area() + b.area() - inter
    return inter / u if u > 0 else 0.0


@dataclass
class Track:
    id: int
    frames: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    age: int = 0                      # frames since last match

    @property
    def hits(self):
        return len(self.frames)

    def add(self, f, b):
        self.frames.append(f); self.boxes.append(b); self.scores.append(b.score); self.age = 0


def track(per_frame_boxes, iou_thresh: float = 0.3, max_age: int = 2, min_hits: int = 2) -> list[Track]:
    """per_frame_boxes: list (per frame) of list[Box]. Returns confirmed tracks (>= min_hits)."""
    active, done, nid = [], [], 0
    for f, boxes in enumerate(per_frame_boxes):
        pairs = sorted(((iou_xyxy(t.boxes[-1], b), ti, bi) for ti, t in enumerate(active)
                        for bi, b in enumerate(boxes)), reverse=True)
        used_t, used_b = set(), set()
        for iou, ti, bi in pairs:
            if iou < iou_thresh:
                break
            if ti in used_t or bi in used_b:
                continue
            active[ti].add(f, boxes[bi]); used_t.add(ti); used_b.add(bi)
        for ti, t in enumerate(active):
            if ti not in used_t:
                t.age += 1
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                t = Track(nid); nid += 1
                t.add(f, b); active.append(t)
        still = []
        for t in active:
            (done if t.age > max_age else still).append(t)
        active = still
    return sorted((t for t in done + active if t.hits >= min_hits), key=lambda t: t.id)

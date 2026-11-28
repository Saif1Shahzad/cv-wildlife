from src.improved.detector import Box
from src.improved.tracker import track


def B(x, y=0, s=20):
    return Box(x, y, x + s, y + s, 0.9)


def test_two_objects_moving_apart():
    frames = [[B(10 + 3 * i), B(200 - 3 * i)] for i in range(6)]
    tr = track(frames)
    assert len(tr) == 2 and all(t.hits == 6 for t in tr)


def test_one_frame_gap_same_track():
    frames = [[B(10 + 2 * i)] if i != 3 else [] for i in range(7)]
    tr = track(frames, max_age=2)
    assert len(tr) == 1 and tr[0].hits == 6


def test_single_frame_flicker_discarded():
    frames = [[B(10)], [B(11)], [B(12)], [B(150, 100)], [B(13)], [B(14)]]
    tr = track(frames, min_hits=2)
    assert len(tr) == 1 and all(b.x1 < 50 for b in tr[0].boxes)

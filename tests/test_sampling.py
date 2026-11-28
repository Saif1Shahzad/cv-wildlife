from src.baseline.sampling import load_clip_frames, segment_uniform_indices


def test_indices_T100():
    assert segment_uniform_indices(100, 10) == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]


def test_short_clip_does_not_crash():
    idx = segment_uniform_indices(7, 10)
    assert len(idx) == 10 and max(idx) <= 6 and min(idx) >= 0


def test_load_frames(tiny_frames):
    d, _ = tiny_frames
    fr = load_clip_frames(d, 10, 32)
    assert len(fr) == 10 and max(fr[0].size) == 32

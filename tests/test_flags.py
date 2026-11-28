import pytest

from src.data import flags as F

CFG = {"challenging": {"iou_threshold": 0.7, "min_occlusions": 2}, "size_percentiles": {"small": 25, "large": 75}}


def test_bbox_iou_known():
    assert F.bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert F.bbox_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert F.bbox_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0


def test_masklet_stats_gap_and_none():
    box = [10, 10, 20, 20]
    ann = {"bboxes": [box, box, None, box, [], box], "areas": [400, 400, None, 400, None, 400]}
    s = F.masklet_stats(ann, 100, 100)
    assert s["present_frames"] == 4
    assert s["occlusions"] == 2                       # two present->absent->present gaps
    assert s["mean_size"] == pytest.approx(0.04)
    assert s["mean_iou"] == 1.0


def test_video_flags():
    steady = {"present_frames": 5, "mean_size": 0.1, "mean_iou": 0.9, "occlusions": 0}
    jumpy = {"present_frames": 5, "mean_size": 0.3, "mean_iou": 0.4, "occlusions": 0}
    assert not F.video_flags([steady], {}, CFG)["challenging"]
    vf = F.video_flags([steady, jumpy], {}, CFG)
    assert vf["challenging"] and vf["multi"] and vf["n_masklets"] == 2
    assert vf["mean_size"] == pytest.approx(0.2)


def test_percentiles():
    lo, hi = F.size_percentiles(range(1, 101), CFG)
    assert lo < hi and 25 < lo < 27 and 75 < hi < 77


def test_night_flag(tmp_path):
    from PIL import Image
    g, c = tmp_path / "g.jpg", tmp_path / "c.jpg"
    Image.new("RGB", (16, 16), (90, 90, 90)).save(g)
    Image.new("RGB", (16, 16), (200, 40, 40)).save(c)
    assert F.saturation_night_flag([g], 0.08)[0] is True
    assert F.saturation_night_flag([c], 0.08)[0] is False

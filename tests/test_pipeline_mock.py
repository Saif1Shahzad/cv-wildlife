import numpy as np
from PIL import Image

from src.common.vlm import MockVLM
from src.improved.detector import DummyDetector
from src.improved.enhance import clahe
from src.improved.pipeline import VARIANTS, WildlifePipeline

CFG = {"detector": {"conf_tau": 0.5, "conf_low": 0.25, "tiles": 2},
       "enhance": {"clip_limit": 2.0, "tile_grid": 8},
       "tracker": {"iou_thresh": 0.3, "max_age": 2, "min_hits": 2},
       "crops": {"top_k": 4, "pad_frac": 0.15, "max_side": 448}}
CLASSES = ["Roe Deer", "Red Fox", "Wild Boar"]


def make_clip(tmp, with_animal):
    paths = []
    for i in range(12):
        a = np.full((90, 120, 3), 10, np.uint8)
        if with_animal:
            a[30:60, 10 + 3 * i:40 + 3 * i] = 255
        p = tmp / f"{i:04d}.jpg"
        Image.fromarray(a).save(p, quality=100)
        paths.append(p)
    return paths


def pipe(**kw):
    return WildlifePipeline(CFG, MockVLM(), DummyDetector(), CLASSES, **kw)


def test_empty_frames_gate_to_empty(tmp_path):
    p = pipe()
    for v in VARIANTS:
        r = p.run_clip(make_clip(tmp_path, False), v)
        assert r["label"] == "EMPTY" and r["gate"] == "empty" and r["count"] == 0 and r["n_vlm_calls"] == 0


def test_animal_frames_all_variants(tmp_path):
    p = pipe()
    paths = make_clip(tmp_path, True)
    for v in VARIANTS:
        r = p.run_clip(paths, v)
        assert r["label"] in CLASSES and r["count"] == 1 and r["gate"] == "animal", (v, r)
        assert r["n_vlm_calls"] >= 1 and r["boxes"]


def test_cues_select_p2():
    cues = [{"a": "Roe Deer", "b": "Red Fox", "cue": "placeholder cue for test"}]
    assert pipe(cues=cues).prompt_kind == "p2" and pipe().prompt_kind == "p1"


def test_clahe_raises_contrast_and_keeps_shape():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(100, 4, (64, 64, 3)), 0, 255).astype(np.uint8)
    out = clahe(img, 2.0, 8)
    assert out.shape == img.shape and out.std() > img.std()

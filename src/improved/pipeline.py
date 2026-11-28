"""Detect -> Gate -> (Track) -> Crop -> Classify -> Count.

Ablation ladder (each variant builds on the previous):
  I1 detector gate + full-frame VLM (p2)           I2 + tracking and crop-and-zoom
  I3 + CLAHE before detection and cropping         I4 + tiled re-check when the gate sees nothing
  I5 + count = number of confirmed tracks
The VLM prompts/parsing come from src.baseline (improved may import baseline, never the reverse).
Detector: MegaDetector / OWLv2; see src/improved/detector.py for citations.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from PIL import Image

from src.baseline.parse import parse_output
from src.baseline.prompts import build_prompt
from src.baseline.sampling import segment_uniform_indices
from src.common.images import load_rgb, resize_long_side
from src.improved.detector import Box, Detector, tiled_detect
from src.improved.enhance import clahe
from src.improved.tracker import track

VARIANTS = ["I1", "I2", "I3", "I4", "I5"]
USE_CLAHE = {"I3", "I4", "I5"}
USE_TILES = {"I4", "I5"}
CACHE_KEY = {"I1": ("none", 0), "I2": ("none", 0), "I3": ("clahe", 0), "I4": ("clahe", 1), "I5": ("clahe", 1)}


def box_from_list(l) -> Box:
    return Box(l[0], l[1], l[2], l[3], l[4], l[5] if len(l) > 5 else "animal")


class WildlifePipeline:
    def __init__(self, cfg: dict, vlm, detector: Detector, classes: list[str], cues=None,
                 n_frames: int = 10, long_side: int = 512, tau: float | None = None,
                 prompt_kind: str | None = None, det_cache: dict | None = None):
        self.cfg, self.vlm, self.det, self.classes, self.cues = cfg, vlm, detector, classes, cues
        self.n_frames, self.long_side = n_frames, long_side
        self.tau = tau if tau is not None else cfg["detector"].get("conf_tau")
        if self.tau is None:
            raise ValueError("conf_tau is not set: run `python -m src.improved.cache_detections tune_tau` first")
        self.conf_low = cfg["detector"].get("conf_low") or self.tau / 2
        self.prompt_kind = prompt_kind or ("p2" if cues else "p1")
        self.prompt = build_prompt(self.prompt_kind, classes, cues, n_frames=n_frames)
        self.det_cache = det_cache or {}

    # -------------------------------------------------------------- helpers
    def _detect(self, frames_np, clip_id):
        """-> (per-frame animal boxes, has_person, per-frame cached tile boxes or None, cached?)"""
        rec = self.det_cache.get(clip_id)
        if rec is not None and len(rec["frames"]) == len(frames_np):
            fr = rec["frames"]
            boxes = [[box_from_list(b) for b in f["boxes"]] for f in fr]
            tiles = [[box_from_list(b) for b in f.get("tile_boxes", [])] for f in fr] \
                if fr and "tile_boxes" in fr[0] else None
            cached = True
        else:
            boxes = self.det.detect(frames_np)
            tiles, cached = None, False
        person = any(b.label == "person" and b.score >= self.tau for bs in boxes for b in bs)
        animal = [[b for b in bs if b.label == "animal"] for bs in boxes]
        if tiles is not None:
            tiles = [[b for b in bs if b.label == "animal"] for bs in tiles]
        return animal, person, tiles, cached

    def _vote(self, per_track):
        w = defaultdict(float)
        for lab, conf, st in per_track:
            if st == "ok" and lab not in (None, "EMPTY"):
                w[lab] += 1.0 if conf == "High" else 0.5
        if not w:
            if any(l == "EMPTY" for l, _, s in per_track if s == "ok"):
                return "EMPTY", "High", "ok"
            return "", None, "parse_error"
        lab = max(w, key=lambda k: (w[k], k))
        share = w[lab] / sum(w.values())
        return lab, ("High" if share >= 0.5 and w[lab] >= 1.0 else "Low"), "ok"

    def _crops(self, trk, frames_pil):
        cr, k = self.cfg["crops"], self.cfg["crops"]["top_k"]
        order = sorted(range(trk.hits), key=lambda i: -(trk.scores[i] * trk.boxes[i].area()))[:k]
        out = []
        for i in sorted(order):
            b, im = trk.boxes[i], frames_pil[trk.frames[i]]
            w, h = b.x2 - b.x1, b.y2 - b.y1
            px, py = w * cr["pad_frac"], h * cr["pad_frac"]
            box = (max(0, int(b.x1 - px)), max(0, int(b.y1 - py)),
                   min(im.width, int(b.x2 + px) + 1), min(im.height, int(b.y2 + py) + 1))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            out.append(resize_long_side(im.crop(box), cr["max_side"], allow_upscale=True))
        return out

    # -------------------------------------------------------------- main
    def run_clip(self, frame_paths, variant: str = "I5", clip_id: str | None = None) -> dict:
        assert variant in VARIANTS, variant
        t0 = time.time()
        calls = 0
        frames = [load_rgb(p) for p in frame_paths]
        if variant in USE_CLAHE:
            e = self.cfg["enhance"]
            frames_det = [Image.fromarray(clahe(np.asarray(f), e["clip_limit"], e["tile_grid"])) for f in frames]
        else:
            frames_det = frames
        animal, person, tiles_cached, cached = self._detect([np.asarray(f) for f in frames_det], clip_id)
        strong = [[b for b in bs if b.score >= self.tau] for bs in animal]
        gate, suppressed = "animal", 0
        if not any(strong):
            if variant in USE_TILES:
                tn = self.cfg["detector"].get("tiles", 2)
                tl = tiles_cached if tiles_cached is not None else \
                    [tiled_detect(self.det, f, tn, self.conf_low) for f in frames_det]
                strong = [[b for b in bs if b.score >= self.tau] for bs in tl]
                suppressed = sum(self.conf_low <= b.score < self.tau for bs in tl for b in bs)
                gate = "tile_animal" if any(strong) else "empty"
            else:
                gate = "empty"
        res = {"gate": gate, "has_person": bool(person), "prompt_used": self.prompt_kind,
               "det_cached": cached, "n_tile_suppressed": int(suppressed),
               "boxes": [[b.as_list() for b in bs] for bs in strong], "tracks": []}
        if gate == "empty":
            res.update(label="EMPTY", conf="High", status="ok", count=0, n_vlm_calls=0)
            res["latency_s"] = round(time.time() - t0, 3)
            return res
        count_boxes = max(len(bs) for bs in strong)
        tcfg = self.cfg["tracker"]
        if variant == "I1":
            idx = segment_uniform_indices(len(frames), self.n_frames)
            imgs = [resize_long_side(frames[i], self.long_side) for i in idx]
            raw = self.vlm.generate(imgs, self.prompt)
            calls = 1
            p = parse_output(raw, self.classes)
            res.update(label=p["label"] or "", conf=p["conf"], status=p["status"], count=count_boxes,
                       raw_text=raw)
        else:
            all_tr = track(strong, tcfg["iou_thresh"], tcfg["max_age"], 1)
            tr = [t for t in all_tr if t.hits >= tcfg["min_hits"]]
            if not tr:  # gate fired on a short flicker: keep the single strongest track
                tr = [max(all_tr, key=lambda t: max(t.scores))]
            per, tdump = [], []
            for t in tr:
                crops = self._crops(t, frames_det) or [frames_det[t.frames[0]]]
                raw = self.vlm.generate(crops, self.prompt)
                calls += 1
                p = parse_output(raw, self.classes)
                per.append((p["label"], p["conf"], p["status"]))
                tdump.append({"id": t.id, "frames": t.frames, "label": p["label"], "conf": p["conf"],
                              "boxes": [b.as_list() for b in t.boxes]})
            lab, conf, st = self._vote(per)
            res.update(label=lab, conf=conf, status=st, tracks=tdump,
                       count=len(tr) if variant == "I5" else count_boxes)
        res["n_vlm_calls"] = calls
        res["latency_s"] = round(time.time() - t0, 3)
        return res

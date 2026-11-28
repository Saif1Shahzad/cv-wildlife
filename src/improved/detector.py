"""Detector adapters behind one interface.

MegaDetector via PytorchWildlife (Beery et al. 2019; Hernandez et al. 2024) with an
OWLv2 (Minderer et al. 2023) fallback. All model-specific code is isolated here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str = "animal"

    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def as_list(self):
        return [round(float(v), 2) for v in (self.x1, self.y1, self.x2, self.y2, self.score)] + [self.label]


def _np(img) -> np.ndarray:
    return np.asarray(img.convert("RGB") if hasattr(img, "convert") else img, dtype=np.uint8)


class Detector:
    def detect(self, imgs: list) -> list[list[Box]]:  # pragma: no cover - abstract
        raise NotImplementedError


class DummyDetector(Detector):
    """Test detector: returns boxes injected via `.boxes` (callable(img)->list[Box] or list),
    otherwise finds bright blobs (value >= `thr`) via connected components."""

    def __init__(self, thr: int = 200, min_area: int = 12, boxes=None):
        self.thr, self.min_area, self.boxes = thr, min_area, boxes

    def detect(self, imgs):
        import cv2
        out = []
        for im in imgs:
            if self.boxes is not None:
                out.append(list(self.boxes(im)) if callable(self.boxes) else list(self.boxes))
                continue
            g = _np(im).max(axis=2) if _np(im).ndim == 3 else _np(im)
            n, _, st, _ = cv2.connectedComponentsWithStats((g >= self.thr).astype(np.uint8), connectivity=8)
            bs = []
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a >= self.min_area:
                    reg = g[y:y + h, x:x + w]
                    bs.append(Box(x, y, x + w, y + h, float(min(1.0, reg.mean() / 255.0)) * 0.95))
            out.append(bs)
        return out


class MegaDetectorPW(Detector):
    """PytorchWildlife MegaDetector V6 (class ids: 0 animal, 1 person, 2 vehicle).
    VERIFIED against PytorchWildlife 1.3.1 source: MegaDetectorV6(device, pretrained, version) and
    single_image_detection(ndarray, det_conf_thres) -> {'detections': supervision.Detections}.
    Weights are fetched from zenodo.org on first use. Returns animal AND person boxes (labelled);
    vehicles are dropped. Callers filter on `label`."""

    NAMES = {0: "animal", 1: "person"}

    def __init__(self, device=None, version="MDV6-yolov10-c", min_conf=0.02):
        from PytorchWildlife.models import detection as pw_detection
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:  # noqa: BLE001
                device = "cpu"
        self.model = pw_detection.MegaDetectorV6(device=device, pretrained=True, version=version)
        self.min_conf = min_conf

    def detect(self, imgs):
        out = []
        for im in imgs:
            det = self.model.single_image_detection(_np(im), det_conf_thres=self.min_conf)["detections"]
            bs = []
            for (x1, y1, x2, y2), c, k in zip(det.xyxy, det.confidence, det.class_id):
                if int(k) in self.NAMES:
                    bs.append(Box(x1, y1, x2, y2, float(c), self.NAMES[int(k)]))
            out.append(bs)
        return out


class OWLv2Detector(Detector):
    """HF OWLv2 with the text query "an animal". VERIFY post-processing API for your
    transformers version (OWLv2 pads images to a square, so target size = max(h, w))."""

    def __init__(self, model_id="google/owlv2-base-patch16-ensemble", device=None, min_conf=0.05):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.min_conf = min_conf

    def detect(self, imgs):
        import torch
        from PIL import Image
        out = []
        for im in imgs:
            pil = Image.fromarray(_np(im))
            w, h = pil.size
            inp = self.processor(text=[["an animal"]], images=pil, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                o = self.model(**inp)
            S = max(w, h)
            fn = getattr(self.processor, "post_process_grounded_object_detection",
                         None) or self.processor.post_process_object_detection
            try:
                res = fn(o, threshold=self.min_conf, target_sizes=torch.tensor([[S, S]]))[0]
            except TypeError:
                res = fn(o, target_sizes=torch.tensor([[S, S]]), threshold=self.min_conf)[0]
            bs = [Box(*[float(v) for v in b.tolist()], float(s)) for b, s in zip(res["boxes"], res["scores"])]
            out.append([b for b in bs if b.x1 < w and b.y1 < h])
        return out


def load_detector(cfg: dict, mock: bool = False) -> Detector:
    if mock:
        return DummyDetector()
    d = cfg["detector"]
    if d.get("backend", "megadetector") == "megadetector":
        try:
            return MegaDetectorPW()
        except Exception as e:  # noqa: BLE001
            log.warning("MegaDetector unavailable (%s: %s) -> falling back to OWLv2", type(e).__name__, e)
            print(f"[detector] MegaDetector failed ({type(e).__name__}: {e}); using OWLv2 fallback")
    return OWLv2Detector(d.get("owlv2_id", "google/owlv2-base-patch16-ensemble"))


# ------------------------------------------------------------------ tiling
def nms(boxes: list[Box], iou_thr: float = 0.5) -> list[Box]:
    from src.improved.tracker import iou_xyxy
    keep = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(iou_xyxy(b, k) < iou_thr for k in keep):
            keep.append(b)
    return keep


def tiled_detect(det: Detector, img, tiles: int = 2, conf_low: float | None = None,
                 overlap: float = 0.2) -> list[Box]:
    """tiles x tiles overlapping crops, detect on each, shift back, NMS-merge."""
    a = _np(img)
    H, W = a.shape[:2]
    tw, th = int(W / tiles * (1 + overlap)), int(H / tiles * (1 + overlap))
    xs = np.linspace(0, W - tw, tiles).astype(int) if tiles > 1 else [0]
    ys = np.linspace(0, H - th, tiles).astype(int) if tiles > 1 else [0]
    crops, offs = [], []
    for y in ys:
        for x in xs:
            crops.append(a[y:y + th, x:x + tw]); offs.append((x, y))
    allb = []
    for bs, (ox, oy) in zip(det.detect(crops), offs):
        allb += [Box(b.x1 + ox, b.y1 + oy, b.x2 + ox, b.y2 + oy, b.score, b.label) for b in bs]
    if conf_low is not None:
        allb = [b for b in allb if b.score >= conf_low]
    return nms(allb)

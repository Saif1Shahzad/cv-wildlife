"""One VLM wrapper shared by baseline and improved (model-specific code lives only here)."""
from __future__ import annotations

import re

import numpy as np


class VLM:
    def generate(self, images: list, prompt: str) -> str:  # pragma: no cover - abstract
        raise NotImplementedError


def _is_blank(img) -> bool:
    """'Near-black / no bright content': 99.9th percentile intensity below 150."""
    a = np.asarray(img.convert("L") if hasattr(img, "convert") else img)
    return float(np.percentile(a, 99.9)) < 150


class MockVLM(VLM):
    """Deterministic stand-in. Blank images -> 'EMPTY|High'; otherwise picks a label from
    the prompt's 'Allowed labels:' line (hash of pixel content), else 'Mock Class|Low'."""

    def generate(self, images, prompt):
        if all(_is_blank(i) for i in images):
            return "EMPTY|High"
        m = re.search(r"Allowed labels:\s*(.+)", prompt)
        if not m:
            return "Mock Class|Low"
        labels = [s.strip() for s in m.group(1).split(",") if s.strip()]
        h = int(sum(int(np.asarray(i).sum()) for i in images)) % len(labels)
        return f"{labels[h]}|{'High' if h % 2 == 0 else 'Low'}"


class QwenVL(VLM):
    """Qwen2.5-VL multi-image chat wrapper.

    VERIFY against the installed transformers version (class name / dtype kwarg / 4-bit).
    """

    def __init__(self, model_id, load_4bit=False, max_new_tokens=12, do_sample=False,
                 min_pixels=None, max_pixels=None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kw = {}
        if min_pixels:
            kw["min_pixels"] = int(min_pixels)
        if max_pixels:
            kw["max_pixels"] = int(max_pixels)
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        mkw = {"device_map": "auto"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            mkw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            mkw["torch_dtype"] = torch.bfloat16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **mkw).eval()
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample

    def generate(self, images, prompt):
        import torch
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=list(images), return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=self.do_sample)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()


def load_vlm(cfg: dict, dev: bool = False, mock: bool = False) -> VLM:
    if mock:
        return MockVLM()
    v = cfg["vlm"]
    if v.get("backend", "qwen2_5_vl") != "qwen2_5_vl":
        raise ValueError(f"unsupported backend {v.get('backend')}")
    return QwenVL(
        model_id=v["dev_model_id"] if dev else v["model_id"],
        load_4bit=bool(v.get("load_4bit")) and not dev,
        max_new_tokens=v.get("max_new_tokens", 12),
        do_sample=v.get("do_sample", False),
        min_pixels=v.get("min_pixels"), max_pixels=v.get("max_pixels"))

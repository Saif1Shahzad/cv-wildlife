"""Environment + network probe. Safe on CPU (prints WARNs instead of crashing)."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import shutil
import subprocess
import sys

PKGS = ["torch", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "opencv-python-headless",
        "pillow", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "pyyaml", "pycocotools",
        "huggingface_hub", "requests", "gcsfs", "PytorchWildlife", "marimo", "pytest"]


def probe(name, fn):
    try:
        r = fn()
        return ("PASS", str(r) if r else "")
    except Exception as e:  # noqa: BLE001
        return ("WARN", f"{type(e).__name__}: {str(e)[:120]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-network", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    rows, vram = [], None
    rows.append(("python", "PASS", sys.version.split()[0]))
    try:
        import torch
        cuda = torch.cuda.is_available()
        info = torch.__version__ + f" cuda={cuda}"
        if cuda:
            p = torch.cuda.get_device_properties(0)
            vram = p.total_memory / 1e9
            info += f" {p.name} {vram:.0f}GB"
        rows.append(("torch/GPU", "PASS" if cuda else "WARN", info))
    except Exception as e:  # noqa: BLE001
        rows.append(("torch/GPU", "WARN", f"torch not importable: {e}"))
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        rows.append(("nvidia-smi", "PASS", out))
    else:
        rows.append(("nvidia-smi", "WARN", "not found"))
    for p in PKGS:
        try:
            rows.append((f"pkg:{p}", "PASS", md.version(p)))
        except md.PackageNotFoundError:
            rows.append((f"pkg:{p}", "WARN", "not installed"))
    du = shutil.disk_usage(os.environ.get("DATA_ROOT", "."))
    rows.append(("free disk", "PASS" if du.free > 20e9 else "WARN", f"{du.free / 1e9:.0f} GB"))
    rows.append(("HF_TOKEN", "PASS" if os.environ.get("HF_TOKEN") else "WARN", "set" if os.environ.get("HF_TOKEN") else "not set"))
    if not args.skip_network:
        import requests
        s, m = probe("hf", lambda: requests.head("https://huggingface.co", timeout=10, allow_redirects=True).status_code)
        rows.append(("HF Hub reachable", s, m))
        s, m = probe("gcs", lambda: requests.get("https://storage.googleapis.com/storage/v1/b/cxl-public-camera-trap/o",
                                                 params={"maxResults": 1}, timeout=15).status_code)
        rows.append(("GCS bucket (cxl-public-camera-trap)", s, m))
        s, m = probe("zenodo", lambda: requests.head("https://zenodo.org", timeout=10, allow_redirects=True).status_code)
        rows.append(("detector weights host (zenodo.org)", s, m))

        def det():
            import numpy as np
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from src.improved.detector import load_detector
            d = load_detector({"detector": {"backend": "megadetector", "fallback": "owlv2",
                                            "owlv2_id": "google/owlv2-base-patch16-ensemble"}})
            d.detect([np.zeros((64, 64, 3), np.uint8)])
            return type(d).__name__
        rows.append(("detector loads", *probe("det", det)))
    print(f"{'check':40s} {'status':6s} detail")
    for n, s, d in rows:
        print(f"{n:40s} {s:6s} {d}")
    if vram is None:
        rec = "no CUDA GPU -> use --mock for dev; real runs need a GPU notebook"
    elif vram >= 40:
        rec = "Qwen2.5-VL-7B bf16 (set load_4bit: false)"
    elif vram >= 16:
        rec = "Qwen2.5-VL-7B 4-bit (load_4bit: true)"
    else:
        rec = "Qwen2.5-VL-3B (set model_id to the 3B id; document the deviation)"
    print("\nrecommended VLM:", rec)


if __name__ == "__main__":
    main()

"""Run the Real-Wild-VLM-style baseline (Deng et al., CVPRW 2026) on a clip set.

  python -m src.baseline.run_baseline --prompt base --set dev --dev-model --limit 20
Output: results/baseline_<prompt>_<set>.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import time

import yaml

from src.baseline.parse import parse_output
from src.baseline.prompts import build_prompt
from src.baseline.sampling import load_clip_frames
from src.common.config import load_config, load_data_config, results_dir, resolve_path
from src.common.io import approved_empties, clip_dir, load_manifest, load_species, read_jsonl, run_resumable, select_clips
from src.common.seed import set_seed
from src.common.vlm import load_vlm


def load_cues(path="configs/morphology_cues.yaml"):
    p = resolve_path(path)
    return (yaml.safe_load(p.read_text()) or {}).get("pairs", []) if p.exists() else []


def make_fn(vlm, prompt_text, n_frames, long_side, kind, classes):
    def fn(row):
        t0 = time.time()
        frames = load_clip_frames(clip_dir(row["clip_id"]), n_frames, long_side)
        raw = vlm.generate(frames, prompt_text)
        dt = time.time() - t0
        return {"prompt": kind, "raw_text": raw, **parse_output(raw, classes), "latency_s": round(dt, 3)}
    return fn



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--prompt", choices=["base", "p1", "p2"], required=True)
    ap.add_argument("--set", dest="set_name", choices=["dev", "eval_all", "A", "B", "C"], required=True)
    ap.add_argument("--dev-model", action="store_true", help="use the small dev VLM")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="= --mock + smoke data config")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    mock = args.mock or args.smoke
    cfg = load_config(args.config)
    set_seed(load_data_config(args.data_config, args.smoke)["seed"])
    classes = load_species()
    cues = load_cues() if args.prompt == "p2" else None
    n = cfg["sampling"]["n_frames"]
    prompt_text = build_prompt(args.prompt, classes, cues, n_frames=n)

    man = load_manifest()
    appr = approved_empties()
    clips = select_clips(man, args.set_name, appr)
    if not appr and (man["set"] == "B_empty").any():
        print("[warn] no approved empties (empties_approved.txt missing): empties are excluded.")
    if args.limit:
        clips = clips.head(args.limit)
    rows = [r.to_dict() for _, r in clips.iterrows()]
    vlm = load_vlm(cfg, dev=args.dev_model, mock=mock)
    out = results_dir() / f"baseline_{args.prompt}_{args.set_name}.jsonl"
    stats = run_resumable(rows, make_fn(vlm, prompt_text, n, cfg["sampling"]["resize_long_side"], args.prompt, classes),
                          out, desc=f"baseline {args.prompt}/{args.set_name}")
    recs = [r for r in read_jsonl(out) if "error" not in r]
    pe = sum(r.get("status") != "ok" for r in recs) / max(1, len(recs))
    lat = sum(r.get("latency_s", 0) for r in recs) / max(1, len(recs))
    print(f"{stats}  parse/label-error rate={pe:.1%}  mean latency={lat:.2f}s/call  -> {out}")
    return out


if __name__ == "__main__":
    main()

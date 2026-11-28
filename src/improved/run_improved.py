"""Run an ablation variant (I1..I5) of the improved pipeline, or render the demo cache.

  python -m src.improved.run_improved --variant I5 --set eval_all
  python -m src.improved.run_improved --render-demo
"""
from __future__ import annotations

import argparse
import json

from PIL import Image, ImageDraw

from src.baseline.run_baseline import load_cues
from src.common.config import load_config, results_dir
from src.common.images import load_rgb
from src.common.io import (approved_empties, clip_frame_paths, latest_records, load_gt, load_manifest,
                           load_species, run_resumable, select_clips)
from src.common.seed import set_seed
from src.common.vlm import load_vlm
from src.improved.cache_detections import load_cache
from src.improved.detector import load_detector
from src.improved.pipeline import CACHE_KEY, VARIANTS, WildlifePipeline


def _is_right(rec, g):
    if rec is None:
        return None
    if g["is_empty"]:
        return rec.get("label") == "EMPTY"
    return rec.get("label") in g["species"]


def render_demo(variant: str = "I5", n_fixed: int = 5, n_still_wrong: int = 3):
    """Rule-based demo selection (first-N in manifest order, no hand-picking):
    first 5 clips where baseline p1 is wrong and the improved system is right, and
    first 3 where the improved system is still wrong."""
    R = results_dir()
    man, gt = load_manifest(), load_gt()
    p1 = latest_records(R / "baseline_p1_eval_all.jsonl")
    imp = latest_records(R / f"improved_{variant}_eval_all.jsonl")
    base = latest_records(R / "baseline_base_eval_all.jsonl")
    p2 = latest_records(R / "baseline_p2_eval_all.jsonl")
    fixed, wrong = [], []
    for cid in man["clip_id"]:
        if cid not in imp or cid not in p1:
            continue
        ok_i, ok_b = _is_right(imp[cid], gt[cid]), _is_right(p1[cid], gt[cid])
        if ok_i and not ok_b and len(fixed) < n_fixed:
            fixed.append(cid)
        if not ok_i and len(wrong) < n_still_wrong:
            wrong.append(cid)
    out = R / "demo_cache"
    out.mkdir(exist_ok=True)
    index = []
    for cat, ids in (("baseline_p1_wrong_improved_right", fixed), ("improved_still_wrong", wrong)):
        for cid in ids:
            paths = clip_frame_paths(cid)
            pick = [paths[round(i * (len(paths) - 1) / 5)] for i in range(6)] if len(paths) > 1 else paths
            idxs = [paths.index(p) for p in pick]
            thumbs = []
            for p, fi in zip(pick, idxs):
                im = load_rgb(p)
                d = ImageDraw.Draw(im)
                boxes = imp[cid].get("boxes") or []
                for b in (boxes[fi] if fi < len(boxes) else []):
                    d.rectangle(b[:4], outline=(255, 64, 64), width=3)
                im.thumbnail((256, 256))
                thumbs.append(im)
            sheet = Image.new("RGB", (sum(t.width for t in thumbs), max(t.height for t in thumbs)))
            x = 0
            for t in thumbs:
                sheet.paste(t, (x, 0)); x += t.width
            sheet.save(out / f"{cid}.jpg", quality=88)
            index.append({"clip_id": cid, "category": cat, "gt": gt[cid]["species"] or ["EMPTY"],
                          "gt_count": gt[cid]["n_masklets"], "overlay": f"{cid}.jpg",
                          "baseline": {k: (v.get(cid) or {}).get("raw_text") for k, v in
                                       (("base", base), ("p1", p1), ("p2", p2))},
                          "improved": {k: imp[cid].get(k) for k in
                                       ("label", "conf", "count", "gate", "latency_s", "n_vlm_calls")}})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"demo cache: {len(index)} clips -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/improved.yaml")
    ap.add_argument("--baseline-config", default="configs/baseline.yaml")
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--set", dest="set_name", choices=["dev", "eval_all", "A", "B", "C"], default="eval_all")
    ap.add_argument("--dev-model", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-p1-fallback", action="store_true",
                    help="use prompt p1 when morphology cues are empty (otherwise real runs refuse)")
    ap.add_argument("--render-demo", action="store_true")
    ap.add_argument("--demo-variant", default="I5")
    args = ap.parse_args(argv)
    if args.render_demo:
        return render_demo(args.demo_variant)
    if not args.variant:
        ap.error("--variant is required (or use --render-demo)")
    mock = args.mock or args.smoke
    cfg, bcfg = load_config(args.config), load_config(args.baseline_config)
    tau = cfg["detector"].get("conf_tau")
    if tau is None:
        if not mock:
            raise SystemExit("conf_tau is null: run `python -m src.improved.cache_detections tune_tau` first")
        tau = 0.5
        print("[warn] conf_tau unset; mock run uses 0.5")
    cues = load_cues()
    if not cues and not (mock or args.allow_p1_fallback):
        raise SystemExit("morphology cues empty -> fill configs/morphology_cues.yaml "
                         "(or pass --allow-p1-fallback and say so in the report)")
    set_seed(1337)
    classes = load_species()
    enh, tiles = CACHE_KEY[args.variant]
    cache = load_cache(enh, tiles)
    print(f"detection cache det_cache_{enh}_{tiles}: {len(cache)} clips")
    pipe = WildlifePipeline(cfg, load_vlm(bcfg, dev=args.dev_model, mock=mock), load_detector(cfg, mock),
                            classes, cues or None, n_frames=bcfg["sampling"]["n_frames"],
                            long_side=bcfg["sampling"]["resize_long_side"], tau=tau, det_cache=cache)
    clips = select_clips(load_manifest(), args.set_name, approved_empties())
    if args.limit:
        clips = clips.head(args.limit)
    out = results_dir() / f"improved_{args.variant}_{args.set_name}.jsonl"
    stats = run_resumable([r.to_dict() for _, r in clips.iterrows()],
                          lambda r: {"variant": args.variant,
                                     **pipe.run_clip(clip_frame_paths(r["clip_id"]), args.variant, r["clip_id"])},
                          out, desc=f"improved {args.variant}/{args.set_name}")
    print(stats, "->", out)
    return out


if __name__ == "__main__":
    main()


_LIVE = {}


def live_demo(frame_paths, dev_model: bool = True, mock: bool = False, variant: str = "I5"):
    """Used by notebooks/06_demo_app.py (Live GPU mode). Loads models once; raises if unavailable
    so the caller can fall back to cached mode. Returns baseline raw outputs + improved result."""
    from src.baseline.prompts import build_prompt
    from src.baseline.sampling import load_clip_frames
    from src.common.config import REPO_ROOT
    if "pipe" not in _LIVE:
        cfg, bcfg = load_config(REPO_ROOT / "configs/improved.yaml"), load_config(REPO_ROOT / "configs/baseline.yaml")
        tau = cfg["detector"].get("conf_tau") or (0.5 if mock else None)
        if tau is None:
            raise RuntimeError("conf_tau not tuned yet (run tune_tau)")
        vlm = load_vlm(bcfg, dev=dev_model, mock=mock)
        cues = load_cues()
        classes = load_species()
        _LIVE.update(vlm=vlm, bcfg=bcfg, classes=classes, cues=cues,
                     pipe=WildlifePipeline(cfg, vlm, load_detector(cfg, mock), classes, cues or None,
                                           bcfg["sampling"]["n_frames"], bcfg["sampling"]["resize_long_side"], tau))
    L = _LIVE
    n, ls = L["bcfg"]["sampling"]["n_frames"], L["bcfg"]["sampling"]["resize_long_side"]
    # baseline frames come from a temp dir of the provided paths
    import tempfile, shutil
    from pathlib import Path
    with tempfile.TemporaryDirectory() as t:
        for i, p in enumerate(frame_paths):
            shutil.copy(p, Path(t) / f"{i:04d}.jpg")
        frames = load_clip_frames(t, n, ls)
    base = {}
    for k in ("base", "p1", "p2"):
        if k == "p2" and not L["cues"]:
            base[k] = "(p2 unavailable: morphology cues empty)"
            continue
        base[k] = L["vlm"].generate(frames, build_prompt(k, L["classes"], L["cues"], n_frames=n))
    return {"baseline": base, "improved": L["pipe"].run_clip(list(frame_paths), variant)}

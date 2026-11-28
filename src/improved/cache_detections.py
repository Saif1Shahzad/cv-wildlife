"""Cache detector outputs per clip (so ablations never re-run detection) and tune tau on DEV.

  python -m src.improved.cache_detections --set all --enh clahe --tiles 0
  python -m src.improved.cache_detections --set all --enh clahe --tiles 1     # + tile boxes
  python -m src.improved.cache_detections tune_tau                            # DEV only
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common.config import load_config, results_dir, write_yaml_scalar, resolve_path
from src.common.io import (approved_empties, clip_frame_paths, latest_records, load_gt, load_manifest,
                           run_resumable, select_clips)
from src.common.images import load_rgb
from src.improved.detector import load_detector, tiled_detect
from src.improved.enhance import clahe


def cache_path(enh: str, tiles: int):
    return results_dir() / f"det_cache_{enh}_{tiles}.jsonl"


def load_cache(enh: str, tiles: int) -> dict:
    return latest_records(cache_path(enh, tiles))


def clip_score(rec) -> float:
    """clip-level evidence = max animal-box score over all frames."""
    s = [b[4] for f in rec["frames"] for b in f["boxes"] if len(b) < 6 or b[5] == "animal"]
    return max(s) if s else 0.0


def do_cache(args, cfg):
    det = load_detector(cfg, mock=args.mock or args.smoke)
    man = load_manifest()
    if args.set_name == "all":
        rows = man
    else:
        rows = select_clips(man, args.set_name, approved_empties())
    if args.limit:
        rows = rows.head(args.limit)
    e = cfg["enhance"]
    tn = cfg["detector"].get("tiles", 2)

    def fn(row):
        frames = [load_rgb(p) for p in clip_frame_paths(row["clip_id"])]
        if args.enh == "clahe":
            frames = [__import__("PIL.Image", fromlist=["Image"]).fromarray(
                clahe(np.asarray(f), e["clip_limit"], e["tile_grid"])) for f in frames]
        arrs = [np.asarray(f) for f in frames]
        out = []
        for f, bs in zip(frames, det.detect(arrs)):
            d = {"boxes": [b.as_list() for b in bs]}
            if args.tiles:
                d["tile_boxes"] = [b.as_list() for b in tiled_detect(det, f, tn, cfg["detector"].get("conf_low") or 0.02)]
            out.append(d)
        return {"enh": args.enh, "tiles": args.tiles, "frames": out}

    path = cache_path(args.enh, args.tiles)
    stats = run_resumable([r.to_dict() for _, r in rows.iterrows()], fn, path, desc=f"det cache {args.enh}/{args.tiles}")
    print(stats, "->", path)


def tune_tau(args, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man, gt = load_manifest(), load_gt()
    dev = select_clips(man, "dev", approved_empties())
    cache = load_cache(args.enh, args.tiles)
    ids = [c for c in dev["clip_id"] if c in cache]
    if not ids:
        raise SystemExit(f"No cached DEV detections in {cache_path(args.enh, args.tiles)}; run the cache step first.")
    scores = np.array([clip_score(cache[c]) for c in ids])
    is_empty = np.array([gt[c]["is_empty"] for c in ids])
    if is_empty.all() or (~is_empty).all():
        raise SystemExit("tune_tau needs both approved DEV empties and DEV animal clips.")
    taus = np.round(np.arange(0.05, 0.9001, 0.05), 2)
    P, R, F = [], [], []
    for t in taus:
        pe = scores < t                                   # predicted empty
        tp, fp, fn_ = (pe & is_empty).sum(), (pe & ~is_empty).sum(), (~pe & is_empty).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn_) if tp + fn_ else 0.0
        P.append(p); R.append(r); F.append(2 * p * r / (p + r) if p + r else 0.0)
    best = float(taus[int(np.argmax(F))])                  # ties -> smallest tau (favours animal recall)
    plt.figure(figsize=(5, 3.2))
    plt.plot(taus, P, label="precision (empty)"); plt.plot(taus, R, label="recall (empty)")
    plt.plot(taus, F, label="F1"); plt.axvline(best, ls="--", c="gray")
    plt.xlabel("conf_tau"); plt.legend(); plt.title(f"DEV tau sweep (n={len(ids)})"); plt.tight_layout()
    fig = results_dir() / "figures" / "tau_sweep.png"
    plt.savefig(fig, dpi=150); plt.close()
    target = args.out_config or args.config
    write_yaml_scalar(target, "conf_tau", best)
    write_yaml_scalar(target, "conf_low", round(best / 2, 4))
    print(f"best conf_tau={best} (F1={max(F):.3f}) written to {resolve_path(target)}; curve -> {fig}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", nargs="?", default="cache", choices=["cache", "tune_tau"])
    ap.add_argument("--config", default="configs/improved.yaml")
    ap.add_argument("--out-config", default=None)
    ap.add_argument("--set", dest="set_name", default="all", choices=["all", "dev", "eval_all"])
    ap.add_argument("--enh", choices=["none", "clahe"], default="none")
    ap.add_argument("--tiles", type=int, choices=[0, 1], default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    (do_cache if args.command == "cache" else tune_tau)(args, cfg)


if __name__ == "__main__":
    main()

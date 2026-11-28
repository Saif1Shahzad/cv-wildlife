"""Report figures from raw logs: per-subset bars, ablation ladder, count scatter, before/after grids."""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.common.config import load_data_config, results_dir  # noqa: E402
from src.common.images import load_rgb  # noqa: E402
from src.common.io import clip_frame_paths  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.subsets import breakdown, slice_df  # noqa: E402


def bar_subsets(S, path, ref="p1"):
    names = [n for n in (ref, "I1", "I5") if n in S] or list(S)[:3]
    if not names:
        return
    bds = {n: breakdown(S[n], {"overall_acc": M.overall_acc}).set_index("subset")["overall_acc"] for n in names}
    df = pd.DataFrame(bds)
    ax = df.plot.bar(figsize=(9, 3.5), ylim=(0, 1.0))
    ax.set_ylabel("overall accuracy"); ax.set_title("Baseline vs improved by subset")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def ablation(S, path):
    order = [n for n in ["base", "p1", "p2", "I1", "I2", "I3", "I4", "I5"] if n in S]
    if not order:
        return
    vals = [M.overall_acc(S[n][S[n]["set"].isin(["A_animal", "B_empty"])]) for n in order]
    plt.figure(figsize=(6, 3.2))
    plt.bar(order, vals); plt.ylim(0, 1); plt.ylabel("overall acc (A ∪ B)"); plt.title("Ablation ladder")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def count_scatter(S, path):
    v = "I5" if "I5" in S else next((n for n in S if n.startswith("I")), None)
    if not v:
        return
    A = slice_df(S[v], "all")
    A = A[A["pred_count"].notna()]
    if A.empty:
        return
    rng = np.random.default_rng(0)
    plt.figure(figsize=(3.6, 3.6))
    plt.scatter(A["gt_count"] + rng.normal(0, 0.05, len(A)), A["pred_count"].astype(float) + rng.normal(0, 0.05, len(A)), s=12)
    m = max(A["gt_count"].max(), A["pred_count"].astype(float).max(), 1)
    plt.plot([0, m], [0, m], "k--", lw=0.8); plt.xlabel("GT count"); plt.ylabel(f"{v} predicted count")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def before_after(S, seed, n, path, ref="p1", imp="I5"):
    """Seeded random clips where the baseline is wrong and the improved system is right."""
    if ref not in S or imp not in S:
        return
    a, b = S[ref].set_index("clip_id"), S[imp].set_index("clip_id")
    common = a.index.intersection(b.index)
    ok_a, ok_b = M.row_correct(a.loc[common]), M.row_correct(b.loc[common])
    ids = list(common[(~ok_a) & ok_b])
    if not ids:
        return
    pick = list(np.random.default_rng(seed).permutation(ids)[:n])
    tiles = []
    for cid in pick:
        fr = clip_frame_paths(cid)
        im = load_rgb(fr[len(fr) // 2]); im.thumbnail((220, 220))
        c = Image.new("RGB", (220, 250), (15, 15, 15)); c.paste(im, (0, 0))
        d = ImageDraw.Draw(c)
        d.text((2, 222), f"{ref}: {a.loc[cid, 'pred_label']}"[:34], fill=(255, 120, 120))
        d.text((2, 236), f"{imp}: {b.loc[cid, 'pred_label']}"[:34], fill=(120, 255, 120))
        tiles.append(c)
    cols = min(4, len(tiles))
    sheet = Image.new("RGB", (cols * 220, -(-len(tiles) // cols) * 250))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 220, (i // cols) * 250))
    sheet.save(path, quality=88)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", dest="set_name", default="eval_all")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    R = results_dir()
    seed = load_data_config(args.data_config, args.smoke)["seed"]
    S = M.load_systems(R, M.discover_systems(R, args.set_name), args.set_name)
    F = R / "figures"
    bar_subsets(S, F / "baseline_vs_improved_subsets.png")
    ablation(S, F / "ablation_ladder.png")
    count_scatter(S, F / "count_scatter.png")
    before_after(S, seed, 8, F / "before_after_examples.jpg")
    print("figures ->", F, sorted(p.name for p in F.glob("*")))


if __name__ == "__main__":
    main()

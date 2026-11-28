"""Baseline failure analysis: paper-metric tables, non-empty bias, subset breakdown,
confusion heatmap, accuracy vs size quartile, and SEED-SAMPLED failure grids (no hand-picking).

  python -m src.eval.failure_analysis --systems base p1 p2
"""
from __future__ import annotations

import argparse
from collections import Counter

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

FAILURE_TYPES = ["false_positive_on_empty", "missed_animal", "wrong_species_night", "wrong_species_small", "degraded"]


def failure_mask(df: pd.DataFrame, ftype: str) -> pd.Series:
    pe = M._pred_empty(df)
    wrong_sp = (~df["is_empty_gt"]) & (~pe) & (~M._correct(df))
    if ftype == "false_positive_on_empty":
        return df["is_empty_gt"] & ~pe
    if ftype == "missed_animal":
        return (~df["is_empty_gt"]) & pe & (df["set"] == "A_animal")
    if ftype == "wrong_species_night":
        return wrong_sp & df["night"].astype(bool) & (df["set"] == "A_animal")
    if ftype == "wrong_species_small":
        return wrong_sp & df["small"].astype(bool) & (df["set"] == "A_animal")
    if ftype == "degraded":
        return (df["set"] == "C_stress") & ~M.row_correct(df)
    raise ValueError(ftype)


def failure_grid(df, ftype, n, seed, path):
    sub = df[failure_mask(df, ftype)]
    if sub.empty:
        return 0
    sub = sub.sample(min(n, len(sub)), random_state=seed)          # seeded random sample
    tiles = []
    for _, r in sub.iterrows():
        fr = clip_frame_paths(r["clip_id"])
        im = load_rgb(fr[len(fr) // 2]).copy()
        im.thumbnail((240, 240))
        canvas = Image.new("RGB", (240, 240 + 30), (15, 15, 15))
        canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((2, 242), f"GT: {','.join(r['gt_species']) or 'EMPTY'}"[:38], fill=(120, 255, 120))
        d.text((2, 256), f"Pred: {r['pred_label']}"[:38], fill=(255, 120, 120))
        tiles.append(canvas)
    cols = min(4, len(tiles))
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * 240, rows * 270))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 240, (i // cols) * 270))
    sheet.save(path, quality=88)
    return len(tiles)


def confusion_heatmap(df, path, topk=20):
    a = df[(~df["is_empty_gt"]) & (~M._pred_empty(df)) & (df["status"] == "ok") & (df["gt_species"].map(len) == 1)]
    if a.empty:
        return
    true = a["gt_species"].map(lambda g: g[0])
    classes = [c for c, _ in Counter(true).most_common(topk)]
    mat = pd.crosstab(true, a["pred_label"]).reindex(index=classes, columns=sorted(set(a["pred_label"]) | set(classes)), fill_value=0)
    fig, ax = plt.subplots(figsize=(max(5, 0.4 * mat.shape[1]), max(4, 0.35 * mat.shape[0])))
    ax.imshow(mat.values, cmap="Blues")
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(mat.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def acc_by_size_quartile(df):
    a = slice_df(df, "all")
    a = a[a["mean_size"].notna()]
    if len(a) < 4:
        return pd.DataFrame(columns=["size_quartile", "n", "acc_non_empty", "overall_acc"])
    q = pd.qcut(a["mean_size"], 4, labels=False, duplicates="drop")
    return pd.DataFrame([{"size_quartile": f"Q{int(k) + 1}", "n": len(g), "acc_non_empty": M.acc_non_empty(g),
                          "overall_acc": M.overall_acc(g)} for k, g in a.groupby(q)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--systems", nargs="+", default=["base", "p1", "p2"])
    ap.add_argument("--set", dest="set_name", default="eval_all")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    R = results_dir()
    seed = load_data_config(args.data_config, args.smoke)["seed"]
    n_ex = 2 if args.smoke else args.n_examples
    systems = M.load_systems(R, args.systems, args.set_name)
    if not systems:
        raise SystemExit("no results found for " + ",".join(args.systems))
    T, Fg = R / "tables", R / "figures"
    paper, bysub, bias, size_rows = [], [], [], []
    for name, df in systems.items():
        A = slice_df(df, "all")
        paper.append({"system": name, "n": len(A), **{k: f(A) for k, f in M.PAPER_METRICS.items()},
                      "overall_acc": M.overall_acc(A), "parse_error_rate": M.parse_error_rate(df)})
        bd = breakdown(df, {"acc_non_empty": M.acc_non_empty, "overall_acc": M.overall_acc,
                            "empty_rate": M.empty_rate, "fp_rate_on_empties": M.fp_rate_on_empties})
        bysub.append(bd.assign(system=name))
        E = slice_df(df, "empties")
        bias.append({"system": name, "empty_rate_on_animals": M.empty_rate(A) if len(A) else np.nan,
                     "n_empty_clips": len(E), "fp_rate_on_empties": M.fp_rate_on_empties(E) if len(E) else np.nan})
        size_rows.append(acc_by_size_quartile(df).assign(system=name))
        confusion_heatmap(df, Fg / f"failure_confusion_{name}.png")
        for ft in FAILURE_TYPES:
            k = failure_grid(df, ft, n_ex, seed, Fg / f"failure_{name}_{ft}.jpg")
            print(f"[{name}] {ft}: {int(failure_mask(df, ft).sum())} failures, sampled {k}")
    pd.DataFrame(paper).to_csv(T / "failure_paper_metrics.csv", index=False)
    pd.concat(bysub).to_csv(T / "failure_subset_breakdown.csv", index=False)
    pd.DataFrame(bias).to_csv(T / "failure_empty_bias.csv", index=False)
    pd.concat(size_rows).to_csv(T / "failure_acc_by_size_quartile.csv", index=False)
    print(pd.DataFrame(paper).round(3).to_string(index=False))
    print("tables ->", T, " figures ->", Fg)


if __name__ == "__main__":
    main()

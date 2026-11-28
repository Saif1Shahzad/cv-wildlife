"""Regenerate every report table from the raw results/*.jsonl logs (csv + markdown + LaTeX).

  python -m src.eval.make_tables
Tables: baseline_main, subsets, empties, stress, ablation, counting, latency.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.common.config import results_dir
from src.eval import metrics as M
from src.eval.counting import count_metrics
from src.eval.subsets import breakdown, slice_df


def to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)\n"
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(f(v) for v in r) + " |\n" for r in df.itertuples(index=False))


def to_latex(df: pd.DataFrame) -> str:
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else esc(v)
    body = "".join(" & ".join(f(v) for v in r) + r" \\" + "\n" for r in df.itertuples(index=False))
    return ("\\begin{tabular}{" + "l" * len(df.columns) + "}\n\\hline\n" + " & ".join(esc(c) for c in df.columns)
            + " \\\\\n\\hline\n" + body + "\\hline\n\\end{tabular}\n")


def save(df, name, T):
    df.to_csv(T / f"{name}.csv", index=False)
    (T / f"{name}.md").write_text(to_markdown(df))
    (T / f"{name}.tex").write_text(to_latex(df))
    print(f"table {name}: {len(df)} rows")


def ci_str(fn, df, n=500):
    lo, hi = M.bootstrap_ci(fn, df, n=n, seed=0)
    return f"[{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", dest="set_name", default="eval_all")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    R = results_dir()
    T = R / "tables"
    names = M.discover_systems(R, args.set_name)
    S = M.load_systems(R, names, args.set_name)
    base = {k: v for k, v in S.items() if k in ("base", "p1", "p2")}
    imp = {k: v for k, v in S.items() if k.startswith("I")}

    rows = []
    for k, df in base.items():
        A = slice_df(df, "all")
        rows.append({"system": k, "n": len(A), **{m: f(A) for m, f in M.PAPER_METRICS.items()},
                     "overall_acc": M.overall_acc(A), "overall_acc_ci95": ci_str(M.overall_acc, A, args.boot)})
    save(pd.DataFrame(rows, columns=["system", "n", *M.PAPER_METRICS, "overall_acc", "overall_acc_ci95"]), "baseline_main", T)

    rows = []
    for k, df in S.items():
        bd = breakdown(df, {"acc_non_empty": M.acc_non_empty, "overall_acc": M.overall_acc})
        rows += bd.assign(system=k).to_dict("records")
    save(pd.DataFrame(rows, columns=["system", "subset", "n", "acc_non_empty", "overall_acc"]), "subsets", T)

    rows = []
    for k, df in S.items():
        AB = df[df["set"].isin(["A_animal", "B_empty"])]
        E = slice_df(df, "empties")
        prf = M.empty_prf(AB)
        no_inp = AB[~((AB["set"] == "B_empty") & (AB["empty_kind"] == "inpainted"))]
        rows.append({"system": k, "n_empty": len(E), "fp_rate_on_empties": M.fp_rate_on_empties(E),
                     "fp_rate_excl_inpainted": M.fp_rate_on_empties(no_inp),
                     "miss_rate_on_animals": M.miss_rate_on_animals(slice_df(df, "all")),
                     "empty_precision": prf["precision"], "empty_recall": prf["recall"], "empty_f1": prf["f1"],
                     "empty_f1_excl_inpainted": M.empty_f1(no_inp)})
    save(pd.DataFrame(rows), "empties", T)

    rows = []
    for k, df in S.items():
        for d, g in df[df["set"] == "C_stress"].groupby("degradation"):
            rows.append({"system": k, "degradation": d, "n": len(g), "acc_non_empty": M.acc_non_empty(g),
                         "overall_acc": M.overall_acc(g)})
    save(pd.DataFrame(rows, columns=["system", "degradation", "n", "acc_non_empty", "overall_acc"]), "stress", T)

    rows = []
    for k, df in S.items():
        A, AB = slice_df(df, "all"), df[df["set"].isin(["A_animal", "B_empty"])]
        rows.append({"system": k, "overall_acc_A": M.overall_acc(A), "overall_acc_AB": M.overall_acc(AB),
                     "fp_rate_on_empties": M.fp_rate_on_empties(slice_df(df, "empties")),
                     "miss_rate_on_animals": M.miss_rate_on_animals(A),
                     "mean_latency_s": float(df["latency_s"].mean())})
    save(pd.DataFrame(rows), "ablation", T)

    rows = []
    for k, df in imp.items():
        A = slice_df(df, "all")
        rows.append({"system": k, **count_metrics(A["pred_count"].astype(float), A["gt_count"])})
    save(pd.DataFrame(rows, columns=["system", "n", "mae", "exact", "pearson_r"]), "counting", T)

    rows = []
    for k, df in S.items():
        rows.append({"system": k, "n": len(df), "mean_latency_s": float(df["latency_s"].mean()),
                     "median_latency_s": float(df["latency_s"].median()),
                     "mean_vlm_calls": float(pd.to_numeric(df["n_vlm_calls"], errors="coerce").mean()) if k in imp else 1.0,
                     "parse_error_rate": M.parse_error_rate(df)})
    save(pd.DataFrame(rows), "latency", T)


if __name__ == "__main__":
    main()

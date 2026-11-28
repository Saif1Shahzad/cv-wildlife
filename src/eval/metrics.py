"""Metrics over a dataframe with columns:
   gt_species (list[str]), is_empty_gt (bool), pred_label (str|None), pred_conf, status,
   + subset flags (night, small, large, challenging, multi, set, degradation, empty_kind).

Conventions (state them in the report):
 * correct  = predicted species is in the clip's GT species set (animal clips only);
 * predicted-EMPTY = pred_label == "EMPTY"; parse errors / invalid labels are non-EMPTY *wrong* answers;
 * Acc (paper-style) = accuracy over animal clips NOT predicted EMPTY; overall_acc counts EMPTY-on-animal as wrong
   and a non-EMPTY answer on an empty clip as wrong;
 * M-Acc = mean over species of Acc restricted to clips containing that species;
 * H-Acc / H-Cov = accuracy / coverage of High-confidence non-EMPTY answers (coverage over animal clips).
Paper metric names follow Deng et al., Real-Wild-VLM, CVPRW 2026.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.common.io import latest_records, load_gt, load_manifest

NAN = float("nan")


def _n(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", str(s).strip().lower()))


def _pred_empty(df) -> pd.Series:
    return df["pred_label"].astype(object).map(lambda x: x == "EMPTY").astype(bool)


def _correct(df) -> pd.Series:
    return pd.Series([(not e) and (p is not None) and _n(p) in {_n(g) for g in gs}
                      for e, p, gs in zip(df["is_empty_gt"], df["pred_label"], df["gt_species"])],
                     index=df.index, dtype=bool)


def _animals(df):
    return df[~df["is_empty_gt"]]


def _div(a, b):
    return float(a) / b if b else NAN


def acc_non_empty(df) -> float:
    a = _animals(df)
    ans = a[~_pred_empty(a)]
    return _div(_correct(ans).sum(), len(ans))


def macro_acc(df) -> float:
    a = _animals(df)
    a = a[~_pred_empty(a)]
    if a.empty:
        return NAN
    corr = _correct(a)
    species = sorted({s for gs in a["gt_species"] for s in gs})
    per = [corr[[s in gs for gs in a["gt_species"]]].mean() for s in species
           if any(s in gs for gs in a["gt_species"])]
    return float(np.mean(per)) if per else NAN


def empty_rate(df) -> float:
    return _div(_pred_empty(df).sum(), len(df))


def h_acc(df) -> float:
    a = _animals(df)
    a = a[(~_pred_empty(a)) & (a["pred_conf"] == "High")]
    return _div(_correct(a).sum(), len(a))


def h_cov(df) -> float:
    a = _animals(df)
    return _div(((~_pred_empty(a)) & (a["pred_conf"] == "High")).sum(), len(a))


def row_correct(df) -> pd.Series:
    """Empty clip: correct iff predicted EMPTY. Animal clip: correct iff species in GT set."""
    return pd.Series(np.where(df["is_empty_gt"], _pred_empty(df), _correct(df)), index=df.index).astype(bool)


def overall_acc(df) -> float:
    return NAN if df.empty else float(row_correct(df).mean())


def empty_prf(df) -> dict:
    pe, ge = _pred_empty(df), df["is_empty_gt"]
    tp, fp, fn = int((pe & ge).sum()), int((pe & ~ge).sum()), int((~pe & ge).sum())
    p, r = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * p * r, p + r) if not (np.isnan(p) or np.isnan(r)) else NAN
    return {"precision": p, "recall": r, "f1": f1}


def empty_f1(df) -> float:
    return empty_prf(df)["f1"]


def fp_rate_on_empties(df) -> float:
    e = df[df["is_empty_gt"]]
    return _div((~_pred_empty(e)).sum(), len(e))


def miss_rate_on_animals(df) -> float:
    a = _animals(df)
    return _div(_pred_empty(a).sum(), len(a))


def parse_error_rate(df) -> float:
    return _div((df["status"] != "ok").sum(), len(df))


PAPER_METRICS = {"acc_non_empty": acc_non_empty, "macro_acc": macro_acc, "empty_rate": empty_rate,
                 "h_acc": h_acc, "h_cov": h_cov}
ALL_METRICS = {**PAPER_METRICS, "overall_acc": overall_acc, "fp_rate_on_empties": fp_rate_on_empties,
               "miss_rate_on_animals": miss_rate_on_animals, "parse_error_rate": parse_error_rate}


def bootstrap_ci(metric_fn, df, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI over clips (resampling rows)."""
    if len(df) == 0:
        return NAN, NAN
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        v = metric_fn(df.iloc[rng.integers(0, len(df), len(df))])
        if not (v is None or np.isnan(v)):
            vals.append(v)
    if not vals:
        return NAN, NAN
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_eval_df(results_path, manifest=None, gt=None, drop_person: bool = True) -> pd.DataFrame:
    """Join a results .jsonl with manifest + GT. Rows flagged has_person are dropped
    (privacy/ethics: excluded from species analysis)."""
    manifest = load_manifest() if manifest is None else manifest
    gt = load_gt() if gt is None else gt
    recs = latest_records(results_path)
    rows = []
    for _, m in manifest.iterrows():
        r = recs.get(m["clip_id"])
        if r is None:
            continue
        if drop_person and r.get("has_person"):
            continue
        g = gt[m["clip_id"]]
        rows.append({**m.to_dict(), "gt_species": g["species"], "is_empty_gt": bool(g["is_empty"]),
                     "gt_count": g["n_masklets"], "pred_label": r.get("label"),
                     "pred_conf": r.get("conf"), "status": r.get("status", "ok"),
                     "pred_count": r.get("count"), "latency_s": r.get("latency_s"),
                     "n_vlm_calls": r.get("n_vlm_calls")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ system discovery
def system_path(rdir, name: str, set_name: str = "eval_all"):
    kind = "improved" if re.fullmatch(r"I\d+", name) else "baseline"
    return rdir / f"{kind}_{name}_{set_name}.jsonl"


def discover_systems(rdir, set_name: str = "eval_all") -> list[str]:
    names = []
    for p in sorted(rdir.glob(f"baseline_*_{set_name}.jsonl")):
        names.append(p.name[len("baseline_"):-len(f"_{set_name}.jsonl")])
    for p in sorted(rdir.glob(f"improved_*_{set_name}.jsonl")):
        names.append(p.name[len("improved_"):-len(f"_{set_name}.jsonl")])
    order = {"base": 0, "p1": 1, "p2": 2}
    return sorted(names, key=lambda n: (order.get(n, 10), n))


def load_systems(rdir, names, set_name: str = "eval_all") -> dict:
    man, gt = load_manifest(), load_gt()
    out = {}
    for n in names:
        p = system_path(rdir, n, set_name)
        if p.exists():
            df = load_eval_df(p, man, gt)
            if len(df):
                out[n] = df
    return out

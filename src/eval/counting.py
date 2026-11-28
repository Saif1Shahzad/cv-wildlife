"""Counting metrics: predicted animal count vs GT masklet count."""
from __future__ import annotations

import numpy as np


def count_metrics(pred_counts, gt_counts) -> dict:
    p = np.asarray(pred_counts, dtype=float)
    g = np.asarray(gt_counts, dtype=float)
    ok = ~(np.isnan(p) | np.isnan(g))
    p, g = p[ok], g[ok]
    n = len(p)
    if n == 0:
        return {"n": 0, "mae": float("nan"), "exact": float("nan"), "pearson_r": float("nan")}
    r = float(np.corrcoef(p, g)[0, 1]) if n >= 3 and p.std() > 0 and g.std() > 0 else float("nan")
    return {"n": n, "mae": float(np.abs(p - g).mean()), "exact": float((p == g).mean()), "pearson_r": r}

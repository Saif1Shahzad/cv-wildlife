"""Subset slicing + per-subset metric breakdown."""
from __future__ import annotations

import pandas as pd

SUBSETS = ["all", "night", "small", "large", "challenging", "multi", "empties"]


def slice_df(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """all = EVAL-A animal clips; flags are evaluated within EVAL-A."""
    if df.empty:
        return df
    A = df[df["set"] == "A_animal"]
    if name == "all":
        return A
    if name in ("night", "small", "large", "challenging", "multi"):
        return A[A[name].astype(bool)]
    if name == "empties":
        return df[df["set"] == "B_empty"]
    if name.startswith("degraded:"):
        return df[(df["set"] == "C_stress") & (df["degradation"] == name.split(":", 1)[1])]
    raise ValueError(f"unknown subset {name!r}")


def breakdown(df: pd.DataFrame, metric_fns: dict, subsets=None) -> pd.DataFrame:
    if subsets is None:
        subsets = list(SUBSETS)
        if not df.empty:
            subsets += [f"degraded:{d}" for d in sorted(df[df["set"] == "C_stress"]["degradation"].unique())]
    rows = []
    for s in subsets:
        sub = slice_df(df, s)
        rows.append({"subset": s, "n": len(sub), **{k: (fn(sub) if len(sub) else float("nan"))
                                                   for k, fn in metric_fns.items()}})
    return pd.DataFrame(rows)

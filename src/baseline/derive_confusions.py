"""Top confused (true, predicted) species pairs from baseline-on-DEV -> dev_confusions.csv.

HUMAN STEP 9b afterwards: write cues for these pairs into configs/morphology_cues.yaml
from cited field guides. This script never fabricates morphology facts.
"""
from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd

from src.common.config import results_dir
from src.common.io import latest_records, load_gt, load_manifest


def confusions(preds: dict, gt: dict, top: int = 5):
    c = Counter()
    for cid, r in preds.items():
        g = gt.get(cid)
        if not g or g["is_empty"] or r.get("status") != "ok" or r["label"] in ("EMPTY", None):
            continue
        if r["label"] in g["species"]:
            continue
        c[(g["species"][0] if g["species"] else "?", r["label"])] += 1
    return c.most_common(top)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=None)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    path = args.results or results_dir() / "baseline_base_dev.jsonl"
    preds = latest_records(path)
    top = confusions(preds, load_gt(), args.top)
    df = pd.DataFrame([{"true": t, "pred": p, "count": n} for (t, p), n in top],
                      columns=["true", "pred", "count"])
    out = results_dir() / "tables" / "dev_confusions.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False) if len(df) else "(no confusions found)")
    print(f"-> {out}\nNext (HUMAN): fill configs/morphology_cues.yaml for these pairs, citing sources.")


if __name__ == "__main__":
    main()

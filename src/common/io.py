"""JSONL helpers (resumable runs) + manifest / GT accessors."""
from __future__ import annotations

import json
import os
import pathlib

BOOL_COLS = ["small", "large", "challenging", "multi", "night"]


# ---------------------------------------------------------------- JSONL
def read_jsonl(p) -> list[dict]:
    p = pathlib.Path(p)
    if not p.exists():
        return []
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # torn last line after a crash
    return out


def done_ids(p, key="clip_id") -> set:
    """IDs with a successful record. Error records are NOT done (they are retried)."""
    return {r[key] for r in read_jsonl(p) if key in r and "error" not in r}


def latest_records(p, key="clip_id") -> dict:
    """key -> last successful record (later lines win)."""
    return {r[key]: r for r in read_jsonl(p) if key in r and "error" not in r}


def append_jsonl(p, rec: dict) -> None:
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_resumable(items, fn, out_path, key="clip_id", desc="") -> dict:
    """Apply fn to every item, appending one JSON line per item.

    Already-done IDs are skipped; per-item exceptions become {key, error} rows
    (retried on the next run). KeyboardInterrupt/SystemExit propagate.
    """
    from tqdm import tqdm
    items = list(items)
    done = done_ids(out_path, key)
    stats = {"done": 0, "skipped": 0, "errors": 0}
    for it in tqdm(items, desc=desc, disable=len(items) == 0):
        iid = it[key] if isinstance(it, dict) else getattr(it, key)
        if iid in done:
            stats["skipped"] += 1
            continue
        try:
            rec = fn(it)
            rec = {key: iid, **rec}
            stats["done"] += 1
        except Exception as e:  # noqa: BLE001
            rec = {key: iid, "error": f"{type(e).__name__}: {e}"}
            stats["errors"] += 1
        append_jsonl(out_path, rec)
    return stats


# ---------------------------------------------------------------- manifest
def _root(root=None):
    from .config import data_root
    return pathlib.Path(root) if root else data_root()


def load_manifest(root=None):
    import pandas as pd
    df = pd.read_csv(_root(root) / "manifest.csv", keep_default_na=False, na_values=[""])
    for c in BOOL_COLS:
        if c in df:
            df[c] = df[c].map(lambda v: str(v).lower() == "true")
    for c in ("species", "empty_kind", "degradation", "base_clip_id"):
        if c in df:
            df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str)
    return df


def save_manifest(df, root=None) -> None:
    df.to_csv(_root(root) / "manifest.csv", index=False)


def load_gt(root=None) -> dict:
    return json.loads((_root(root) / "gt.json").read_text())


def save_gt(gt: dict, root=None) -> None:
    (_root(root) / "gt.json").write_text(json.dumps(gt, indent=1, sort_keys=True))


def load_species(root=None) -> list[str]:
    return json.loads((_root(root) / "species.json").read_text())


def approved_empties(root=None) -> set:
    p = _root(root) / "empties_approved.txt"
    if not p.exists():
        return set()
    return {l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")}


def select_clips(manifest, set_name: str, approved: set | None = None):
    """dev | eval_all | A | B | C  ->  sub-manifest. Empties need human approval."""
    m = manifest
    if approved is None:
        approved = set()
    ok_empty = m["set"].ne("B_empty") | m["clip_id"].isin(approved)
    if set_name == "dev":
        sel = m[(m["split"] == "dev") & ok_empty]
    elif set_name == "eval_all":
        sel = m[(m["split"] == "eval") & ok_empty]
    elif set_name in ("A", "B", "C"):
        tag = {"A": "A_animal", "B": "B_empty", "C": "C_stress"}[set_name]
        sel = m[(m["split"] == "eval") & (m["set"] == tag) & ok_empty]
    else:
        raise ValueError(f"unknown set {set_name!r}")
    return sel.reset_index(drop=True)


def clip_dir(clip_id: str, root=None) -> pathlib.Path:
    return _root(root) / "eval_pack" / "frames" / clip_id


def clip_frame_paths(clip_id: str, root=None) -> list[pathlib.Path]:
    return sorted(clip_dir(clip_id, root).glob("*.jpg"))

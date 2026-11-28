"""Config / path helpers shared by every module."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Tiny sizes used by every `--smoke` run (fixture data: 12 videos, 4 sites, 3 species).
SMOKE_OVERRIDES = {
    "n_species": 3,
    "dev_site_fraction": 0.25,
    "sizes": {"dev_animal": 3, "eval_animal": 5, "dev_empty": 1, "eval_empty": 2,
              "stress_per_degradation": 2},
}


def resolve_path(p) -> Path:
    """Relative paths are tried against cwd first, then the repo root."""
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p
    alt = REPO_ROOT / p
    return alt if alt.exists() else p


def load_config(path) -> dict:
    with open(resolve_path(path), "r") as f:
        return yaml.safe_load(f) or {}


def apply_smoke(cfg: dict) -> dict:
    """Return a copy of a data config with the smoke overrides applied."""
    cfg = copy.deepcopy(cfg)
    for k, v in SMOKE_OVERRIDES.items():
        if isinstance(v, dict):
            cfg.setdefault(k, {}).update(v)
        else:
            cfg[k] = v
    return cfg


def load_data_config(path="configs/data.yaml", smoke: bool = False) -> dict:
    cfg = load_config(path)
    return apply_smoke(cfg) if smoke else cfg


def data_root() -> Path:
    """DATA_ROOT env var (default <repo>/data). Created if missing."""
    root = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def results_dir() -> Path:
    """RESULTS_DIR env var (default <repo>/results). Created if missing."""
    d = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results"))
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def write_yaml_scalar(path, key: str, value) -> None:
    """Replace `key: <scalar>` in-place (keeps comments / flow style intact)."""
    import re
    p = resolve_path(path)
    txt = p.read_text()
    new, n = re.subn(rf"({re.escape(key)}:\s*)[A-Za-z0-9_.+\-]+", rf"\g<1>{value}", txt, count=1)
    if n == 0:
        raise KeyError(f"{key} not found in {p}")
    p.write_text(new)

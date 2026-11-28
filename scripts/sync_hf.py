"""Push/pull the eval pack and results to a PRIVATE Hugging Face dataset repo.

  python scripts/sync_hf.py push --repo <user>/cv-wildlife-pack
  python scripts/sync_hf.py pull --repo <user>/cv-wildlife-pack
Paths are relative to $DATA_ROOT (default: eval_pack manifest.csv gt.json species.json);
the special path `results` refers to the repo's results/ directory. Needs HF_TOKEN.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import data_root, results_dir  # noqa: E402

DEFAULT_PATHS = ["eval_pack", "manifest.csv", "gt.json", "species.json", "empties_approved.txt", "results"]


def _local(p):
    return results_dir() if p == "results" else data_root() / p


def push(repo, paths=None, dry_run=False):
    from huggingface_hub import HfApi
    api = HfApi()
    if not dry_run:
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for p in paths or DEFAULT_PATHS:
        lp = _local(p)
        if not lp.exists():
            print(f"[skip] {lp} missing")
            continue
        print(f"push {lp} -> {repo}:{p}")
        if dry_run:
            continue
        if lp.is_dir():
            api.upload_folder(folder_path=str(lp), path_in_repo=p, repo_id=repo, repo_type="dataset",
                              ignore_patterns=["*.pyc", "demo_cache/*"] if p == "results" else None)
        else:
            api.upload_file(path_or_fileobj=str(lp), path_in_repo=p, repo_id=repo, repo_type="dataset")


def pull(repo, paths=None, dry_run=False):
    from huggingface_hub import snapshot_download
    pats = [(f"{p}/*" if (_local(p).is_dir() or p in ("eval_pack", "results")) else p) for p in (paths or DEFAULT_PATHS)]
    print("pull patterns:", pats)
    if dry_run:
        return
    d = snapshot_download(repo, repo_type="dataset", allow_patterns=pats, local_dir=str(data_root()))
    # results land in DATA_ROOT/results; move next to the repo results dir
    src = Path(d) / "results"
    if src.exists():
        import shutil
        shutil.copytree(src, results_dir(), dirs_exist_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    (push if a.action == "push" else pull)(a.repo, a.paths, a.dry_run)


if __name__ == "__main__":
    main()

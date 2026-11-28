"""HUMAN STEP 4b - approve constructed empty clips.

1. Open $DATA_ROOT/review/empties_contact_sheet_*.jpg and note clips that actually contain
   an animal / body part / are ambiguous.
2. Put those clip IDs (one per line, '#' comments allowed) in a text file.
3. python scripts/review_empties.py --reject-file bad_ids.txt
Writes $DATA_ROOT/empties_approved.txt. Eval code only uses approved empties.
(`--approve-all` is for smoke tests only.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import data_root  # noqa: E402
from src.common.io import load_manifest  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--reject-file")
    ap.add_argument("--approve-all", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    root = data_root()
    for p in sorted((root / "review").glob("empties_contact_sheet_*.jpg")):
        print("review sheet:", p)
    man = load_manifest()
    ids = list(man[man["set"] == "B_empty"]["clip_id"])
    if args.reject_file:
        rej = {l.split("#")[0].strip() for l in Path(args.reject_file).read_text().splitlines()}
        rej.discard("")
        unknown = rej - set(ids)
        if unknown:
            print("[warn] unknown IDs in reject file:", sorted(unknown))
    elif args.approve_all or args.smoke:
        rej = set()
    else:
        print("\nNo --reject-file given (use --approve-all only if you reviewed everything).")
        sys.exit(2)
    ok = [i for i in ids if i not in rej]
    (root / "empties_approved.txt").write_text("\n".join(ok) + ("\n" if ok else ""))
    print(f"approved {len(ok)}/{len(ids)} empties -> {root / 'empties_approved.txt'}")


if __name__ == "__main__":
    main()

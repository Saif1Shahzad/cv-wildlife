"""End-to-end mock pipeline: manifest -> baseline -> failure analysis -> improved I1..I5 -> tables."""
import json
import os
from pathlib import Path

import pytest

from src.common.config import results_dir
from src.common.io import approved_empties, load_manifest


def test_smoke_dataset(smoke_env):
    man = load_manifest()
    assert set(man["set"]) == {"A_animal", "B_empty", "C_stress"}
    sites = man.groupby("split")["site"].agg(set)
    assert not (sites["dev"] & sites["eval"])
    assert len(approved_empties()) == (man["set"] == "B_empty").sum() > 0


def test_manifest_deterministic(smoke_env, tmp_path):
    from src.data import build_manifest
    root = Path(os.environ["DATA_ROOT"])
    h1 = build_manifest.main(["--config", smoke_env["data_cfg"], "--smoke"])
    h2 = build_manifest.main(["--config", smoke_env["data_cfg"], "--smoke"])
    assert h1 == h2
    # rebuilding wipes derived rows; restore them for later tests
    from src.data import make_empties, make_stress
    make_empties.main(["--config", smoke_env["data_cfg"], "--smoke"])
    from scripts import review_empties
    review_empties.main(["--approve-all"])
    make_stress.main(["--config", smoke_env["data_cfg"], "--smoke"])


def test_full_mock_chain(smoke_env):
    from src.baseline import derive_confusions, run_baseline
    from src.eval import failure_analysis, make_figures, make_tables
    from src.improved import cache_detections, run_improved
    cfgdir = smoke_env["cfg_dir"]
    icfg = str(cfgdir / "improved.yaml")
    R = results_dir()
    for p in ("base", "p1"):
        run_baseline.main(["--prompt", p, "--set", "eval_all", "--smoke", "--limit", "40",
                           "--config", str(cfgdir / "baseline.yaml"), "--data-config", smoke_env["data_cfg"]])
        assert (R / f"baseline_{p}_eval_all.jsonl").exists()
    run_baseline.main(["--prompt", "base", "--set", "dev", "--smoke", "--limit", "40",
                       "--config", str(cfgdir / "baseline.yaml"), "--data-config", smoke_env["data_cfg"]])
    derive_confusions.main([])
    failure_analysis.main(["--systems", "base", "p1", "--smoke", "--data-config", smoke_env["data_cfg"]])
    assert (R / "tables" / "failure_paper_metrics.csv").exists()

    for enh, tiles in (("none", 0), ("clahe", 0), ("clahe", 1)):
        cache_detections.main(["--config", icfg, "--set", "all", "--enh", enh, "--tiles", str(tiles), "--smoke"])
    cache_detections.main(["tune_tau", "--config", icfg, "--enh", "none", "--tiles", "0", "--smoke"])
    assert "conf_tau: null" not in Path(icfg).read_text()
    for v in ("I1", "I2", "I3", "I4", "I5"):
        run_improved.main(["--variant", v, "--set", "eval_all", "--smoke", "--limit", "40", "--config", icfg,
                           "--baseline-config", str(cfgdir / "baseline.yaml")])
        rows = [json.loads(l) for l in (R / f"improved_{v}_eval_all.jsonl").read_text().splitlines()]
        assert rows and not any("error" in r for r in rows), rows[:2]
    make_tables.main(["--smoke", "--boot", "20"])
    make_figures.main(["--smoke", "--data-config", smoke_env["data_cfg"]])
    run_improved.main(["--render-demo"])
    for t in ("baseline_main", "subsets", "empties", "stress", "ablation", "counting", "latency"):
        assert (R / "tables" / f"{t}.csv").exists() and (R / "tables" / f"{t}.md").exists()


def test_bgcrop_and_inpainted_paths(smoke_env):
    import json as _j

    import numpy as np

    from src.common.config import data_root
    from src.common.io import clip_dir, clip_frame_paths
    from src.data import make_empties
    from src.data.fetch_annotations import annotation_path
    from src.common.config import load_data_config
    cfg = load_data_config(smoke_env["data_cfg"], True)
    d = _j.loads(annotation_path(cfg, True).read_text())
    man = load_manifest()
    row = man[(man["set"] == "A_animal") & (man["split"] == "eval")].iloc[0]
    vid = next(v for v in d["videos"] if v["id"] == int(row["video_id"]))
    anns = [a for a in d["annotations"] if a["video_id"] == vid["id"]]
    root = data_root()
    n_inp = make_empties.make_inpainted(row["clip_id"], anns, vid, "t_inp", root)
    n_bg = make_empties.make_bgcrop(row["clip_id"], anns, vid, "t_bg", root, np.random.default_rng(0))
    assert n_inp == len(clip_frame_paths(row["clip_id"]))
    assert n_bg is None or n_bg == n_inp              # bg window may not exist if animals fill the frame
    # inpainting removes the white GT rectangle (255) from the frame where the animal is present
    from PIL import Image
    src = np.asarray(Image.open(clip_frame_paths(row["clip_id"])[10]))
    out = np.asarray(Image.open(clip_frame_paths("t_inp")[10]))
    assert (src == 255).all(-1).sum() > (out >= 250).all(-1).sum()

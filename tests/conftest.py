import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def smoke_env(tmp_path_factory):
    """Build the full fabricated dataset (annotations->manifest->frames->empties->stress) once."""
    base = tmp_path_factory.mktemp("smoke")
    old = {k: os.environ.get(k) for k in ("DATA_ROOT", "RESULTS_DIR")}
    os.environ["DATA_ROOT"] = str(base / "data")
    os.environ["RESULTS_DIR"] = str(base / "results")
    shutil.copytree(ROOT / "configs", base / "configs")
    from src.data import (build_manifest, fetch_annotations, fetch_frames, make_empties, make_stress,
                          pack_eval)
    from scripts import review_empties
    cfg = str(base / "configs" / "data.yaml")
    fetch_annotations.main(["--config", cfg, "--smoke"])
    build_manifest.main(["--config", cfg, "--smoke"])
    fetch_frames.main(["--config", cfg, "--smoke"])
    make_empties.main(["--config", cfg, "--smoke"])
    review_empties.main(["--approve-all"])
    make_stress.main(["--config", cfg, "--smoke"])
    pack_eval.main([])
    yield {"base": base, "cfg_dir": base / "configs", "data_cfg": cfg}
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture
def tiny_frames(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(12):
        p = tmp_path / f"{i:04d}.jpg"
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    return tmp_path, paths

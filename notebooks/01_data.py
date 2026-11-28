# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "pandas", "pillow", "pyyaml", "tqdm", "matplotlib", "opencv-python-headless",
#                 "scipy", "huggingface_hub", "requests", "torch", "transformers>=4.49", "accelerate",
#                 "bitsandbytes", "qwen-vl-utils", "PytorchWildlife"]
# ///
import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import sys

    ROOT = mo.notebook_dir().parent  # VERIFY inside molab's GitHub-mirrored layout (see NOTES.md)
    sys.path.insert(0, str(ROOT))
    from src.common.nb import run_cli
    from src.common.config import data_root, results_dir
    return ROOT, data_root, mo, results_dir, run_cli


@app.cell
def _(mo):
    mo.md(
        """
        # 01 · Data pipeline
        Runs **one step at a time** (heavy cells are gated by the run button). Order:
        `fetch_annotations → build_manifest → fetch_frames → make_empties → (HUMAN review: scripts/review_empties.py) → make_stress → pack_eval`.
        Expected runtime: 5–60 min per step on molab (frames step dominates). Outputs go to `$DATA_ROOT`.
        """
    )
    return


@app.cell
def _(mo):
    step = mo.ui.dropdown(["fetch_annotations", "build_manifest", "fetch_frames", "make_empties",
                           "make_stress", "pack_eval"], value="fetch_annotations", label="step")
    limit = mo.ui.number(0, 500, value=0, label="--limit (0 = none)")
    smoke = mo.ui.checkbox(False, label="--smoke (fabricated fixture, no network)")
    btn = mo.ui.run_button(label="Run step")
    mo.hstack([step, limit, smoke, btn])
    return btn, limit, smoke, step


@app.cell
def _(btn, limit, mo, run_cli, smoke, step):
    mo.stop(not btn.value, mo.md("_press **Run step**_"))
    import importlib
    mod = importlib.import_module(f"src.data.{step.value}")
    argv = ["--config", "configs/data.yaml"] if step.value != "pack_eval" else []
    if smoke.value:
        argv.append("--smoke")
    if limit.value:
        argv += ["--limit", str(int(limit.value))]
    out = run_cli(mod.main, argv)
    mo.md(f"```\n{out}\n```")
    return


@app.cell
def _(btn, data_root, mo):
    btn.value  # refresh after a run
    _m = data_root() / "manifest.csv"
    if _m.exists():
        import pandas as pd
        _df = pd.read_csv(_m)
        view = mo.vstack([mo.md(f"**manifest.csv** — {len(_df)} clips"), mo.ui.table(_df.head(200), page_size=10)])
        _imgs = sorted((data_root() / "review").glob("empties_contact_sheet_*.jpg"))[:2]
        view = mo.vstack([view] + [mo.image(str(p)) for p in _imgs])
    else:
        view = mo.md("_no manifest yet_")
    view
    return


if __name__ == "__main__":
    app.run()

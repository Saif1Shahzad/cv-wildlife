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
        # 04 · Improved system (Detect → Gate → Crop → Classify → Track → Count)
        1. cache detections (`none/0`, `clahe/0`, `clahe/1`) → 2. **tune τ on DEV only** → 3. run ablation variants I1…I5.
        Detection caching makes the ladder cheap. All steps resumable. Needs morphology cues (or tick the p1 fallback).
        """
    )
    return


@app.cell
def _(mo):
    action = mo.ui.dropdown(["cache none/0", "cache clahe/0", "cache clahe/1", "tune_tau",
                             "run I1", "run I2", "run I3", "run I4", "run I5"], value="cache none/0", label="action")
    set_ = mo.ui.dropdown(["dev", "eval_all"], value="eval_all", label="set (for run)")
    mock = mo.ui.checkbox(False, label="--mock")
    p1 = mo.ui.checkbox(False, label="--allow-p1-fallback")
    limit = mo.ui.slider(0, 500, value=0, label="--limit (0 = all)")
    btn = mo.ui.run_button(label="Run")
    mo.vstack([mo.hstack([action, set_, mock, p1, limit]), btn])
    return action, btn, limit, mock, p1, set_


@app.cell
def _(action, btn, limit, mo, mock, p1, run_cli, set_):
    mo.stop(not btn.value, mo.md("_press **Run**_"))
    from src.improved import cache_detections, run_improved
    a = action.value
    if a.startswith("cache"):
        enh, tiles = a.split()[1].split("/")
        argv = ["--set", "all", "--enh", enh, "--tiles", tiles]
        fn = cache_detections.main
    elif a == "tune_tau":
        argv, fn = ["tune_tau"], cache_detections.main
    else:
        argv, fn = ["--variant", a.split()[1], "--set", set_.value], run_improved.main
        if p1.value:
            argv.append("--allow-p1-fallback")
    if mock.value:
        argv.append("--mock")
    if limit.value:
        argv += ["--limit", str(limit.value)]
    mo.md(f"```\n{run_cli(fn, argv)}\n```")
    return


@app.cell
def _(btn, mo, results_dir):
    btn.value
    _p = results_dir() / "figures" / "tau_sweep.png"
    mo.image(str(_p)) if _p.exists() else mo.md("_no τ sweep yet_")
    return


if __name__ == "__main__":
    app.run()

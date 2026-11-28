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
        # 05 · Ablation & evaluation
        Regenerates **every** report table/figure from the raw `results/*.jsonl` logs (baseline vs improved, subsets, empties,
        stress, ablation, counting, latency). ~5 min.
        """
    )
    return


@app.cell
def _(mo):
    btn = mo.ui.run_button(label="Make tables + figures")
    btn
    return (btn,)


@app.cell
def _(btn, mo, run_cli):
    mo.stop(not btn.value, mo.md("_press the button_"))
    from src.eval import make_figures, make_tables
    mo.md(f"```\n{run_cli(make_tables.main, [])}\n{run_cli(make_figures.main, [])}\n```")
    return


@app.cell
def _(btn, mo, results_dir):
    btn.value
    import pandas as pd
    _T, _F = results_dir() / "tables", results_dir() / "figures"
    _names = ["baseline_main", "subsets", "empties", "stress", "ablation", "counting", "latency"]
    _tabs = {n: mo.ui.table(pd.read_csv(_T / f"{n}.csv"), page_size=12) for n in _names if (_T / f"{n}.csv").exists()}
    _imgs = [mo.image(str(p)) for p in sorted(_F.glob("*.png"))
             if not p.name.startswith("failure_")]
    mo.vstack([mo.ui.tabs(_tabs) if _tabs else mo.md("_no tables yet_")] + _imgs)
    return


if __name__ == "__main__":
    app.run()

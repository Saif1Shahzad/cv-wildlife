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
        # 03 · Failure analysis
        Paper-metric table, non-empty bias, per-subset breakdown, confusion matrices, accuracy vs size quartile and
        **seed-sampled** failure grids (no hand-picking). Needs `baseline_{base,p1,p2}_eval_all.jsonl`. ~1–10 min.
        """
    )
    return


@app.cell
def _(mo):
    systems = mo.ui.multiselect(["base", "p1", "p2", "I1", "I2", "I3", "I4", "I5"], value=["base", "p1", "p2"], label="systems")
    btn = mo.ui.run_button(label="Run failure analysis")
    mo.hstack([systems, btn])
    return btn, systems


@app.cell
def _(btn, mo, run_cli, systems):
    mo.stop(not btn.value, mo.md("_press the button_"))
    from src.eval import failure_analysis
    mo.md(f"```\n{run_cli(failure_analysis.main, ['--systems', *systems.value])}\n```")
    return


@app.cell
def _(btn, mo, results_dir):
    btn.value
    import pandas as pd
    _T, _F = results_dir() / "tables", results_dir() / "figures"
    _tabs = {p.stem: mo.ui.table(pd.read_csv(p), page_size=10) for p in sorted(_T.glob("failure_*.csv"))}
    _imgs = [mo.vstack([mo.md(f"`{p.name}`"), mo.image(str(p))]) for p in sorted(_F.glob("failure_*"))[:12]]
    mo.vstack([mo.ui.tabs(_tabs) if _tabs else mo.md("_no tables_")] + _imgs)
    return


if __name__ == "__main__":
    app.run()

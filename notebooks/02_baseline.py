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
        # 02 · Baseline (Real-Wild-VLM protocol)
        Zero-shot LVLM on 10 segment-uniform frames, prompts `base / p1 / p2`.
        **Order:** (1) `--dev-model --limit 20` to measure s/call → (2) `base` on `dev` → (3) *Derive confusions* → (4) HUMAN fills
        `configs/morphology_cues.yaml` → (5) all three prompts on `eval_all`. Runs are resumable.
        """
    )
    return


@app.cell
def _(mo):
    prompt = mo.ui.dropdown(["base", "p1", "p2"], value="base", label="prompt")
    set_ = mo.ui.dropdown(["dev", "eval_all", "A", "B", "C"], value="dev", label="set")
    dev_model = mo.ui.checkbox(True, label="small dev model")
    mock = mo.ui.checkbox(False, label="--mock (no GPU)")
    limit = mo.ui.slider(0, 500, value=20, label="--limit (0 = all)")
    run_btn = mo.ui.run_button(label="Run baseline")
    conf_btn = mo.ui.run_button(label="Derive confusions")
    mo.vstack([mo.hstack([prompt, set_, dev_model, mock, limit]), mo.hstack([run_btn, conf_btn])])
    return conf_btn, dev_model, limit, mock, prompt, run_btn, set_


@app.cell
def _(dev_model, limit, mo, mock, prompt, run_btn, run_cli, set_):
    mo.stop(not run_btn.value, mo.md("_press **Run baseline**_"))
    from src.baseline import run_baseline
    argv = ["--prompt", prompt.value, "--set", set_.value]
    if dev_model.value:
        argv.append("--dev-model")
    if mock.value:
        argv.append("--mock")
    if limit.value:
        argv += ["--limit", str(limit.value)]
    mo.md(f"```\n{run_cli(run_baseline.main, argv)}\n```")
    return


@app.cell
def _(conf_btn, mo, run_cli):
    mo.stop(not conf_btn.value)
    from src.baseline import derive_confusions
    mo.md(f"```\n{run_cli(derive_confusions.main, [])}\n```")
    return


@app.cell
def _(mo, prompt, results_dir, run_btn, set_):
    run_btn.value
    _p = results_dir() / f"baseline_{prompt.value}_{set_.value}.jsonl"
    if _p.exists():
        import pandas as pd
        from src.common.io import read_jsonl
        _d = pd.DataFrame([r for r in read_jsonl(_p) if "error" not in r])
        _s = _d.assign(parse_ok=_d["status"] == "ok")[["latency_s", "parse_ok"]].mean()
        view = mo.vstack([mo.md(f"**{len(_d)} clips** · mean latency **{_s['latency_s']:.2f} s/call** · parse-ok **{_s['parse_ok']:.1%}**"),
                          mo.ui.table(_d.drop(columns=["raw_text"], errors="ignore"), page_size=10)])
    else:
        view = mo.md("_no results yet_")
    view
    return


if __name__ == "__main__":
    app.run()

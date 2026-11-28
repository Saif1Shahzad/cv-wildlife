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
        # 06 · Live demo — baseline vs improved
        **Cached** mode reads `results/demo_cache/` (works with a cold GPU). **Live GPU** mode loads the models and runs a clip
        or an uploaded zip of frames; if models are unavailable it falls back to cached mode with a message.
        Demo clips are chosen **by rule** (first 5 where baseline p1 is wrong & improved right; first 3 where improved is still wrong).
        """
    )
    return


@app.cell
def _(mo, results_dir):
    import json
    _idx = results_dir() / "demo_cache" / "index.json"
    items = json.loads(_idx.read_text()) if _idx.exists() else []
    mode = mo.ui.radio(["Cached", "Live GPU"], value="Cached", label="mode")
    clip = mo.ui.dropdown({f"{i['clip_id']} · {i['category']}": i["clip_id"] for i in items},
                          value=(f"{items[0]['clip_id']} · {items[0]['category']}" if items else None), label="clip")
    upload = mo.ui.file(kind="button", filetypes=[".zip"], label="upload zip of frames")
    live_btn = mo.ui.run_button(label="Run live")
    mo.vstack([mo.hstack([mode, clip, upload]), live_btn])
    return clip, items, json, live_btn, mode, upload


@app.cell
def _(clip, items, live_btn, mo, mode, results_dir, upload):
    def _panels(base, imp, extra=""):
        _l = mo.md("### Baseline\n" + "\n".join(f"- **{k}**: `{v}`" for k, v in base.items()) + extra)
        _r = mo.md(f"### Improved\n- gate: `{imp['gate']}`\n- label: **{imp['label']}** ({imp['conf']})\n"
                   f"- count: **{imp['count']}**\n- latency: {imp['latency_s']} s · VLM calls: {imp['n_vlm_calls']}")
        return mo.hstack([_l, _r], widths="equal")

    _it = next((i for i in items if i["clip_id"] == clip.value), None)
    note, body = mo.md(""), None
    if mode.value == "Live GPU" and live_btn.value:
        try:
            import io, tempfile, zipfile
            from pathlib import Path
            from src.common.io import clip_frame_paths
            from src.improved.run_improved import live_demo
            if upload.value:
                _tmp = Path(tempfile.mkdtemp())
                zipfile.ZipFile(io.BytesIO(upload.value[0].contents)).extractall(_tmp)
                _paths = sorted(p for p in _tmp.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            else:
                _paths = clip_frame_paths(clip.value)
            _res = live_demo(_paths)
            body = _panels(_res["baseline"], _res["improved"])
        except Exception as e:  # noqa: BLE001  the demo must never crash
            note = mo.callout(mo.md(f"Live mode unavailable ({type(e).__name__}: {e}). Showing cached results."), kind="warn")
    if body is None and _it:
        body = _panels(_it["baseline"], _it["improved"],
                       f"\n\n**GT:** {_it['gt']} (count {_it['gt_count']}) · category `{_it['category']}`")
    if body is None:
        body = mo.md("_no demo cache yet — run `python -m src.improved.run_improved --render-demo`_")
    _img = mo.image(str(results_dir() / "demo_cache" / _it["overlay"])) if _it else mo.md("")
    mo.vstack([note, _img, body])
    return


if __name__ == "__main__":
    app.run()

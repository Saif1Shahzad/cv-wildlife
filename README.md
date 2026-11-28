# Wildlife camera-trap CV project — baseline (Real-Wild-VLM protocol) vs. Detect→Gate→Crop→Classify→Track→Count

Course project (CV Fall 2026, AI & DS). Everything runs on **marimo molab** GPU notebooks; all logic is in `src/`,
notebooks are thin wrappers with run buttons.

* **Baseline** – zero-shot Qwen2.5-VL on 10 segment-uniform frames with three prompts (`base`, `p1` rejection-enabled,
  `p2` morphology-guided), after Deng et al., *Real-Wild-VLM*, CVPRW 2026.
* **Data** – SA-FARI test split (Wasmuht et al., CVPR 2026), DEV/EVAL split by camera site, constructed empty clips, synthetic degradations.
* **Improved** – MegaDetector (OWLv2 fallback) gate, IoU tracker, crop-and-zoom, CLAHE, tiled re-check, counting; ablation ladder I1–I5.

## Repo map
```
configs/    data.yaml baseline.yaml improved.yaml morphology_cues.yaml(HUMAN fills)
scripts/    00_env_check.py  review_empties.py(HUMAN)  sync_hf.py
src/common  io(resumable jsonl) config seed images vlm(Qwen/Mock)
src/data    fetch_annotations build_manifest flags fetch_frames make_empties degradations make_stress pack_eval
src/baseline  sampling prompts parse run_baseline derive_confusions       <- paper reproduction (never imports improved/)
src/improved  enhance detector tracker cache_detections pipeline run_improved   <- our contribution
src/eval    metrics subsets counting failure_analysis make_tables make_figures
notebooks/  01_data 02_baseline 03_failure_analysis 04_improved 05_ablation_eval 06_demo_app   (marimo)
tests/      pytest, CPU only, no network       report/outline.md   NOTES.md   DATASET.md
```

## Installation on molab
1. Push this repo to GitHub. In molab: *New notebook → Mirror from GitHub* → open a **GPU** notebook.
2. Add secret/env `HF_TOKEN` (needed for the HF backup repo; `facebook/SA-FARI` is gated, the code falls back to the
   ungated mirror `ml-resources/SA-FARI`, which needs no token).
3. Set `DATA_ROOT` to persistent storage (default `./data`). `RESULTS_DIR` defaults to `./results`.
4. `pip install -r requirements.txt` (or rely on each notebook's `/// script` header), then `python scripts/00_env_check.py`
   — it prints GPU/VRAM, network probes and a recommended VLM (≥40 GB: 7B bf16; 16–24 GB: 7B 4-bit; <16 GB: 3B).

Local CPU check (no GPU, no network): `pip install -r requirements.txt` (torch optional) → `pytest -q` and `make smoke`.

## How to run the baseline
| # | Step | Command (or notebook button) |
|---|---|---|
| 1 | annotations | `python -m src.data.fetch_annotations --config configs/data.yaml` |
| 2 | manifest | `python -m src.data.build_manifest --config configs/data.yaml` |
| 3 | frames | `python -m src.data.fetch_frames --config configs/data.yaml --limit 5`, then without `--limit` |
| 4 | empties | `python -m src.data.make_empties --config configs/data.yaml` |
| 4b | **HUMAN** review | open `$DATA_ROOT/review/*.jpg`, list bad IDs in a text file → `python scripts/review_empties.py --reject-file bad.txt` |
| 5 | stress copies | `python -m src.data.make_stress --config configs/data.yaml` |
| 6 | pack + backup | `python -m src.data.pack_eval` · `python scripts/sync_hf.py push --repo <you>/cv-wildlife-pack` |
| 7 | speed test | `python -m src.baseline.run_baseline --prompt base --set dev --dev-model --limit 20` (→ s/call) |
| 8 | base on DEV | `python -m src.baseline.run_baseline --prompt base --set dev` |
| 9 | confusions | `python -m src.baseline.derive_confusions` |
| 9b | **HUMAN** cues | fill `configs/morphology_cues.yaml` from cited field guides (needed for `p2`) |
| 10 | baseline final | `for p in base p1 p2: python -m src.baseline.run_baseline --prompt $p --set eval_all` |
| 11 | failure analysis | `python -m src.eval.failure_analysis --systems base p1 p2` |

## How to run the improved system
```
python -m src.improved.cache_detections --set all --enh none  --tiles 0
python -m src.improved.cache_detections --set all --enh clahe --tiles 0
python -m src.improved.cache_detections --set all --enh clahe --tiles 1
python -m src.improved.cache_detections tune_tau            # DEV only; writes conf_tau into configs/improved.yaml
for v in I1 I2 I3 I4 I5: python -m src.improved.run_improved --variant $v --set eval_all
python -m src.eval.make_tables && python -m src.eval.make_figures
python -m src.improved.run_improved --render-demo           # results/demo_cache/ for the demo app
```
Open `notebooks/06_demo_app.py` in app view (`marimo run notebooks/06_demo_app.py`); **Cached** mode works with a cold GPU.

Every long job is **resumable** (one JSON line per clip in `results/*.jsonl`): if the session dies, rerun the same command.
Every CLI supports `--help`, `--smoke`/`--mock`, `--limit`.

## Expected outputs (column names only — no numbers are shipped)
* `results/baseline_{base,p1,p2}_eval_all.jsonl`: `clip_id, prompt, raw_text, label, conf, status, latency_s`
* `results/improved_I{1..5}_eval_all.jsonl`: `clip_id, variant, label, conf, status, count, gate, boxes, tracks, latency_s, n_vlm_calls, has_person`
* `results/tables/baseline_main.csv`: `system, n, acc_non_empty, macro_acc, empty_rate, h_acc, h_cov, overall_acc, overall_acc_ci95`
* `results/tables/{subsets,empties,stress,ablation,counting,latency}.{csv,md,tex}`
* Failure-case comparison: `results/figures/failure_<system>_<type>.jpg` (seed-sampled grids with GT/pred captions),
  `before_after_examples.jpg` (seeded random clips the baseline got wrong and the improved system got right), and the demo gallery.

## Troubleshooting
* *Session died* → rerun the command; finished clips are skipped (errors are retried).
* *`conf_tau is null`* → run the cache steps then `tune_tau`. *`p2` raises about cues* → fill `configs/morphology_cues.yaml`.
* *Bucket unreachable* → `fetch_frames` prints a manual `gsutil` fallback. *Detector weights unreachable* (zenodo.org) → `load_detector` falls back to OWLv2.
* *Out of memory* → set `load_4bit: true` / the 3B model, lower `max_pixels` in `configs/baseline.yaml`.
* Reduce `sizes` in `configs/data.yaml` **before** step 3 if throughput is too low — never after seeing results.

## Citations / licence
Deng et al., *Real-Wild-VLM: Prompting Large Vision-Language Models for Wildlife Recognition in Camera-Trap Videos*, CVPRW 2026.
Wasmuht et al., *The SA-FARI Dataset: Segment Anything in Footage of Animals for Recognition and Identification*, CVPR 2026
(data: CC-BY-NC 4.0; HF `facebook/SA-FARI`, media in public bucket `cxl-public-camera-trap`). Qwen2.5-VL (Alibaba),
MegaDetector / PytorchWildlife, OWLv2 (Google), OpenCV, marimo. Cite any field guide used for morphology cues.

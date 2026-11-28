# MOLAB RUNBOOK — what to open, what to click, in order

Notebooks live in `notebooks/` (marimo). Each one is a thin wrapper: pick options → press the **run button** → read the output box.
Nothing heavy runs until you press a button. Every run is **resumable**: if the session dies, reopen the notebook and press the same button again.
Any step can also be run from a terminal (command in the "CLI" column), if your molab session has one.

> I could not test molab itself (no account/GPU here). Button names below are the ones in the notebooks; molab menu names may differ slightly.
> Anything marked 🧑 is a step only you can do.

---
## PART 0 — One-time setup (≈ 20 min)
1. Push the `cv-wildlife/` folder to a **GitHub repo** (repo root = this folder's contents).
2. molab → **New notebook → Mirror from GitHub** → choose the repo → open `notebooks/01_data.py`. Switch the runtime to a **GPU** (needed from Part 2; Part 1 works on CPU).
3. Add secret/env **`HF_TOKEN`** (your Hugging Face token). Set **`DATA_ROOT`** to the persistent/workspace storage path (so frames survive restarts).
4. Environment check — CLI: `python scripts/00_env_check.py`. (No terminal? run it in any notebook cell: `import subprocess; print(subprocess.run(["python","scripts/00_env_check.py"],capture_output=True,text=True).stdout)`.)
   Write down: **GPU name / VRAM** and the **recommended VLM** it prints.
   * ≥40 GB → keep `configs/baseline.yaml` as is but set `load_4bit: false`.
   * 16–24 GB → keep as is (7B, 4-bit).
   * <16 GB → set `model_id` to the 3B model in `configs/baseline.yaml` (mention in report).
5. If `PytorchWildlife`/`torch` aren't installed, the notebook's `/// script` header should install them; otherwise `pip install -r requirements.txt`.

**Checkpoint 0:** GPU known, `00_env_check` shows PASS for HF Hub, GCS bucket, zenodo.org.

---
## PART 1 — Data · notebook `01_data.py`  (Day 1, ≈ 1.5–2 h)
Use the **step** dropdown, press **Run step**, read the output. Leave `--smoke` **unticked**.

| # | step (dropdown) | limit | what you should see |
|---|---|---|---|
| 1 | `fetch_annotations` | – | schema summary; `file_names` like `sa_fari_000000/00000.jpg` |
| 2 | `build_manifest` | – | counts table (dev 60 / eval 200 animal clips), species list, "site-disjoint: OK", hash |
| 3a | `fetch_frames` | **5** | 5 clips fetched, a few MB, "download backend used: https" |
| 3b | `fetch_frames` | **0** (all) | ~260 clips, ~1 GB, 20–60 min. Re-press if it stops. |
| 4 | `make_empties` | – | empties per split/kind; contact sheets listed. Sheets also appear at the bottom of the notebook |
| 4b | 🧑 **review** | | look at the contact-sheet images; write the clip IDs that contain an animal/body part (or are doubtful) into the **"clip IDs to REJECT"** box (one per line; leave empty to approve all); then step `review_empties` |
| 5 | `make_stress` | – | 150 degraded clips (50 × 3) |
| 6 | `pack_eval` | – | "integrity: OK" + a stats block → **paste into `DATASET.md`** |
| 6b | `sync_hf_push` | – | type your HF repo `user/cv-wildlife-pack` in the box first; backs up frames/manifest |

*If frames are too slow/big:* lower `sizes` in `configs/data.yaml` **before step 3** (e.g. `eval_animal: 120`, `stress_per_degradation: 30`). Never change sizes after seeing results.
**Checkpoint 1:** `pack_eval` says OK; backup pushed.

---
## PART 2 — Baseline · notebook `02_baseline.py`  (Day 1, ≈ 3–4 GPU h total)
Settings row: **prompt**, **set**, **small dev model**, **--mock**, **--limit**. Press **Run baseline**. Bottom of the page shows latency (s/call) and parse-ok rate.

| # | prompt | set | dev model | limit | purpose |
|---|---|---|---|---|---|
| 1 | `base` | `dev` | ✅ | 20 | **speed test** → note s/call. Total GPU time ≈ (#clips × 3 prompts + improved calls) × s/call. If > ~6 h, shrink sizes (Part 1 note) |
| 2 | `base` | `dev` | ❌ (final model) | 0 | DEV run for confusion pairs |
| 3 | – | – | – | – | press **Derive confusions** → top-5 confused pairs |
| 3b | 🧑 | | | | edit `configs/morphology_cues.yaml`: one `{a, b, cue}` per pair, from a **cited** field guide (keep citations for the report). Commit/save the file so the notebook sees it |
| 4 | `base` | `eval_all` | ❌ | 0 | ~ 400+ clips |
| 5 | `p1` | `eval_all` | ❌ | 0 | |
| 6 | `p2` | `eval_all` | ❌ | 0 | refuses with a clear error if cues are empty |
Optional sanity run at any time: tick **--mock** (CPU, fake model).

**Checkpoint 2:** three files `results/baseline_{base,p1,p2}_eval_all.jsonl`; parse-ok rate looks sane (>90 %). Push results (`sync_hf_push` in 01_data, or CLI `python scripts/sync_hf.py push --repo ...`).

---
## PART 3 — Failure analysis · notebook `03_failure_analysis.py`  (≈ 10 min)
Systems = `base, p1, p2` → **Run failure analysis**. You get tables (paper metrics, non-empty bias, subset breakdown, size quartiles) and image grids of **randomly sampled** failures. Skim them and write root-cause hypotheses for the report (§6).
**Checkpoint 3:** `results/tables/failure_*.csv` and `results/figures/failure_*` exist. 🎯 End of Day 1.

---
## PART 4 — Improved system · notebook `04_improved.py`  (Day 2, ≈ 3–4 GPU h)
Use the **action** dropdown + **Run** button, in this exact order:

| # | action | set | notes |
|---|---|---|---|
| 1 | `cache none/0` | – | detector over all clips (20–40 min total for the 3 caches). If MegaDetector weights can't download, it auto-falls back to OWLv2 (slower) |
| 2 | `cache clahe/0` | – | |
| 3 | `cache clahe/1` | – | adds tiled-detection boxes |
| 4 | `tune_tau` | – | uses **DEV only**; writes `conf_tau`/`conf_low` into `configs/improved.yaml`; plot shown below. Needs approved DEV empties |
| 5–9 | `run I1` … `run I5` | `eval_all` | one at a time, in order. Tick **--allow-p1-fallback** only if you skipped the cues (then say so in the report) |
(Ladder: I1 gate · I2 +crops/tracking · I3 +CLAHE · I4 +tiled re-check · I5 +counting.)

**Checkpoint 4:** `results/improved_I1…I5_eval_all.jsonl` exist; push results to HF.

---
## PART 5 — Tables & figures · notebook `05_ablation_eval.py`  (≈ 5 min)
Press **Make tables + figures**. Tabs show: baseline_main, subsets, empties, stress, ablation, counting, latency; figures below. These are the numbers for report §9.
Also run the demo cache — CLI `python -m src.improved.run_improved --render-demo` (or in 04_improved nothing is needed if you have no terminal: use a cell `from src.improved.run_improved import render_demo; render_demo()`).
**Checkpoint 5:** `results/tables/*.csv|md|tex`, `results/figures/*.png`, `results/demo_cache/index.json`.

---
## PART 6 — Demo · notebook `06_demo_app.py`  (≈ 30 min incl. rehearsal)
Open in **app view** (or `marimo run notebooks/06_demo_app.py` locally). Mode **Cached** = works with a cold GPU (do this first). **Live GPU** → pick a clip or upload a zip of frames → **Run live**; if models can't load it shows a warning and stays on cached. Rehearse both modes twice before 4 Dec; screen-record a 2-min backup.
The demo gallery includes clips the improved system still gets wrong — keep them, that's the honest part.

---
## PART 7 — Docs & submission
1. Fill the `TODO` items in `DATASET.md` (licence text from the dataset card, night-threshold check on ~20 DEV clips, review protocol, stats block).
2. Write the report from `report/outline.md` using the generated tables/figures; report negative results too. Cite every paper/model/tool.
3. `git add -A && git commit && git push`; push results to the HF repo.
4. Submit: code 2 Dec · report 3 Dec · slides + live demo 4 Dec.

## If something breaks
| Symptom | Fix |
|---|---|
| Session died / idle shutdown (90 min) | reopen, press the same button — finished clips are skipped |
| `conf_tau is null` | run Part 4 steps 1–4 first |
| `morphology cues empty` (p2 / improved) | do Part 2 step 3b (or tick `--allow-p1-fallback` for improved) |
| "bucket probe failed" | the output prints a manual `gsutil` fallback; or retry later |
| out of GPU memory | 3B model / `load_4bit: true` / lower `max_pixels` in `configs/baseline.yaml` |
| `ROOT`/import errors in a notebook | first cell: `mo.notebook_dir().parent` must be the repo root; adjust that one line |
| no empties in tune_tau | you skipped step 4b — approve empties first |

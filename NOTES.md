# NOTES — known unknowns, what was verified, decisions

Legend: **VERIFIED** = checked against the real public resource / installed source in this build session;
**OPEN** = could not be checked without a GPU / molab and must be confirmed by the human on the first run.

## Spec §8 unknowns
1. **`videos[].file_names` format — VERIFIED** (real `sa_fari_test_ext.json`, 56 MB): `"sa_fari_000000/00000.jpg"` → bucket object
   `sa_fari/sa_fari_test/JPEGImages_6fps/sa_fari_000000/00000.jpg`. `object_name()` also handles bare names and full prefixes.
   Note `video_name` index ≠ `video_id` (e.g. id 537 → `sa_fari_000538`); we always go through `file_names`.
2. **Bucket reachable over plain HTTPS — VERIFIED from the build machine** (JSON listing + frame download worked; 2 real clips fetched,
   ≈ 4 MB/clip → ≈ 1 GB for 260 clips). **OPEN:** reachability from molab (code degrades to gcsfs → gsutil and prints manual instructions).
3. **PytorchWildlife API — VERIFIED from the 1.3.1 wheel source (not executed):** `detection.MegaDetectorV6(device, pretrained, version='MDV6-yolov10-c')`,
   `single_image_detection(ndarray, det_conf_thres)` → `{'detections': supervision.Detections}`; class ids 0 animal / 1 person / 2 vehicle; weights from zenodo.org
   (probed by `00_env_check.py`). **OPEN:** runtime behaviour on molab; OWLv2 post-processing call (`post_process_grounded_object_detection` vs `..._object_detection`) is guarded but unverified.
4. **Qwen2.5-VL loading / 4-bit — OPEN** (no torch/GPU here). Isolated in `QwenVL` (`src/common/vlm.py`): `Qwen2_5_VLForConditionalGeneration`, `AutoProcessor(min_pixels, max_pixels)`, `{"type":"image"}` placeholders + PIL images, `BitsAndBytesConfig`. If the installed transformers rejects `torch_dtype`, switch to `dtype`.
5. **`mo.notebook_dir()` in molab's GitHub mirror — OPEN.** Notebooks were executed locally as scripts (`python notebooks/0X.py`, no errors; button-gated cells stay idle). If `notebook_dir()` is wrong on molab, change the `ROOT` line in the first cell.
6. **Absent frames in `bboxes` — VERIFIED:** `None` (no empty lists in the file); code handles both. `segmentations` are compressed RLE strings (needs `pycocotools`; otherwise bbox-mask fallback in `make_empties`).

## Other facts found in the real annotation file (all VERIFIED)
* 833 videos, 1083 annotations (= masklets), 836 positive / 1486 negative `video_np_pairs`, 92 `location_id` values; **some `location_id` and `video_creation_datetime` are NaN** → missing site = its own pseudo-site, missing hour = −1.
* `categories` has 51 248 entries (global noun-phrase vocabulary); category `name` == annotation `noun_phrase` (no mismatches). Species label = category name.
* `facebook/SA-FARI` is **manually gated** (HTTP 401 without access); the ungated mirror `ml-resources/SA-FARI` serves the same file → `fetch_annotations` tries both.
* With the shipped config the real file yields exactly 60 DEV + 200 EVAL clips, site-disjoint, all 20 species in EVAL (run on the real JSON; manifest hash deterministic across runs).
* Real clips contain long zero-box stretches (24–30 kept frames), so *natural* empties will often be plentiful — but see the label-noise caveat: human review of empties is mandatory.

## What was run here
`pytest -q` (CPU, no network) and `make smoke` (mock VLM + dummy detector on a fabricated 12-video fixture) pass.
Real-data checks done here: `build_manifest` on the real JSON, `fetch_frames --limit 2` over the network, `make_empties` helpers on 2 real clips.
**Nothing GPU-related (Qwen, MegaDetector, OWLv2) was run; no results or numbers exist.**

## Deviations / decisions (disclose in the report where relevant)
* Fixture has 12 fake videos (not 6) so that DEV/EVAL/stress/empties are all non-trivial in smoke mode.
* `fetch_frames` downloads only the kept (every 2nd) 6 fps frames instead of all frames then discarding half — same result, half the traffic; `idx6.json` keeps the 6 fps index.
* Natural empties need ≥ 6 consecutive 6 fps frames (spec) → possibly < 10 kept frames; `pack_eval` accepts ≥ 3 for `natural` empties, ≥ 10 otherwise; `sampling` clamps indices when T < N.
* Empties approval is stored at `$DATA_ROOT/empties_approved.txt`; without it, empties are excluded (baseline logs a warning).
* Species list is frozen in `$DATA_ROOT/species.json` (written by `build_manifest`; print it and paste into the report).
* `improved` falls back to prompt **p1** if the morphology cues are empty, but only in mock mode or with `--allow-p1-fallback` (records `prompt_used`); otherwise it refuses so that p2 is never silently skipped.
* Count: I1–I4 report `max boxes in any frame`; I5 reports the number of confirmed tracks (min 1 when the gate fired). EMPTY votes from the VLM are ignored unless every track says EMPTY.
* Metric conventions (docstring of `src/eval/metrics.py`): Acc over non-EMPTY answers on animal clips; invalid/parse-error answers count as non-EMPTY and wrong; M-Acc = macro over species; H-Cov over animal clips.
* Eval rows with `has_person=True` are dropped from analysis. Tie-break in `tune_tau`: smallest τ with max DEV F1.
* Extra helper files beyond the §3 tree: `src/common/nb.py` (notebook CLI runner), `scripts/__init__.py`, `tests/conftest.py`.

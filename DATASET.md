# DATASET.md  (numeric fields `TODO(auto)` are filled from `python -m src.data.pack_eval`)

## 1. Sources
* **SA-FARI** (Wasmuht et al., CVPR 2026) — camera-trap videos with masklets and species noun-phrases, collected by Meta × Conservation X Labs.
  * Annotations: HF dataset `facebook/SA-FARI` (manually gated) / ungated mirror `ml-resources/SA-FARI`, file `annotation/sa_fari_test_ext.json` (v1.1, 2025-10-10; 833 videos, 1083 masklets).
  * Media: public GCS bucket `cxl-public-camera-trap`, prefix `sa_fari/sa_fari_test/JPEGImages_6fps/<video>/NNNNN.jpg` (frames the annotation indices refer to).
  * **Licence:** the dataset card states *CC-BY-NC 4.0* (the mirror's card additionally says "SAM License; license unchanged").
    TODO(human): paste the exact licence text from the `facebook/SA-FARI` card/`LICENSE` before submission. Non-commercial coursework use.
* No training data is used (zero-shot VLM + a single tuned detector threshold). Pretrained models: Qwen2.5-VL, MegaDetector V6 (PytorchWildlife), OWLv2.

## 2. Size and format — TODO(auto)
Clips: TODO(auto) · frames MB: TODO(auto) · layout `eval_pack/frames/<clip_id>/NNNN.jpg` + `idx6.json` (6 fps index of each kept frame) + `meta.json`;
`manifest.csv`, `gt.json`, `species.json`.

## 3. Preprocessing
Every 2nd 6 fps frame (3 fps stream), longest side ≤ 768 px, JPEG q90. Only the needed frames are downloaded (no full videos, no train split).

## 4. Splits and curated edge cases (rules fixed before any model output)
* 20 species = most frequent positive species in the test split; only videos whose **all** positive species ⊂ these 20 are eligible.
* **DEV / EVAL are disjoint camera sites** (`location_id`; seeded, stratified so EVAL covers the species where possible). DEV (≈25 % of sites) is used only for τ, confusion pairs and debugging. Videos without `location_id` are treated as their own site.
* Sizes: DEV 60 + 20 empties; EVAL-A 200 animal clips; EVAL-B 60 empties; EVAL-C 50 clips × 3 degradations (see `configs/data.yaml`; seed 1337).
* Flags (computed from annotations, thresholds over all 833 test videos):
  * `small`/`large`: per-video mean masklet area/(H·W) below the 25th / above the 75th percentile (as in the paper);
  * `challenging`: any masklet with mean consecutive-frame **bbox** IoU < 0.7 (*proxy* for the paper's mask IoU) **or** ≥ 2 present→absent→present gaps (*proxy* for occlusion events);
  * `multi`: ≥ 2 masklets;
  * `night`: **proxy** — mean HSV saturation of the kept frames < 0.08 (IR frames are near-grayscale). TODO(human): validate the threshold on ~20 DEV clips by contact sheet and record it in `configs/data.yaml`.
* Per-clip GT: species set, `n_masklets` (count), per-frame box count at 6 fps. Correct = predicted species ∈ GT set.

## 5. Empty clips (EVAL-B / DEV) — constructed, not found in SA-FARI
Every SA-FARI video contains ≥ 1 animal. Kinds: **natural** (≥ 6 consecutive 6 fps frames with zero annotated boxes), **bgcrop** (a window that never overlaps any 10 %-dilated GT box over the whole clip, resized back up), **inpainted** (`cv2.inpaint` Telea over dilated GT masks; synthetic — results are reported with and without them).
*Label-noise caveat:* annotators excluded very blurred/indistinct animals, so "no annotation" ≠ guaranteed empty. **Every empty clip is reviewed by a human** (`scripts/review_empties.py`); only approved IDs (`empties_approved.txt`) are evaluated.
Verification protocol: TODO(human) — who reviewed, how many rejected per kind.

## 6. Synthetic degradations (EVAL-C)
Seeded per (clip, degradation, frame): low-light (gamma ≈ 2.2, ×0.35, Gaussian + Poisson-like noise), motion blur (random angle, 15–31 px), low-res (÷4 then bicubic up, JPEG q≈35).

## 7. Ethics / legal
Sites are anonymised; humans are not the target. If the detector finds a **person** the clip is flagged `has_person` and excluded from species analysis. No redistribution of frames beyond the licence — the repo ships manifests, scripts and download instructions; the private HF backup is for the team only.

## Statistics block
TODO(auto): paste the output of `python -m src.data.pack_eval`.

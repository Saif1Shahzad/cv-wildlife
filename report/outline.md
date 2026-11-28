# Report outline (matches the project guidelines, 12 sections)

1. **Abstract** — problem, baseline, improvement, headline numbers (from `results/tables`), honest caveats.
2. **Introduction & problem definition** — project statement; why empties/night/small animals/counting matter.
3. **Literature review** — Real-Wild-VLM, SA-FARI, MegaDetector/PytorchWildlife, OWLv2, WildCLIP/WildMatch, SAM 2/3, trackers; paraphrase, cite.
4. **Baseline methodology & architecture** — segment-uniform sampling (N=10), prompts base/p1/p2, output format, decoding; deviations (model, 512 px).
5. **Dataset** — SA-FARI substitution (state openly), site-disjoint DEV/EVAL, flags and their proxies, constructed empties + review, degradations (`DATASET.md`).
6. **Failure analysis** — paper metrics, non-empty bias, subset breakdown, confusion pairs, size quartiles, *seed-sampled* failure grids, root-cause hypotheses checked on slices.
7. **Proposed solution** — rationale per component (gate, crops, CLAHE, tiling, tracker/counting), hypotheses H1–H5.
8. **Implementation details** — models, configs, GPU/VRAM, τ tuning on DEV, p2 cue sources, resumability, reproducibility.
9. **Experiments & results** — baseline vs improved on A/B/C and subsets, ablation ladder I1–I5, counting (MAE/exact/r), latency & VLM calls, CIs; report negative results.
10. **Discussion, trade-offs, limitations** — aerial/UAV not covered, bbox/saturation proxies, synthetic/inpainted empties, label noise, small eval, single model/seed.
11. **Conclusion & future work** — negative species-verification pairs, larger models, real UAV data.
12. **References** — every paper, dataset, model, tool and field-guide source.

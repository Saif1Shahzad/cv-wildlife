# Convenience targets. PY can be overridden:  make smoke PY=~/.venvs/cvw/bin/python
PY ?= python
CFG_D = configs/data.yaml
CFG_B = configs/baseline.yaml
CFG_I = configs/improved.yaml

.PHONY: env data baseline-dev baseline confusions fail improved eval test smoke clean-smoke

env:
	$(PY) scripts/00_env_check.py

data:
	$(PY) -m src.data.fetch_annotations --config $(CFG_D)
	$(PY) -m src.data.build_manifest --config $(CFG_D)
	$(PY) -m src.data.fetch_frames --config $(CFG_D)
	$(PY) -m src.data.make_empties --config $(CFG_D)
	@echo ">>> HUMAN STEP 4b: review \$$DATA_ROOT/review/*.jpg, then: python scripts/review_empties.py --reject-file bad_ids.txt"
	@echo ">>> then: make stress-and-pack  (make_stress + pack_eval)"

stress-and-pack:
	$(PY) -m src.data.make_stress --config $(CFG_D)
	$(PY) -m src.data.pack_eval

baseline-dev:
	$(PY) -m src.baseline.run_baseline --prompt base --set dev --dev-model --limit 20

baseline:
	for p in base p1 p2; do $(PY) -m src.baseline.run_baseline --prompt $$p --set eval_all || exit 1; done

confusions:
	$(PY) -m src.baseline.derive_confusions

fail:
	$(PY) -m src.eval.failure_analysis --systems base p1 p2

improved:
	$(PY) -m src.improved.cache_detections --set all --enh none --tiles 0
	$(PY) -m src.improved.cache_detections --set all --enh clahe --tiles 0
	$(PY) -m src.improved.cache_detections --set all --enh clahe --tiles 1
	$(PY) -m src.improved.cache_detections tune_tau
	for v in I1 I2 I3 I4 I5; do $(PY) -m src.improved.run_improved --variant $$v --set eval_all || exit 1; done

eval:
	$(PY) -m src.eval.make_tables
	$(PY) -m src.eval.make_figures
	$(PY) -m src.improved.run_improved --render-demo

test:
	$(PY) -m pytest -q

# Full mock pipeline on fabricated data: CPU only, no network, writes under .smoke/
SMK = DATA_ROOT="$(CURDIR)/.smoke/data" RESULTS_DIR="$(CURDIR)/.smoke/results"
SC  = .smoke/configs
smoke: clean-smoke
	mkdir -p .smoke && cp -r configs $(SC)
	$(SMK) $(PY) -m src.data.fetch_annotations --config $(SC)/data.yaml --smoke
	$(SMK) $(PY) -m src.data.build_manifest --config $(SC)/data.yaml --smoke
	$(SMK) $(PY) -m src.data.fetch_frames --config $(SC)/data.yaml --smoke
	$(SMK) $(PY) -m src.data.make_empties --config $(SC)/data.yaml --smoke
	$(SMK) $(PY) scripts/review_empties.py --approve-all
	$(SMK) $(PY) -m src.data.make_stress --config $(SC)/data.yaml --smoke
	$(SMK) $(PY) -m src.data.pack_eval
	for p in base p1; do $(SMK) $(PY) -m src.baseline.run_baseline --prompt $$p --set eval_all --smoke --limit 40 --config $(SC)/baseline.yaml --data-config $(SC)/data.yaml || exit 1; done
	$(SMK) $(PY) -m src.baseline.run_baseline --prompt base --set dev --smoke --limit 40 --config $(SC)/baseline.yaml --data-config $(SC)/data.yaml
	$(SMK) $(PY) -m src.baseline.derive_confusions
	$(SMK) $(PY) -m src.eval.failure_analysis --systems base p1 --smoke --data-config $(SC)/data.yaml
	for c in "none 0" "clahe 0" "clahe 1"; do set -- $$c; $(SMK) $(PY) -m src.improved.cache_detections --config $(SC)/improved.yaml --set all --enh $$1 --tiles $$2 --smoke || exit 1; done
	$(SMK) $(PY) -m src.improved.cache_detections tune_tau --config $(SC)/improved.yaml --smoke
	for v in I1 I2 I3 I4 I5; do $(SMK) $(PY) -m src.improved.run_improved --variant $$v --set eval_all --smoke --limit 40 --config $(SC)/improved.yaml --baseline-config $(SC)/baseline.yaml || exit 1; done
	$(SMK) $(PY) -m src.eval.make_tables --smoke --boot 50
	$(SMK) $(PY) -m src.eval.make_figures --smoke --data-config $(SC)/data.yaml
	$(SMK) $(PY) -m src.improved.run_improved --render-demo
	@echo "smoke OK -> .smoke/results/tables"

clean-smoke:
	rm -rf .smoke

PY ?= python
PROFILE ?= smoke

.PHONY: setup test smoke full figures readme verify clean

setup:
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev]"
	pre-commit install

test:
	$(PY) -m pytest -q

smoke:
	$(PY) scripts/00_setup_data.py --profile smoke
	$(PY) scripts/01_lindblad_spectra.py --profile smoke
	$(PY) scripts/02_cat_scaling.py --profile smoke
	$(PY) scripts/03_bifurcation_normal_forms.py --profile smoke
	$(PY) scripts/04_vdp_hopf.py --profile smoke
	$(PY) scripts/05_surface_code_threshold.py --profile smoke
	$(PY) scripts/06_correlated_noise.py --profile smoke
	$(PY) scripts/07_cat_repetition_threshold.py --profile smoke
	$(PY) scripts/08_hardware_noise.py --profile smoke
	$(PY) scripts/13_leakage_threshold.py --profile smoke
	$(PY) scripts/14_noise_axis_thresholds.py --profile smoke
	$(PY) scripts/15_combined_noise.py --profile smoke

full:
	$(PY) scripts/00_setup_data.py --profile full
	$(PY) scripts/01_lindblad_spectra.py --profile full
	$(PY) scripts/02_cat_scaling.py --profile full
	$(PY) scripts/03_bifurcation_normal_forms.py --profile full
	$(PY) scripts/04_vdp_hopf.py --profile full
	$(PY) scripts/05_surface_code_threshold.py --profile full
	$(PY) scripts/06_correlated_noise.py --profile full
	$(PY) scripts/07_cat_repetition_threshold.py --profile full
	$(PY) scripts/08_hardware_noise.py --profile full
	$(PY) scripts/13_leakage_threshold.py --profile full
	$(PY) scripts/14_noise_axis_thresholds.py --profile full
	$(PY) scripts/15_combined_noise.py --profile full
	$(PY) scripts/09_train_decoder.py --profile full
	$(PY) scripts/10_train_surrogate.py --profile full
	$(PY) scripts/11_train_classifier_gan.py --profile full
	$(MAKE) figures readme verify

figures:
	$(PY) -m bifqec.viz.plots --all

readme:
	$(PY) scripts/12_make_readme_tables.py

verify:
	$(PY) verify_repo.py

clean:
	rm -rf results/figures results/tables results/models results/logs results/metadata
	find . -name __pycache__ -type d -exec rm -rf {} +

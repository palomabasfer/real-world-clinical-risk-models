PY ?= python
export PYTHONPATH := src

.PHONY: install data benchmark report app test lint smoke clean

install:
	$(PY) -m pip install -e ".[app,dev]"

data:  ## download Diabetes 130-US hospitals (about 3 MB zip) and NCCTG lung data, checksum-verified
	$(PY) -c "from clinical_risk.data.download import download_readmission, download_survival; download_readmission('data/raw'); download_survival('data/raw')"

benchmark:  ## both experiments; about 10 minutes on a laptop CPU, resumable
	$(PY) scripts/run_benchmark.py

report:  ## tables, figures and the README results block
	$(PY) scripts/make_report.py

app:
	$(PY) -m clinical_risk.app

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:  ## whole pipeline on invented toy tables: no download
	$(PY) scripts/smoke.py

clean:
	rm -rf results/smoke .pytest_cache .ruff_cache

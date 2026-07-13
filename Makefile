PY=.venv/bin/python
PYTEST=.venv/bin/pytest

.PHONY: test data klines validate features baselines modeling all
test:
	$(PYTEST)

data:
	PYTHONPATH=. $(PY) scripts/build_klines_dataset.py

klines: data

validate:
	$(PY) -m src.validate

features:
	PYTHONPATH=. $(PY) scripts/build_features_labels.py

baselines:
	PYTHONPATH=. $(PY) scripts/run_baselines.py

modeling:
	PYTHONPATH=. $(PY) scripts/run_modeling.py

all: test data

PY=.venv/bin/python
PYTEST=.venv/bin/pytest

.PHONY: test data klines validate all
test:
	$(PYTEST)

data:
	PYTHONPATH=. $(PY) scripts/build_klines_dataset.py

klines: data

validate:
	$(PY) -m src.validate

all: test data

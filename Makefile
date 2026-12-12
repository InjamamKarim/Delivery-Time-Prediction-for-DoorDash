.PHONY: eda train test app notebooks all

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit

eda:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m src.eda

train:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m src.train

test:
	MPLCONFIGDIR=/tmp/mpl $(PYTEST) -v

app:
	$(STREAMLIT) run app/streamlit_app.py

all: eda train test

PYTHON ?= python
.PHONY: all data study charts report test

all: data
	$(MAKE) study
	$(MAKE) report
	$(MAKE) test

data:
	$(PYTHON) fetch.py

study:
	$(PYTHON) research.py
	$(PYTHON) diagnostics.py
	$(PYTHON) sensitivity.py

charts:
	$(PYTHON) figures.py

report: charts
	cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode report.tex

test:
	$(PYTHON) -m unittest discover -s tests -v

PYTHON ?= python3
SOURCE_DATE_EPOCH ?= 0
FORCE_SOURCE_DATE ?= 1
LATEX_ENV = SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=$(FORCE_SOURCE_DATE)

.PHONY: analysis paper manuscript test lint format check ci ci-docker

analysis:
	SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) $(PYTHON) -m scripts.analyze --prepare

paper: analysis
	$(MAKE) manuscript

manuscript:
	cd ms && $(LATEX_ENV) pdflatex -interaction=nonstopmode -halt-on-error main.tex
	cd ms && bibtex main
	cd ms && $(LATEX_ENV) pdflatex -interaction=nonstopmode -halt-on-error main.tex
	cd ms && $(LATEX_ENV) pdflatex -interaction=nonstopmode -halt-on-error main.tex

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m black --check scripts tests
	$(PYTHON) -m isort --check-only scripts tests
	$(PYTHON) -m flake8 scripts tests
	$(PYTHON) -m ruff check scripts tests

format:
	$(PYTHON) -m isort scripts tests
	$(PYTHON) -m black scripts tests
	$(PYTHON) -m ruff check --fix scripts tests

check: lint test

ci: check

ci-docker:
	docker run --rm -v "$(CURDIR):/work" -w /work python:3.13 sh -c "python -m pip install --disable-pip-version-check -e '.[dev]' && make ci"

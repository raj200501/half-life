# half-life developer commands (section 10.1 step 7 of docs/BUILD_BRIEF.md).

SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
RUN := $(UV) run --frozen --quiet
PY ?= python3
COV_JSON ?= .cache/coverage.json
DEMO_OUT ?= .cache/demo_output.txt

TARGETS := setup doctor test lint typecheck ci demo prereg-verify claimcheck freshness \
	citecheck secrets-scan budget review report reproduce ship-check
.PHONY: help setup-local subject-env report-check guard-demo verify-pins $(TARGETS)

help:
	@echo "half-life: make <target>"
	@echo ""
	@echo "Try it"
	@echo "  setup          install the locked dependencies into .venv (uv sync --frozen)"
	@echo "  demo           replay hand-written agent replies offline; diff against the golden output"
	@echo "  guard-demo     watch halflife-guard decide sample Claude Code tool calls (offline)"
	@echo "  report         rewrite the figures, the generated parts of README.md and docs/REPORT.md,"
	@echo "                 and artifacts/claims.json, from the banked artifacts"
	@echo ""
	@echo "Develop"
	@echo "  ci             lint, typecheck, test, demo (CI runs this on Python 3.11 and 3.12)"
	@echo "  lint           ruff check and ruff format --check"
	@echo "  typecheck      mypy --strict on src/halflife"
	@echo "  test           pytest with coverage (fails under 85%)"
	@echo "  doctor         report Docker, GPU, RAM, disk, the claude CLI and billing guard, sandboxes"
	@echo "  setup-local    add the llama.cpp backend for running local models"
	@echo "  subject-env    Python 3.12 with pytest only, for sandboxed subject commands"
	@echo "                 (docs/E2_RUNBOOK.md)"
	@echo ""
	@echo "Integrity checks"
	@echo "  claimcheck     every result number in README.md, docs/REPORT.md, and outbound/ traced"
	@echo "                 to an artifact"
	@echo "  freshness      re-derive each declared artifact from its inputs; re-check every claim in use"
	@echo "  report-check   list anything make report would change (stale figures or text)"
	@echo "  prereg-verify  preregistrations unchanged since they were frozen; amendments in order"
	@echo "  verify-pins    analysis code, designs, and plans match the E1 preregistration's pins;"
	@echo "                 src/ and designs/ unchanged since it was frozen (needs full history)"
	@echo "  citecheck      every reference verified (offline, from artifacts/citecheck.json)"
	@echo "  secrets-scan   scan tracked files for secrets"
	@echo "  budget         cash_usd = 0 and every usage cap respected"
	@echo "  review         validate and print the latest independent review"
	@echo "                 (exits 1 until a review of the current commit passes; see STATUS.md)"
	@echo "  reproduce      re-run the study's derivations from the banked raw data, then make report"
	@echo "                 (tools/pilot_compaction.py is separate; make freshness checks its output)"
	@echo "  ship-check     all fourteen ship gates on a fresh clone"
	@echo "                 (exits 1 until the experiment and review gates pass; see STATUS.md)"

setup:
	$(UV) sync --frozen

setup-local:
	$(UV) sync --frozen --extra local

# Python environment for sandboxed subject commands: Python 3.12 and pytest only.
SUBJECT_VENV ?= $(HOME)/.cache/halflife/subject-venv
subject-env:
	$(UV) venv -q --allow-existing $(SUBJECT_VENV) --python 3.12
	$(UV) pip install -q --python $(SUBJECT_VENV)/bin/python "pytest==9.1.1"

doctor:
	@$(RUN) python -m halflife.doctor

test:
	@mkdir -p $(dir $(COV_JSON))
	$(RUN) pytest --cov=halflife --cov-report=term-missing \
		--cov-report=json:$(COV_JSON) --cov-fail-under=85

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck:
	$(RUN) mypy --strict src/halflife

ci: lint typecheck test demo

# halflife-guard deciding sample tool calls on a scratch project (offline, no model).
guard-demo:
	@$(RUN) python examples/guard_demo.py

demo:
	@mkdir -p $(dir $(DEMO_OUT))
	@$(RUN) python -m halflife.demo --out $(DEMO_OUT)
	@diff -u demo/golden_output.txt $(DEMO_OUT) && echo "DEMO: output matches demo/golden_output.txt"

prereg-verify:
	@$(RUN) python -m halflife.integrity.prereg

# The analysis code, designs, and plans against the pins in prereg/0001-e1.md (D-070).
verify-pins:
	@$(RUN) python tools/verify_pins.py

claimcheck:
	@$(RUN) python -m halflife.integrity.claimcheck

freshness:
	@$(RUN) python -m halflife.integrity.freshness

citecheck:
	@$(RUN) python -m halflife.integrity.citecheck

secrets-scan:
	@$(RUN) python -m halflife.secrets_scan .

budget:
	@$(RUN) python -m halflife.budget

review:
	@$(PY) tools/review.py

report:
	@$(RUN) python -m halflife.report

report-check:
	@$(RUN) python -m halflife.report --check

reproduce:
	@$(RUN) python -m halflife.report --reproduce

ship-check:
	@$(PY) tools/ship_check.py

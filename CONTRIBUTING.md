# Contributing

## While E1 runs

E1, the main study, is preregistered in [prereg/0001-e1.md](prereg/0001-e1.md) and has not finished. Every remaining E1 session must run from a commit whose `src/` and `designs/` are identical to the commit that froze that file; gate G7 of `make ship-check` rejects any other session. Until E1's last planned session has run and been banked (`artifacts/e1/sessions.jsonl` committed):

- Changes under `src/` and `designs/` wait on a branch. This includes fixes to the mitigation kit (`src/halflife/kit/`) and new bench templates (`src/halflife/bench/templates/`).
- `tools/round_robin.py` and `tools/checkpoint_runs.py` are part of the E1 procedure (docs/E1_RUNBOOK.md), so they stay as they are too.
- Documentation, examples, tests, the other tools, and CI can change.
- A defect found in `src/` is recorded in DECISIONS.md. If it affects E1, it also goes in a dated amendment under `prereg/`, committed before any data it affects ([prereg/README.md](prereg/README.md)).

`make verify-pins` checks a checkout against the preregistration: the analysis code, the designs, and the plans regenerated from them must match the pins in prereg/0001-e1.md, and `src/`, `designs/`, and the preregistration must be unchanged since the commit that froze it.

## Setup

Needs git, GNU make, and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # uv sync --frozen into .venv
make help      # every target, grouped
make doctor    # what this machine can run
make ci        # lint, typecheck, tests with coverage, offline demo
```

Run one test file (without the coverage gate):

```bash
uv run --frozen pytest tests/test_kit_guard.py
```

## Rules for changes

- Python 3.11+, typed (`mypy --strict` clean), formatted with ruff, with docstrings and tests for every public function. `make test` fails if coverage of the `halflife` package (every module under `src/halflife`, lines and branches) falls below 85%.
- Every `type: ignore` carries a reason comment: `# type: ignore[code]  # reason`.
- No result number is typed by hand. Result numbers in README.md, docs/REPORT.md, outbound/, figures, and tables come from banked artifacts under `artifacts/` through committed scripts; `make claimcheck` checks the documents and `make report-check` the figures.
- Confirmatory analyses follow a preregistration in `prereg/` committed before the data. Changes are new dated amendment files; frozen files are never edited.
- Synthetic, procedurally generated, and mock data is labeled as such everywhere.
- Null and negative results are reported with the same prominence as positive ones. Changed or withdrawn claims get a dated entry in CORRECTIONS.md.
- No secrets in files, logs, artifacts, or command lines.
- Plain writing: no hype words and no em dashes.

The pull request template repeats these rules as a checklist.

## Checks

- CI's `ci` job runs `make secrets-scan` and `make ci` on Python 3.11 and 3.12. `tools/prepush_ci.sh` runs `make ci` on a fresh clone of HEAD, which is what a push sends.
- CI's `integrity` job runs `make claimcheck freshness citecheck report-check budget prereg-verify verify-pins`, then installs this checkout with `uv tool install` and tries each console script.
- `make prereg-verify` and `make verify-pins` need full git history. In a shallow clone, run `git fetch --unshallow` first.
- `make ship-check` checks gates G1 to G14 (section 6 of docs/BUILD_BRIEF.md) on a fresh clone. Four gates fail by design until their work is done: G7 (main study) until E1 is banked, G8 (ecological and placement arms) until E2 and E3 are, G9 (mitigations shipped) until E4 is, and G12 (independent review) until a review of the release commit passes. STATUS.md has the current table. `python tools/ship_check.py --fast` is quicker and does not count.

## Good first contributions

- A `halflife-guard` decision you think is wrong: open an issue with the "halflife-guard decision" form, which asks for the hook input, the rule, and the decision you expected.
- Documentation and examples, checked by running every command you write.
- After E1 is banked: new bench templates (docs/BENCH_GUIDE.md) and kit fixes.

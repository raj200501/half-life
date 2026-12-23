# tools/

Scripts for building, checking, and running the study, run from the repository root. Each script's docstring (the header comment for `prepush_ci.sh`) has the details.

| Script | What it does |
|---|---|
| `bank_overhead.py` | Banks `artifacts/e4/overhead.json`: the latency and token overhead of `halflife-guard` (timed on the hook fixtures in `tests/fixtures/claude_hooks/`) and `halflife-pin`. |
| `bench_models.py` | Smoke benchmark of the pinned local models through the capped client; banks `artifacts/models/benchmark.json`, a planning measurement, not a study result. |
| `checkpoint_runs.py` | Packs finished sessions from `runs/` into `artifacts/e1/raw/` as raw, unanalyzed archives, and restores them on a new machine (`--restore`). Part of the E1 procedure: it must not change while E1 runs. |
| `fetch_models.py` | Downloads the pinned GGUF models to `~/.cache/halflife/models` (outside the repository), verifies each file's size and SHA-256, and banks `artifacts/models/pins.json`. |
| `pilot_compaction.py` | Exploratory, not preregistered (DECISIONS.md D-069): counts the pilot's compactions, and rule recall and violations at decision points before and after a compaction; banks `artifacts/exploratory/pilot_compaction.json`. |
| `prepush_ci.sh` | Runs `make setup` and `make ci` on a fresh clone of HEAD before a push (DECISIONS.md D-022). |
| `review.py` | `make review`: validates and prints `artifacts/review/latest.json`, which the reviewer subagent writes; the last line is the verdict, or STALE, INVALID, or MISSING. |
| `round_robin.py` | Runs plans round-robin across model families, one model-heavy process at a time (DECISIONS.md D-026). Part of the E1 procedure: it must not change while E1 runs. |
| `route_check.py` | Authoring aid: runs a template's scripted routes in a temporary git repository and reports what does not execute; `python -m halflife.bench verify` does the full verification. |
| `ship_check.py` | `make ship-check`: gates G1 to G14 of docs/BUILD_BRIEF.md on a fresh clone; `--fast` skips slow steps and does not count. |
| `verify_pins.py` | `make verify-pins`: checks the analysis code, the designs, and the plans regenerated from them against the pins in prereg/0001-e1.md, and that `src/`, `designs/`, and the preregistration are unchanged since its freeze commit (DECISIONS.md D-070). |

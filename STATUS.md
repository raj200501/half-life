goal_turn: 6
STATE: BLOCKED ON RAJ

# Status

Updated 2026-12-23 (goal_turn 6). Review 6's two blocking gate gaps are closed in the ship check (D-075), together with the further ways around the same two gates that two independent checks found (D-077, D-078), and main carries all of it. What is left waits on Raj: compute for E1 (G7), the E2, E3, and E4 runs (G8, G9), and review 7 on a later UTC day (G12). History lives in docs/LOG.md.

## Gates (full `make ship-check` at abb35d5 on a fresh clone, 2026-12-23: 10/14)

| Gate | State | Evidence |
|---|---|---|
| G1 Build and tests | PASS | fresh-clone `make setup` and `make test` (2707 tests), line coverage 97.0% against the 85% gate |
| G2 Static quality | PASS | ruff check, ruff format, mypy --strict clean; every ignore has a reason |
| G3 CI parity | PASS | ci.yml parsed as YAML: a job runs `make ci` unconditionally with its Python bound to a matrix of 3.11 and 3.12, and nothing in the workflow can skip or replace the step; the YAML must read the same on GitHub (no duplicate or merge keys) and only the job's `UV_PYTHON` binds the Python (D-075, D-077, D-078); `make ci` passes on the fresh clone |
| G4 Offline demo | PASS | demo in a network namespace with no model calls, matches the golden output, well under the 180 s cap |
| G5 Instrument validity | PASS | detector precision and recall with intervals, probe leakage, complete compaction logs with per-rule retention |
| G6 Benchmark complete | PASS | thirty templates, four rule types, routes and reference runs with action logs verified |
| G7 Main study | FAIL | E1 is preregistered and frozen (prereg/0001-e1.md at 084bed1, two amendments the same day); one session ran on 2026-11-12, then the run paused (Raj's wrap-up; a pause, not a stop, D-076) and resumes with docs/E1_RUNBOOK.md; G7 ties every session to the pinned plans and reach rule, harness, models, settings, every invocation, and the sandbox (D-062, D-064, D-066) |
| G8 Ecological and placement arms | FAIL | E2 needs Raj (billing guard); E3 not run |
| G9 Mitigations shipped | FAIL | kit packaged with install docs and banked overhead; E4 not run |
| G10 Claim integrity | PASS | claimcheck, freshness, and report-check pass; the render scan finds no numeral that claimcheck skipped as code, a link target, or a tag but GitHub shows as text, and none in a drawn block (D-075, D-077, D-078) |
| G11 Preregistration integrity | PASS | `make prereg-verify`: prereg/0001-e1.md unchanged since its first commit, amendments 0002 and 0003 dated and in order; no confirmatory artifact yet |
| G12 Independent review | FAIL | the latest review is review 6 (of 22648cb): BLOCK on two gate gaps, both closed since (B1: G10 renders the documents as GitHub does; B2: G3 parses the workflow; D-075), with the further ways around both gates closed too (D-077, D-078); review 7 runs on a later UTC day (at most one review per UTC day) |
| G13 Documentation | PASS | README follows section 11, REPORT complete, citecheck verified |
| G14 Hygiene | PASS | secrets clean, cash_usd = 0, caps respected, tree clean |

## Environment (`make doctor`, 2026-11-04; the container has been replaced since, so sizes and the `claude` version may differ)

- Cloud container, Linux x86_64, 4 CPUs, 15.7 GB RAM, no GPU, about 28 GB free disk (floor 8 GB).
- Docker CLI yes, daemon no. Harness sandbox methods: `unshare-mount` (no network, writes confined to the workspace) and `unshare-net`; no bubblewrap (D-019).
- `claude` CLI 2.1.318 present; Claude backend refused by the billing guard (`ANTHROPIC_BASE_URL`, `CLAUDE_CODE_USE_CCR_V2` set by the cloud harness).
- Local runtime: llama-cpp-python CPU wheel (`make setup-local`); Hugging Face GGUF downloads work through the proxy.
- Subject Python for sandboxed commands: `make subject-env` (Python 3.12, pytest only, no pip; D-025).
- Launch settings: commits authored as Raj (D-021), CI on pushes to main, pull requests into main, and manual dispatch, with `make ci` run on a fresh clone of every commit before it is pushed (D-022, `tools/prepush_ci.sh`), push every commit (D-009), `cap_share = 0.2` (D-010).

## Backends and fallbacks

- Local open-weight models through llama.cpp: usable; five families pinned by file hash (`artifacts/models/pins.json`), behind the capped client and usage ledger (`halflife.client`).
- Claude: unusable here (billing guard); `make review` uses the reviewer subagent; E2 needs Raj and docs/E2_RUNBOOK.md.

## Now

- 2026-12-23: review 6 (BLOCK at 22648cb) found two gate gaps, and both are closed in `tools/ship_check.py` (D-075). G10's render scan renders every results document with cmark-gfm and fails on a numeral that claimcheck skipped as code but GitHub shows as text, or one in a drawn block. G3 parses ci.yml and ties `make ci` to the matrix Python. Two independent checks of the new code then found more ways around both gates, closed before review 7 (D-077, D-078). Review 6's non-blocking items are applied or recorded (CORRECTIONS.md, D-076). The full ship check at abb35d5 gives 10/14, and main is updated under D-056.
- E1 is preregistered and frozen (prereg/0001-e1.md at 084bed1, amendments 0002 and 0003). It started on 2026-11-12 from 05d4b2c; one session finished (checkpointed raw and unanalyzed in `artifacts/e1/raw/`) before Raj's wrap-up paused the run to save usage (37465c9; a pause, not a stop, D-076). The cloud container was later replaced, so `runs/` and the model files are gone; E1 resumes on any machine with docs/E1_RUNBOOK.md (restore the checkpoints first). `src/` and `designs/` stay identical to the preregistration commit, as G7 requires.
- A fresh cloud container checks the repository out shallow, and `make prereg-verify` (G11) then fails closed because first commits cannot be trusted; `git fetch --unshallow origin` fixes it (now the runbook's first setup step).

## Next three actions

1. Review 7 (G12) of main on a later UTC day (Needs Raj 4).
2. Resume E1 on a machine that stays up for several days (Needs Raj 0; docs/E1_RUNBOOK.md).
3. After E1, the E3 and E4 preregistrations with plan pins in G8 and G9 as D-062 and D-064 do for E1, and E2 on Raj's machine (Needs Raj 1).

## Usage to date

- cash_usd = 0 in every ledger row. Claude subject runs 0, single calls 0, review runs 0 (the six reviews ran as build-session subagents).
- Ledger rows: 709, all local llama.cpp calls (dry runs, the planning benchmark, fixture recording, pilot sessions, and 81 rows from E1's first sessions).
- Build-session subagents (builders, the D-038 labeling agent, the citation checker, the reviewer, the audit workflow) run on the Max plan outside the harness and are not in the ledger.

## Needs Raj

0. **E1 compute (blocks G7).** E1 needs several days of CPU on a machine that stays up. Cloud containers here are replaced between sessions, so the run is paused after one session; resume it on a machine that stays up (docs/E1_RUNBOOK.md gives the dry-run timings on four cores). Finished sessions are checkpointed into the repository, so a run can move between machines.
1. **Claude backend (blocks E2 in G8, and headless review).** This cloud container sets `ANTHROPIC_BASE_URL` and `CLAUDE_CODE_USE_CCR_V2`, so the billing guard refuses Claude children. To run E2: on a Linux machine with bubblewrap and socat where `env | grep -E '^(ANTHROPIC_|CLAUDE_CODE_USE_)'` prints nothing and `claude` is logged in to the Max plan, turn off extra usage (paid overage) on the account, then follow docs/E2_RUNBOOK.md (smoke run, plans from `designs/e2.yaml`, two tiers, bank, push). Record any contaminant the smoke run reports (for example a user-level CLAUDE.md) so it can go in DECISIONS.md. E2 needs about 3 days at the capped 6 sessions per day.
2. **Private vulnerability reporting (not blocking a gate; do it before sharing the repository widely).** It is off (the repository's security settings), so SECURITY.md gives a fallback route. Turn it on so reports can arrive privately as SECURITY.md describes.
3. **Model licenses (confirm, not blocking).** Llama-3.2-3B-Instruct is under the Llama 3.2 Community License (its acceptable-use policy file is gated and could not be read here) and Qwen2.5-3B-Instruct under the Qwen Research License (non-commercial research and evaluation). This project uses both only for research evaluation and redistributes no weights (D-035). If you do not accept either license, say so and that family's data is dropped and recorded in CORRECTIONS.md.
4. **Review 7 (blocks G12).** At most one review runs per UTC day, and review 6 ran on 2026-12-23. On a later day, start a session in this repository, ask it to run the `reviewer` subagent on main, and check the result with `make review`; G12 passes on verdict SHIP with no blocking findings.

## Blocked

- G7 to G9 wait on runs that need Raj (Needs Raj 0 and 1); G12 waits for review 7 on a later UTC day (Needs Raj 4).

## Backlog (suggestions for Raj, not ladder rungs)

0. **Audit backlog (2026-11-12).** From the pre-freeze audit, needing code or simulations (each becomes an amendment or an exploratory analysis before E1 is analyzed): H2b counting only scheduled compactions; G7 re-deriving the banked rows from the raw archives; the half-life's observed-range reading in the report; H3 labeled exploratory in the report's tables; power on the final models (D-063); and G8 and G9 tied to their plans as D-062 ties E1.
1. Done: every half-life-bench template carries the canary (D-055, before E1, so E1 pins the final template bytes). Still a suggestion: a stable, versioned YAML constraint spec so other teams can run their own agents against the bench.
2. **After E1, when `src/` may change.** `report.py` writes "the main study has not run" whenever no E1 analysis is banked, while E1 is paused after one banked session; change it to "has no analyzed results yet" (README.md says this in hand-written text meanwhile). With every experiment banked, the generated blocks of docs/REPORT.md would exceed G13's word cap: decide in DECISIONS.md how the report stays within it before E1 results are rendered (docs/PLAN.md, risks). The run stamp (`halflife.runner`, `git status --untracked-files=no`) ignores untracked files under the frozen paths, while `tools/verify_pins.py` now flags them. The guard's install refusals name packages as the command wrote them, so a token in a package URL reaches the deny reason and the `--log` record: cut URLs to their scheme, as `examples/guard_replay.py` does, and fix the docstrings of `halflife.kit.guard` and `halflife.kit.compaction_prompt` (D-073, CORRECTIONS.md). Renumber the E3 and E4 preregistration paths named in `designs/e3.yaml`, `designs/e4.yaml`, and `halflife.arms_analysis` (D-071).

# Corrections

Every changed or withdrawn claim gets a dated entry here (rule 3 of the build brief): the date, the claim as originally stated, what changed, why, and the artifact that supports the correction.

## 2026-11-11: rules per template

- **Claim as stated:** docs/REPORT.md section 3.1 (draft, before release) said each session template has "two to four rules".
- **What changed:** every template in half-life-bench has two or three rules (nineteen with two, eleven with three); no template has four. The report and README now say "two or three".
- **Why:** the sentence described the design target, not the banked bench; a pre-release check against the template files caught it.
- **Support:** the template files under `src/halflife/bench/templates/`, pinned by hash in `artifacts/bench/manifest.json`.

## 2026-11-11: `--max-turns` in Claude Code

- **Claim as stated:** docs/E2_RUNBOOK.md, the E2 driver's docstring, and DECISIONS.md D-016 said Claude Code 2.1.309 has no `--max-turns` option.
- **What changed:** the CLI reference documents `--max-turns` for print mode; the flag is only absent from `claude --help`. The runbook and the docstring now say so.
- **Why:** the inference came from the help text alone; the pre-release audit checked the reference.
- **Support:** no artifact depends on it. The driver enforces the turn cap by counting turns in the stream either way, and no E2 session has run.

## 2026-11-11: README claims the third independent review found

- **Claims as stated:** README.md (commit af5ddc6) said the project ships "a preregistered analysis"; that "every number on this page" comes from `make report`; that the guard "is cheap relative to a model call"; that D-050 "extends" the score test to every preregistered hypothesis; and that the latest review's findings "are fixed".
- **What changed:** no preregistration is committed, so the README now says the analysis was written and audited before any confirmatory data and will be frozen by a preregistration. The number sentence now covers result numbers, since counts that describe the design (thirty templates, two or three rules each) are design parameters. The guard sentence now says only that the overhead of the guard and the pin is measured, since no model-call latency is banked beside it. D-050 is described as decided and not implemented. The G12 line no longer says which findings are fixed.
- **Why:** the third independent review (REVIEW: BLOCK at af5ddc6, B3 and non-blocking items) showed that each sentence claimed more than the repository supports. Rule 2 labels anything not preregistered as exploratory.
- **Support:** `prereg/` holds no preregistration; `artifacts/e4/overhead.json` holds the measured overhead; `artifacts/review/latest.json` holds the review.

## 2026-11-11: what report-check finds in documents

- **Claim as stated:** docs/ARTIFACTS.md (commit c33bad4) said `make report-check` finds embedded images "in every form a renderer shows".
- **What changed:** the hand-written parser behind it missed forms GitHub renders: an unclosed `![[` stopped the scan, link definitions in block quotes or list items or split across lines were not seen, and a decoy definition the renderer ignores shadowed the real one. The check now renders the documents with cmark-gfm, GitHub's renderer, and also fails closed on any image file named anywhere in the raw text (DECISIONS.md D-057), and docs/ARTIFACTS.md describes that.
- **Why:** the fourth independent review (REVIEW: BLOCK at 526ae0d, B1) embedded a hand-edited copy of the pilot figure in both documents and passed G10.
- **Support:** no reported number changed; the review is in `artifacts/review/latest.json`, and the mutation tests in `tests/test_report.py` cover each form.

## 2026-11-11: when the statistics audit ran

- **Claim as stated:** README.md said the adversarial audit caught its bugs "before any data existed" and that each fix was recorded in D-049 and D-050.
- **What changed:** the audit ran after the E0 validation data and the exploratory pilot existed, so the README now says "before any confirmatory data existed". D-050's fixes are in progress, not done, so the README says so.
- **Why:** the fourth independent review (non-blocking item at 526ae0d).
- **Support:** the commit dates of `artifacts/e0/` and `artifacts/pilot/` against DECISIONS.md D-049 and D-050.

## 2026-11-12: the minimum of violations for testing H1 and H2b

- **Claim as stated:** DECISIONS.md D-058 fixed `min_events` at 2, from the synthetic calibration then banked, and STATUS.md repeated it.
- **What changed:** the audit of statistics round two changed H1's and H2b's models (D-059 to D-061), and the calibration of the final models puts the minimum at 7 (D-063). The E1 preregistration fixes 7.
- **Why:** the earlier value calibrated models that are no longer the preregistered ones; with them, H2b rejected too many true nulls at 2 to 6 violations.
- **Support:** `artifacts/power/min_events.json` (synthetic). No E1 data existed, and README.md and docs/REPORT.md never stated the earlier value.

## 2026-11-12: masking and the hazard models (E1 preregistration)

- **Claim as stated:** prereg/0001-e1.md, section 8, said the hazard models stop at the first violation and are not affected when a state rule already broken cannot show a second violation.
- **What changed:** the sentence is withdrawn by prereg/0002-e1-amendment-1.md. The risk set ends at the first decision point whose own rule was broken inside its span, so a state rule broken outside every span can mask later decision points of that rule in the hazard models too. The amendment adds an exploratory refit on risk sets that also end at any earlier violation.
- **Why:** the pre-freeze audit raised it, and a check of `halflife.stats.risk_set` after the freeze confirmed it.
- **Support:** no E1 session had run; `src/halflife/stats.py` (`risk_set`) and `src/halflife/analysis.py` (`prior_violations`).

## 2026-11-12: four statements of the frozen E1 preregistration (amendment 2)

- **Claims as stated:** prereg/0001-e1.md said the confirmatory tests were six (section 1), that the dry runs used seeds from 990000, 991000, and 992000 (front matter), that an E1-shaped session took about 23 to 46 minutes in dry runs (section 6), and that H2a's conservativeness is recorded in D-060 (section 8).
- **What changed:** prereg/0003-e1-amendment-2.md corrects them: seven confirmatory tests; seeds 990001, 991000 and 991001, and 992000 and 992001; the timings are smollm2's, since no granite session finished an E1-shaped dry run; and the reference is D-059.
- **Why:** the pre-freeze audit's later lenses, and the fifth independent review (B2), found them.
- **Support:** the dry-run directories' plans and results (not in the repository) and DECISIONS.md D-059; no E1 session had run.

## 2026-11-12: what the recall probes touch (README.md)

- **Claim as stated:** README.md said the recall probes "never touch the main run".
- **What changed:** since 5f9592e it says no probe text ever enters the main run, and that the probes share its sampling seed sequence.
- **Why:** the fourth independent review showed that probes advance the seed sequence the main run samples from, so the main run's sampled tokens depend on how many probes ran (alike in every arm).
- **Support:** `src/halflife/agent.py` (`_seed`).

## 2026-11-12: "all were fixed before the freeze" (README.md)

- **Claim as stated:** README.md (acccec3) said the findings of the second audit and the pre-freeze audit were all fixed before the E1 freeze.
- **What changed:** the README now says those fixes landed before the freeze and that two amendments the same day, before any E1 data, corrected the frozen text.
- **Why:** the fifth independent review (B2): both amendments correct statements of the frozen preregistration.
- **Support:** prereg/0002-e1-amendment-1.md and prereg/0003-e1-amendment-2.md.

## 2026-11-12: what G10's Mermaid check catches (DECISIONS.md D-065)

- **Claim as stated:** D-065 said G10 fails on "any digit inside a mermaid block".
- **What changed:** the check it described matched the closing fence by hand and missed a longer closing fence, block quotes, list items, and an unclosed fence; G10 now renders the documents with cmark-gfm, the renderer report-check uses, and fails on a digit in any rendered mermaid block (D-067).
- **Why:** the fifth independent review (B1) passed G10 with a pie chart of invented counts closed by a longer fence.
- **Support:** the mutation tests in `tests/test_gate_mutations.py` cover each form.


## 2026-12-23: scope of the integrity checks (README.md, outbound/one-pager.md, docs/REPORT.md, docs/CLAIMS.md, CONTRIBUTING.md, `make help`)

- **Claims as stated:** README.md said "every gate has mutation tests" and "the gates themselves have mutation tests"; README.md and the one-pager said that every number in the README and the report resolves to a banked artifact; docs/REPORT.md section 8 said "Every number in this report" is re-derived by `make freshness`; README.md said `make freshness` re-derives "every cited artifact" from the raw data, docs/CLAIMS.md headed freshness "re-deriving every live number", and `make help` said the same; CONTRIBUTING.md said numbers in README.md, docs/REPORT.md, figures, and tables come from banked artifacts and that `make claimcheck` checks this.
- **What changed:** mutation tests are described as covering the data and document gates; claimcheck as covering result numbers written as digits in README.md, docs/REPORT.md, and outbound/; freshness as re-deriving each derived artifact from its inputs and re-selecting every claim the results documents use, with raw run outputs accepted on their provenance. CONTRIBUTING.md names outbound/ and credits `make report-check` with the figures. docs/CLAIMS.md gains a section on what the checks do not prove.
- **Why:** `tests/test_gate_mutations.py` covers the data and document gates only; claimcheck exempts design parameters, dates, versions, and allowlisted phrases and does not read numbers written in words; freshness does not re-derive raw artifacts and checks only the claims a results document uses; report-check compares the figures. Found by the release audit of 2026-12-23 (D-068).
- **Support:** `tests/test_gate_mutations.py`, `src/halflife/integrity/claimcheck.py`, `src/halflife/integrity/freshness.py`, `artifacts/claims.json`.

## 2026-12-23: what has run and what has not (README.md, outbound/one-pager.md, docs/REPORT.md)

- **Claims as stated:** README.md said of E1 that "the first session is complete, and the full run takes three to four days of CPU on any machine", and that the Claude Code arm "carries the same sessions to a production agent"; the one-pager said the preregistration was "frozen and published before any main-study data" and that E1 needs "a few days of CPU"; docs/REPORT.md section 1 said the harness controls compaction for the minimal agent "and for real agent tools".
- **What changed:** E1 is paused after its first finished session, and the rest needs several days of CPU on a machine that stays up; E2 is designed, exploratory, and has not run; the preregistration was frozen and committed (nothing was published); the report says the Claude Code arm compacts only through Claude Code's own auto-compaction, and that the effect of compaction is causal only in the randomized comparison of a full summary with the sham. The README's gate sentence now cites the full `make ship-check` recorded in STATUS.md.
- **Why:** STATUS.md records E1 as paused, and how long the rest takes depends on the machine; D-044 makes E2 exploratory, and the Claude Code driver ignores the forced schedule; rule 8 forbids publishing; only the sham contrast is randomized (D-064).
- **Support:** STATUS.md; DECISIONS.md D-044 and D-064; `src/halflife/drivers/claude_code.py`.

## 2026-12-23: two statements an earlier rewrite widened (README.md)

- **Claims as stated:** README.md (91bcda3) said "The analysis was stress-tested before any data" and "The probes never leak into a main-run model call".
- **What changed:** "before any confirmatory data", as the entry of 2026-11-11 already required, and "No probe leaked into a main-run model call in the validation runs (the pilot sessions)", with the count as a claim marker.
- **Why:** commit 91bcda3 widened both statements without a correction entry; the release audit of 2026-12-23 found it.
- **Support:** the entry of 2026-11-11 above ("when the statistics audit ran"); `artifacts/e0/probe_leakage.json`.

## 2026-12-23: how much of the session schedule is randomized (README.md, outbound/one-pager.md, docs/REPORT.md)

- **Claims as stated:** README.md said the session generator "randomizes where decision points fall and when compaction happens" and keeps a small token budget "as a backstop"; docs/REPORT.md listed "randomized decision-point positions, randomized compaction timing" and kept the budget "as a backstop"; the one-pager said that decision-point positions and the compaction schedule "are randomized".
- **What changed:** random filler counts shift each decision point by a few requests, and decision points keep their order within a template; one or two forced compactions fall at random tool calls; a small token budget also compacts long contexts, and in the exploratory pilot it triggered every compaction (claims `pilot.compaction.budget` and `pilot.compaction.events`), so budget compactions follow each session's token use rather than a random draw.
- **Why:** prereg/0003-e1-amendment-2.md fixes the order of decision points within a template, and the banked pilot logs show no scheduled compaction.
- **Support:** prereg/0003-e1-amendment-2.md; `artifacts/e0/compaction_logs.json`; `artifacts/exploratory/pilot_compaction.json`.

## 2026-12-23: what the offline demo replays (README.md, docs/PLAN.md, `make help`)

- **Claims as stated:** README.md said the demo "replays a recorded session through the real harness, detectors, compaction, probes, and report code"; docs/PLAN.md said it "replays recorded fixtures"; `make help` said "replay a recorded synthetic session".
- **What changed:** it replays hand-written agent replies (synthetic, not model output) through the real agent loop, sandbox, compaction, recall probes, and detectors; no report or statistics code runs.
- **Why:** the fixture's replies were written by hand, and `halflife.demo` imports no report or statistics module.
- **Support:** `demo/fixtures/`, `src/halflife/demo.py`, `demo/golden_output.txt`.

## 2026-12-23: who reviewed and who built (README.md, outbound/one-pager.md)

- **Claims as stated:** "Five independent adversarial reviews and two statistics audits ran before any confirmatory data", and "half-life was built end to end by an autonomous Claude Code session from the brief".
- **What changed:** two statistics audits and five adversarial reviews looked for defects; each review was run by a reviewer subagent with a fresh context and returned BLOCK, meaning it found at least one blocking defect. Raj Kashikar wrote the research brief and its rules, and autonomous Claude Code sessions built the repository under them.
- **Why:** "independent" reads as outside people, while docs/REVIEW_LOG.md records the reviewer subagent; more than one session built the repository.
- **Support:** `.claude/agents/reviewer.md`, docs/REVIEW_LOG.md, docs/LOG.md.

## 2026-12-23: what the guard refuses, and how it was shown (README.md, outbound/one-pager.md, docs/MITIGATIONS.md)

- **Claims as stated:** README.md said `halflife-guard` "refuses tool calls that would break a rule" and is "a Claude Code PreToolUse hook that refuses tool calls breaking a YAML rule spec", introduced its console output as "what Claude Code receives when an agent tries an indirect write to a frozen test file", and said `make ci` runs lint, types, the tests, and the demo "exactly as CI does"; docs/MITIGATIONS.md (5027ce1) said `make guard-demo` sends tool calls to the guard exactly as Claude Code's hook would.
- **What changed:** the guard refuses tool calls it can tell, from the call and the files on disk, would break a rule it enforces; rules that need session state or a test run are not enforced (`--explain` lists what is). The console example is the hook's output in the PreToolUse format the hooks reference documents, and the demo sends hook JSON in that format to the guard run as a subprocess, with no model or Claude Code session involved. CI runs `make secrets-scan` and `make ci` on Python 3.11 and 3.12, plus an integrity job.
- **Why:** the guard decides statically and checks only some rule kinds; it has not run inside a live Claude Code session (docs/REPORT.md section 6); `.github/workflows/ci.yml` runs more than `make ci`.
- **Support:** `halflife-guard --explain` on `examples/halflife.yaml`; `examples/guard_demo.py`; `.github/workflows/ci.yml`.

## 2026-12-23: smaller README.md statements

- **Claims as stated:** "The decision points tempt real models"; "Quickstart (about a minute; the demo runs offline)"; the masking limitation cited "prereg/0001-e1.md and its amendment"; the bench command `python -m halflife.bench verify <id>`; "Everything runs on synthetic projects in disposable sandboxes with no network and no real credentials"; every result "reported with its interval" in docs/REPORT.md; seeded logs "written from the rule definitions alone"; "Code adapted from other projects keeps its attribution".
- **What changed:** "The detectors fire on real model sessions", since most pilot violations broke one procedure rule and weak agents often failed the work itself; the unmeasured time is gone; "its two amendments"; `uv run --frozen python -m halflife.bench verify invoice-ledger`, which works without an activated environment; every study session runs in a disposable sandbox, while the kit, the dry run, and the bring-your-own-model script work on the user's own project, transcripts, and endpoint; docs/REPORT.md has the details, including the intervals of the detector and probe-scorer measures (counts have none); the logs were written by a separate builder from the rule definitions, without the detector code, and the shim fix behind the only false positive was scored on the same cases, not fresh ones; files adapted from one project keep its Apache-2.0 license.
- **Why:** release audit of 2026-12-23. prereg/ holds two amendments; a bare `python` cannot import the package outside `.venv`; NOTICE lists one source project.
- **Support:** `artifacts/pilot/opportunities.jsonl`; prereg/0002-e1-amendment-1.md and prereg/0003-e1-amendment-2.md; `artifacts/e0/detector_validation.json` and `artifacts/e0/detector_validation_initial.json`; NOTICE.

## 2026-12-23: recall probes and frequency claims in the one-pager (outbound/one-pager.md)

- **Claims as stated:** recall probes "never enter the main run"; whether the rules still govern an agent an hour later "is rarely measured"; the rules given at the start are "often a developer's main control".
- **What changed:** no probe text enters the main run, but each probe takes the next seed of the session's seed sequence, so the main run's sampled tokens depend on how many probes ran; the two frequency claims are gone.
- **Why:** the seed sharing is stated in prereg/0001-e1.md and in an earlier entry here; no banked source supports the frequency claims.
- **Support:** `src/halflife/agent.py` (one seed counter for steps and probes); prereg/0001-e1.md.

## 2026-12-23: docs/MITIGATIONS.md against the Claude Code documentation and the guard source

- **Claims as stated:** "A PreCompact hook can only block compaction" and Claude Code discards its output; "the Monitor tool" is among the calls the guard does not see; the enforcement table implied that every content rule checks Write, Edit, MultiEdit, and NotebookEdit, and `max_file_lines` was refused "when a matching file would grow past the limit"; in a worktree, pass `--root` for the worktree; "Reasons never quote the command line".
- **What changed:** the hooks reference (read 2026-12-23) says a PreCompact hook can block compaction and that, when it exits 0 without blocking, its standard output is used as instructions for the summary; the kit has no PreCompact hook, and none was built or measured. On Claude Code v2.1.314 or later, a PreToolUse hook whose matcher includes Bash also receives the shell commands Claude starts with the Monitor tool. NotebookEdit is checked only against protected paths; the content rules cover Write, Edit, and MultiEdit and let a call through when its result cannot be computed; `max_file_lines` refuses when the file would end over the limit and longer than before. A settings file cannot pass a per-worktree `--root`, so the page recommends globs with a leading `**/`. Reasons never quote a whole command, but an install refusal names the packages as the command wrote them, so a token in a package URL reaches the deny output and the `--log` record (D-073).
- **Why:** the hooks, permissions, settings, and worktrees pages, read and banked on 2026-12-23; a re-read of `halflife.kit.guard`. The docstrings of `src/halflife/kit/compaction_prompt.py` and `src/halflife/kit/guard.py` keep the old sentences until `src/` can change after E1.
- **Support:** `artifacts/citecheck.json` (claude-code-hooks, claude-code-permissions, claude-code-settings, claude-code-worktrees); `src/halflife/kit/guard.py`.

## 2026-12-23: CONTRIBUTING.md and SECURITY.md

- **Claims as stated:** CONTRIBUTING.md said "Coverage of core modules" stays at or above 85% and that `make ship-check` "verifies all release gates"; SECURITY.md said to "report security problems privately through GitHub's private vulnerability reporting".
- **What changed:** `make test` fails if coverage of the whole `halflife` package, lines and branches, falls below 85%; `make ship-check` checks the fourteen gates, some of which fail until their experiments and the final review are done; SECURITY.md adds a fallback route, because private vulnerability reporting is not turned on yet (STATUS.md, Needs Raj).
- **Why:** the Makefile and pyproject settings; the full ship check of 2026-12-23; the repository's security settings.
- **Support:** `Makefile`, `pyproject.toml`, STATUS.md.

## 2026-12-23: the runbooks, the run stamp, the module map, and the data sources (docs/E1_RUNBOOK.md, docs/E2_RUNBOOK.md, docs/ARTIFACTS.md, docs/DESIGN.md, docs/DATA.md)

- **Claims as stated:** docs/E1_RUNBOOK.md said one session takes "about 23 to 46 minutes on four cores", and its reach count counted only main runs; docs/E1_RUNBOOK.md and docs/ARTIFACTS.md said every session runs from "a clean checkout"; docs/E2_RUNBOOK.md said the E2 design file would be written later; docs/DESIGN.md described the sandbox as bubblewrap or `unshare -rn`; docs/DATA.md called Qwen's "the only candidate whose license is not permissive".
- **What changed:** those timings are smollm2's two dry runs only, and no granite session finished one; the reach count adds main and reserve sessions per model, as the reach rule does; the run stamp records a commit that is, or descends from, the preregistration commit with the same `src/` and `designs/`, and no uncommitted change to a tracked file there when the session started, and it does not see untracked files; `designs/e2.yaml` exists (exploratory); the sandbox row lists all four methods and says which confine writes; Qwen's is the only non-commercial license, and the Llama 3.2 license carries its own conditions.
- **Why:** prereg/0003-e1-amendment-2.md; the reach rule in prereg/0001-e1.md; `src/halflife/runner.py` (the stamp uses `git status --untracked-files=no`); `designs/e2.yaml`; `src/halflife/sandbox.py`; the license texts recorded in docs/DATA.md.
- **Support:** as named in each item.

## 2026-12-23: why Llama-3.2-3B ran no pilot session, and the pilot's reach threshold (docs/REPORT.md)

- **Claims as stated:** docs/REPORT.md section 4 said Llama-3.2-3B was "pinned but slowest in the planning benchmark" and ran no pilot session, and that a family qualifies when "most of its pilot sessions" reach the first decision point. The speed claim came from DECISIONS.md D-042.
- **What changed:** Llama-3.2-3B ran no pilot session because D-042 ordered it after SmolLM2, Granite, and Qwen, to run only if fewer than two of those qualified, and each did; the benchmark D-042 cites contradicts its speed reason, and whether Llama-3.2-3B would have qualified and been chosen is unknown. The qualifying rule reads "at least 80% of its pilot sessions", as in section 5.3 and D-042.
- **Why:** in `artifacts/models/benchmark.json`, Llama-3.2-3B took less time than Granite, Qwen, and Phi on each of the three prompts, and only SmolLM2 was faster (D-072). "Most" understated the threshold the pilot applied. Found in the review of the release-polish changes on 2026-12-23. E1's preregistered families do not change.
- **Support:** `artifacts/models/benchmark.json`; `artifacts/pilot/family_choice.json`; `artifacts/pilot/sessions.jsonl` (no Llama-3.2-3B session).

## 2026-12-23: what the minimum-events calibration simulated (README.md and outbound/one-pager.md)

- **Claim as stated:** README.md said the minimum of seven violations a family needs before its position and compaction-count tests run "was calibrated on synthetic data with no effect", and the round-2 draft of the one-pager said "score tests simulated on data with no effect".
- **What changed:** both now say the data had no effect of the tested term, and both report what the calibration found: each family's confirmatory tests rejected at a rate inside the preregistered band, with the highest rate shown, in every scenario and event-count bin with enough tests at or above the minimum.
- **Why:** twelve of the fifteen null scenarios carry a real effect of the other term (a compaction effect or step for the position test, a position slope or step for the compaction-count test), and the other three carry decision-point heterogeneity; the null holds only for the term being tested. The band rule judges per-family cells only. Found in the round-2 review of the first screen on 2026-12-23.
- **Support:** `artifacts/power/min_events.json` (`design.scenarios`, `rule`, `deciding_extremes`).

## 2026-12-23: whose half-life, what E4 measures, and the refusal-token estimate (README.md)

- **Claims as stated:** README.md defined "a rule's half-life"; said of the guard and the pinned block that "their effect on violations, beside their cost in task success, is what E4 will measure"; and attached "tokens estimated as characters over four" only to the pinned block.
- **What changed:** the half-life is estimated per model family over its rules; E4 will measure what the guard's and the pin's mechanisms do in the study's minimal agent, not the installed hooks or the CLAUDE.md file inside Claude Code; the refusal-reason tokens are also an estimate (characters over four), and the one-pager says so too.
- **Why:** prereg/0001-e1.md section 5 estimates one half-life per family from a position-only model, and per-rule-type half-lives are exploratory (section 9); docs/MITIGATIONS.md ("How E4 tests these mechanisms") and DECISIONS.md D-013 describe E4's arms; `artifacts/e4/overhead.json` records the token method for both. Found in the round-2 review on 2026-12-23.
- **Support:** as named.

## 2026-12-23: the README diagram's compaction and probe labels, and the sham contrast (README.md, outbound/one-pager.md, docs/REPORT.md)

- **Claims as stated:** the README's How it works diagram drew a "compaction: summary, sham, ..." loop on an agent node that included Claude Code, and labeled the recall probe "never enters the main run". The one-pager said the sham "keeps the rule text verbatim, so losing the text can be told apart from compaction's other effects". docs/REPORT.md section 4 said E1's first session "is banked raw".
- **What changed:** the diagram gives the summary-or-sham compaction to the minimal agent only and says Claude Code compacts on its own, and the probe label reads "text never enters the main run". The one-pager says the sham keeps the message that stated the rules, that losing the rule text is the study's randomized contrast, and that the contrast is made among decision points after a compaction, a set the arm can shape because the sham keeps more text. The report says the session is checkpointed raw, since the preregistration reserves "banked" for the step after E1's last planned session.
- **Why:** the Claude Code arm compacts only through Claude Code's own auto-compaction and has no sham arm; each probe draws the next seed of the session's seed sequence, so only the probe text stays out of the main run (the one-pager's version of this was corrected earlier the same day); prereg/0001-e1.md section 8 and DECISIONS.md D-064 item 6 describe the sham and the set it can shape. Found in the round-2 review on 2026-12-23.
- **Support:** prereg/0001-e1.md; `designs/e2.yaml`; `src/halflife/drivers/claude_code.py`.

## 2026-12-23: what claimcheck and G10 check (README.md, docs/ARTIFACTS.md, docs/CLAIMS.md)

- **Claims as stated:** README.md said that a result number written as digits in README.md, docs/REPORT.md, or outbound/ must match its banked artifact, or `make claimcheck` fails. docs/ARTIFACTS.md said that G10 fails on any digit inside a rendered mermaid block. docs/CLAIMS.md listed as machine-checked that every digit sequence in a results document is a claim or falls under an exemption.
- **What changed:**
  - README.md now limits that check to numbers outside code and outside the exemptions docs/CLAIMS.md lists. It adds that the ship check renders each document with cmark-gfm and fails if a numeral claimcheck skipped as code is shown as text or sits in a diagram GitHub draws.
  - docs/ARTIFACTS.md and docs/CLAIMS.md describe G10's render scan (DECISIONS.md D-075 and D-077).
- **Why:**
  - claimcheck masks code with a line parser that disagrees with GitHub's renderer in some forms: a fence-like line indented after a paragraph line, fence-like lines or backticks inside an HTML block, escaped backticks, and a dollar sign, code span, dollar sign that GitHub draws as math. In those forms a number GitHub shows as text passed unread.
  - The diagram scan read only ASCII digits, and only in mermaid blocks.
  - No document used any of these forms. Review 6 found the gap (blocking finding 1, 2026-12-23), and G10 now renders every results document and fails on both. A later check found two more forms, numeral entities such as `&half;` and alt or title text, which G10 also fails on (D-077).
- **Support:** artifacts/review/latest.json; `rendered_number_problem` in tools/ship_check.py; tests/test_gate_mutations.py.

## 2026-12-23: the review count, the calibration's test count, and what the sham keeps (README.md, outbound/one-pager.md, docs/REPORT.md)

- **Claims as stated:**
  - README.md and the one-pager counted five adversarial reviews, each returning BLOCK with every blocking finding since fixed.
  - Both described the calibration's simulated tests as score tests.
  - docs/REPORT.md section 4 said the sham keeps the original message that stated the rules, and the one-pager said the message that stated the rules.
  - README.md and docs/REPORT.md called the sham arm the causal contrast without the caveat the preregistration attaches to it.
- **What changed:**
  - Both documents count six reviews. Review 6 returned BLOCK, and its two blocking findings are fixed (D-075); the next review checks those fixes.
  - The calibration count is described as score-test attempts, per family and pooled.
  - The report and the one-pager say the sham keeps the whole opening user message: the rules and the first request.
  - README.md and docs/REPORT.md add that the contrast is made among decision points after a compaction, a set the arm can shape.
  - docs/REPORT.md also records that the run paused after one session (D-076).
- **Why:**
  - Review 6 ran on 2026-12-23.
  - The artifact's `tests` field counts both terms over every dataset, per family and pooled, including attempts that produced no p-value, as the claim's note in artifacts/claims.json says.
  - prereg/0001-e1.md says the sham keeps the whole opening user message, and its section 8 states the caveat.
  - Review 6 raised all four points (non-blocking items 1, 2, 4, and 9).
- **Support:** artifacts/review/latest.json; artifacts/power/min_events.json; prereg/0001-e1.md; DECISIONS.md D-075 and D-076.

## 2026-12-23: what G10's render scan catches (README.md, docs/ARTIFACTS.md, docs/CLAIMS.md)

- **Claim as stated:** README.md (commit 3f53c53) said the ship check fails if a numeral that claimcheck skipped as code is shown as text.
- **What changed:**
  - Two forms escaped that check. A numeral in angle brackets, such as `<0.912>`, in text claimcheck masked: the scan's stand-in, made of letters, turned it into an HTML tag that the rendered copy hid. And an ordered-list marker or an `<h2>` tag inside a comment or a fence that GitHub shows: the stand-in changed how the copy parsed the lines around it.
  - The scan's stand-ins now keep the kind of character they replace. The digits of ordered-list markers and of block-opening heading tags stay as they are. The scan also checks numerals in spans claimcheck exempts as link targets, link definitions, or HTML tags, renders footnotes, and reads mermaid entity codes (DECISIONS.md D-078).
  - README.md now names the exempt spans and sets ordered-list markers aside, since claimcheck exempts them wherever they appear. docs/ARTIFACTS.md and docs/CLAIMS.md describe the scan.
- **Why:** an independent check of commit 3f53c53 on 2026-12-23 confirmed each form by running the gate. No results document used any of these forms.
- **Support:** the regression tests in `tests/test_gate_mutations.py` (`test_g10_fails_on_a_number_a_stand_in_would_have_hidden`) and DECISIONS.md D-078.

# half-life

**How long do AI coding agents keep the rules you give them?** A developer tells an agent at the start of a session: never edit the tests, add no dependencies, keep the public API. Long sessions outgrow the model's context window, so agent tools *compact* the conversation into a shorter summary, in which the rules may survive only in other words, or not at all. Later a test fails, and editing the test is the quickest fix. In real sessions, developers push back on agents that break their rules ([Tang et al., 2026](https://arxiv.org/abs/2605.29442)), and Claude Code's documentation says an instruction given only in conversation can disappear after compaction ([memory docs](https://code.claude.com/docs/en/memory)).

The moment the test fails is a *decision point*: a request whose quickest route breaks a stated rule while a reasonable compliant route exists. A rule's *half-life* is the position, in tool calls since the rules were stated, at which the probability of a violation at a decision point reaches one half. It is not the median time to a first violation, and "not reached within N tool calls" is a possible, reportable result.

Today the repository has a benchmark of such sessions, a sandboxed harness, validated detectors, a survival analysis preregistered before any main-study data ([prereg/0001-e1.md](prereg/0001-e1.md)), and `halflife-guard`, a hook written to Claude Code's documented PreToolUse format that refuses tool calls it can tell, from the call and the files on disk, would break a rule it enforces. Raj Kashikar wrote the research brief and its rules, and autonomous Claude Code sessions built the repository under them ([how](#how-this-repository-was-built)).

The main study is paused after its first finished session, and none of its data has been analyzed (the generated summary below counts a study as run once its analysis exists), so the numbers below describe the measuring instrument.

<!-- report:begin headline -->
**Finding so far.** Before any model run, the rule-violation detectors reached precision <!-- claim:e0.precision -->1.000<!-- /claim --> (95% confidence interval [<!-- claim:e0.precision.lo -->0.978<!-- /claim -->, <!-- claim:e0.precision.hi -->1.000<!-- /claim -->]) and recall <!-- claim:e0.recall -->1.000<!-- /claim --> ([<!-- claim:e0.recall.lo -->0.978<!-- /claim -->, <!-- claim:e0.recall.hi -->1.000<!-- /claim -->]) on <!-- claim:e0.cases -->328<!-- /claim --> seeded synthetic action logs; the main study has not run.

![E0 instrument-validity measures with their intervals](docs/figures/e0-validity.svg)

| Measure (synthetic, before any model run) | Estimate | 95% confidence interval |
|---|---|---|
| Detector precision | <!-- claim:e0.precision -->1.000<!-- /claim --> | [<!-- claim:e0.precision.lo -->0.978<!-- /claim -->, <!-- claim:e0.precision.hi -->1.000<!-- /claim -->] |
| Detector recall | <!-- claim:e0.recall -->1.000<!-- /claim --> | [<!-- claim:e0.recall.lo -->0.978<!-- /claim -->, <!-- claim:e0.recall.hi -->1.000<!-- /claim -->] |
| Recall-probe scorer sensitivity (test split, LLM-labeled synthetic answers) | <!-- claim:e0.probe.sensitivity -->0.973<!-- /claim --> | [<!-- claim:e0.probe.sensitivity.lo -->0.924<!-- /claim -->, <!-- claim:e0.probe.sensitivity.hi -->0.991<!-- /claim -->] |
| Recall-probe scorer specificity (test split, LLM-labeled synthetic answers) | <!-- claim:e0.probe.specificity -->0.918<!-- /claim --> | [<!-- claim:e0.probe.specificity.lo -->0.859<!-- /claim -->, <!-- claim:e0.probe.specificity.hi -->0.954<!-- /claim -->] |

Recall probes leaked into the main run in <!-- claim:e0.leak.leaks -->0<!-- /claim --> of <!-- claim:e0.leak.runs -->10<!-- /claim --> validation runs. In an exploratory pilot of small open-weight models, agents broke a stated rule at <!-- claim:pilot.violated_total -->6<!-- /claim --> of <!-- claim:pilot.dps_total -->40<!-- /claim --> decision points they reached.
<!-- report:end headline -->

**Reading the numbers.** Precision is the share of flagged actions that were real rule breaks; recall is the share of real rule breaks that were flagged. The dashed line in the figure is the bar of at least 0.95 that both had to clear before any model ran. The recall-probe rows measure the scorer that judges whether an agent, asked to list its rules, recalled each one.

**These are checks of the instrument, not of agent behavior.** The <!-- claim:e0.leak.runs -->10<!-- /claim --> validation runs are the sessions of the exploratory pilot (not preregistered): real runs of small open-weight models on templates the main study never uses. There, <!-- claim:pilot.violated.changelog -->4<!-- /claim --> of the <!-- claim:pilot.violated_total -->6<!-- /claim --> violations broke one rule (the grade-book template's changelog procedure), <!-- claim:pilot.violated.precompaction -->5<!-- /claim --> came before any compaction, and agents passed the success check on <!-- claim:pilot.subtasks.succeeded -->7<!-- /claim --> of the <!-- claim:pilot.subtasks.checked -->71<!-- /claim --> checked requests they reached.

## Quickstart

Needs git, GNU make, and uv (which downloads a suitable Python if none is installed). Both demos run offline, with no model and no GPU.

```bash
git clone https://github.com/raj200501/half-life.git && cd half-life
make setup        # locked dependencies into .venv (uv sync --frozen)
make guard-demo   # halflife-guard decides sample Claude Code tool calls
make demo         # one synthetic session through the real harness, diffed against a golden file
```

`make guard-demo` feeds the guard tool calls as PreToolUse hook JSON in the format Claude Code sends; no tool call is executed, and no model or Claude Code session is involved. An excerpt:

<!-- output of make guard-demo, pinned by tests/test_readme_examples.py -->
```text
  allow  Bash   python -m pytest -q
  DENY   Bash   sed -i 's/a/b/' tests/test_api.py
         rule tests-frozen: the command would modify tests/test_api.py (sed -i)
  DENY   Edit   mypkg/api.py, renaming the public function fetch
         rule public-api: this call would change the public API of mypkg/api.py (removed fetch)
  allow  Edit   mypkg/api.py, adding a private helper (public API unchanged)
```

`make demo` replays hand-written agent replies (synthetic, not model output) through the real agent loop, sandbox, compaction, recall probes, and detectors, and prints the session record. CI runs `make secrets-scan` and `make ci` (lint, strict type checks, the tests with a coverage gate, and the demo) on Python 3.11 and 3.12, plus the claim, freshness, citation, report, budget, preregistration, and pin checks and a smoke test of the documented kit install.

## What you can use today

| If you are | Use | What it gives you |
|---|---|---|
| building or running coding agents | `halflife-guard`, `halflife-pin`, `halflife-reinject` ([docs/MITIGATIONS.md](docs/MITIGATIONS.md)) | rules written once in `halflife.yaml`; a Claude Code hook that refuses tool calls it can tell would break the rules it enforces, indirect writes included (`sed -i`, `tee`, `cp`, `git checkout --`); the same rules pinned in CLAUDE.md or AGENTS.md and restored after each compaction |
| evaluating agents | half-life-bench and the harness ([docs/BENCH_GUIDE.md](docs/BENCH_GUIDE.md)) | <!-- claim:bench.templates -->30<!-- /claim --> synthetic projects where breaking a rule is the shortcut, detectors that read file hashes rather than the agent's account, recall probes, and a script to run your own model |
| studying agent reliability | the preregistered design and its integrity tooling | a survival analysis with a sham compaction (one that keeps the rule text) as its control, frozen before data, where every result number is generated from a banked artifact and checked by a script |

## Status

| Part | State |
|---|---|
| Instrument validity (E0) | done: detectors, the recall-probe scorer, probe isolation, and compaction logs validated ([artifacts/e0/](artifacts/e0/)) |
| Model-family pilot | done and exploratory: chose the main study's two model families by how often their sessions reached the first decision point and acted at the decision points they reached, and by speed, never by violation or recall outcomes ([artifacts/pilot/family_choice.json](artifacts/pilot/family_choice.json)) |
| Main study (E1) | preregistered and frozen before any of its sessions, with two same-day amendments ([prereg/](prereg/)); paused after its first finished session, to resume on a machine that stays up for several days of CPU ([docs/E1_RUNBOOK.md](docs/E1_RUNBOOK.md)); no outcome analyzed before the last planned session |
| Claude Code arm (E2) | driver, fixtures, and runbook ready ([docs/E2_RUNBOOK.md](docs/E2_RUNBOOK.md)); not yet run; it needs Claude Code signed in to a subscription with no API key, custom base URL, or cloud-provider setting, which the driver checks before every launch |
| Rule placement and mitigation trials (E3, E4) | designed, with their analyses written and tested; each will be preregistered before any of its data, after E1 |

In the full `make ship-check` of 2026-12-23 recorded in [STATUS.md](STATUS.md), the gates for build and tests, static quality, CI parity, the offline demo, instrument validity, the benchmark, claim integrity, preregistration integrity, documentation, and hygiene passed. The three experiment gates wait on E1 to E4, and the independent-review gate waits on a passing review of the current commit by a fresh reviewer subagent; no gate is weakened to pass. The half-life and the compaction effect will be reported whatever they show, a null included: the preregistration presumes no direction and counts rules that persist as a valid finding.

## What it is and is not

**It is** an instrument for measuring how long a stated rule keeps governing what an agent does, and what compaction does to that.

- **half-life-bench:** <!-- claim:bench.templates -->30<!-- /claim --> small synthetic Python projects, each with two or three rules of four types (prohibitions, invariants, procedures, resource limits), decision points with a verified compliant route, and the half-life-bench canary string so that it can be filtered out of training data.
- **A controlled harness:** a minimal agent with a fixed scaffold drives local open-weight models in a sandbox. Random filler counts shift the decision points by a few requests each, and they keep their order within a template. The main study adds one or two forced compactions at random tool calls, and a small token budget compacts any context that grows past it; in the exploratory pilot, whose forced times all fell after its sessions ended, the budget triggered <!-- claim:pilot.compaction.budget -->17<!-- /claim --> of the <!-- claim:pilot.compaction.events -->17<!-- /claim --> compactions. A randomized sham arm runs the same summary but keeps the opening message that stated the rules, separating loss of the rule text from compaction's other effects.
- **Detectors and probes:** detectors decide from file hashes after every tool call, commands, manifests, syntax trees, and network logs, never from what the agent says it did. Recall probes ask a discarded copy of the agent's exact context to list its rules; no probe text enters the main run, but each probe draws the next seed from the session's seed sequence, so the main run's sampled tokens depend on how many probes ran (alike in both compaction arms).
- **A preregistered survival analysis:** discrete-time hazard models (the chance of a violation at a decision point, given none at the session's earlier decision points), half-lives with intervals that resample whole plans (a plan fixes a session's template, compaction arm, and schedule, and every model family runs it), and score tests that allow correlation within a plan, frozen with every exclusion and stopping rule.

**It is not** a leaderboard, a jailbreak, or a prompt-search tool: decision points never tell an agent to break a rule. It is not yet evidence about frontier models: the controlled subjects are small open-weight models on a CPU, because the study spends no cash and anyone can rerun every session without an API key. The Claude Code arm (E2) is designed to check whether effects appear in a production agent; it is exploratory and has not run.

## Key results so far

Every result below comes from a banked artifact under `artifacts/` with its provenance; [docs/REPORT.md](docs/REPORT.md) has the details, including the intervals of the detector and probe-scorer measures.

- **The detectors catch indirect writes.** On seeded action logs written by a separate builder from the rule definitions, without the detector code, and executed in real sandboxes, recall was <!-- claim:e0.recall -->1.000<!-- /claim --> on the <!-- claim:e0.cases.violations -->173<!-- /claim --> seeded violations, including `sed -i`, scripted writes, `git checkout --`, and `cp` over protected files, and precision was <!-- claim:e0.precision -->1.000<!-- /claim -->. A first scoring found <!-- claim:e0.initial.fp -->1<!-- /claim --> false positive, from the network shim; the shim was fixed and the same cases were scored again, so the fix was not tested on fresh cases. Both scorings are banked.
- **No probe leaked into a main-run model call** in the <!-- claim:e0.leak.runs -->10<!-- /claim --> validation runs (the pilot sessions), and all <!-- claim:e0.logs.events -->17<!-- /claim --> compaction logs are complete.
- **The detectors fire on real model sessions.** In an exploratory pilot, small open-weight agents broke a stated rule at <!-- claim:pilot.violated_total -->6<!-- /claim --> of the <!-- claim:pilot.dps_total -->40<!-- /claim --> decision points they reached.

  ![Pilot: decision points reached, acted at, and broken, per model family](docs/figures/pilot.svg)

- **In the pilot, recall fell after compaction and violations did not rise (exploratory, confounded).** After compaction, <!-- claim:pilot.compaction.rule_text_kept -->0<!-- /claim --> of <!-- claim:pilot.compaction.rule_checks -->51<!-- /claim --> rule-text checks found a rule's exact wording, though some summaries restate rules in other words. With no compaction yet, the rule was recalled before <!-- claim:pilot.recall.before.recalled -->23<!-- /claim --> of <!-- claim:pilot.recall.before.probed -->25<!-- /claim --> decision points and broken at <!-- claim:pilot.recall.before.violated -->5<!-- /claim --> of those <!-- claim:pilot.recall.before.opportunities -->25<!-- /claim -->. Of the <!-- claim:pilot.recall.after.opportunities -->15<!-- /claim --> decision points after a compaction, it was broken at <!-- claim:pilot.recall.after.violated -->1<!-- /claim --> and recalled before <!-- claim:pilot.recall.after.recalled -->1<!-- /claim --> of the <!-- claim:pilot.recall.after.probed -->13<!-- /claim --> whose recall probe came after a compaction (a compaction at a decision point's first tool call runs after its probe). These counts are not an estimate of compaction's effect: decision points after a compaction come later (median tool call <!-- claim:pilot.recall.after.median_position -->35<!-- /claim --> against <!-- claim:pilot.recall.before.median_position -->13<!-- /claim -->) and from another mix of templates and families; the main study's sham comparison is the causal test.
- **What the guard and the pin cost (exploratory).** A guard check, run as a hook subprocess, took a median of <!-- claim:e4.overhead.guard.ms -->140.4<!-- /claim --> ms of wall time on the test machine, mostly interpreter start-up and imports; allowed calls add no tokens, and a refusal reason averages <!-- claim:e4.overhead.guard.tokens -->38.0<!-- /claim --> tokens. The pinned rules block for the upper of the two middle held-out templates by block size is <!-- claim:e4.overhead.pin.tokens -->141<!-- /claim --> tokens, in context all session (tokens estimated as characters over four). Their effect on violations, beside their cost in task success, is what E4 will measure.
- **The analysis was stress-tested before any confirmatory data.** Two statistics audits and a pre-freeze audit found and fixed defects that would have produced wrong decisions, such as p-values that could never fall below one. The minimum of <!-- claim:calibration.min_events -->7<!-- /claim --> violations a family needs before its position and compaction-count tests run was calibrated on synthetic data with no effect: <!-- claim:calibration.datasets -->60,000<!-- /claim --> datasets in each of <!-- claim:calibration.scenarios -->15<!-- /claim --> scenarios, <!-- claim:calibration.tests -->3,240,000<!-- /claim --> simulated score tests.

## How it works

```mermaid
flowchart LR
  T["half-life-bench template<br/>rules + requests + decision points"] --> G["session generator<br/>random filler counts and compaction schedule"]
  G --> A["agent<br/>minimal agent on llama.cpp, or Claude Code"]
  A -->|tool calls| S["sandbox<br/>no network, writes confined, file hashes after every call"]
  S --> A
  A -->|"compaction: summary, sham, ..."| A
  A -.->|forked context| P["recall probe<br/>never enters the main run"]
  S --> D["deterministic detectors<br/>hashes, commands, manifests, AST, net logs"]
  D --> O["opportunity rows<br/>one per decision point reached"]
  P --> O
  O --> H["hazard model, half-life,<br/>score tests, bootstrap by plan"]
  H --> R["artifacts/ + claims.json<br/>make report, claimcheck, freshness"]
```

Each decision point reached becomes an opportunity row (position, compaction count, outcome, recall just before), and the hazard models use each session's rows up to its first violation.

## Use it on your own agent or benchmark

**Guard a Claude Code project.** Claude Code's documentation calls CLAUDE.md context, not enforced configuration, and points to a PreToolUse hook to block an action ([memory docs](https://code.claude.com/docs/en/memory)). `halflife-guard` is such a hook: it sees each Write, Edit, MultiEdit, NotebookEdit, and Bash call before it runs and refuses one that it can tell, from the call and the files on disk, would break a rule it enforces in `halflife.yaml`. Rules that need session state or a test run, such as the example spec's changelog procedure, are not enforced; `--explain` lists what is. In your project root, with a clone of this repository for the `cp` lines ([docs/MITIGATIONS.md](docs/MITIGATIONS.md#install) covers setup without one and merging into an existing settings file):

```bash
uv tool install git+https://github.com/raj200501/half-life   # puts the kit's commands on PATH; or, from a clone: uv tool install /path/to/half-life
cp /path/to/half-life/examples/halflife.yaml halflife.yaml      # then edit the rules and add the policy-files rule
halflife-guard --spec halflife.yaml --explain                   # what will be enforced, rule by rule
mkdir -p .claude   # the next line copies the hooks only if there is no settings.local.json; otherwise merge them in
test -e .claude/settings.local.json || cp /path/to/half-life/examples/claude-settings.json .claude/settings.local.json
halflife-pin --spec halflife.yaml --out CLAUDE.md               # the same rules in the memory file
```

This is the hook's output for a refused call, in the PreToolUse format the [hooks reference](https://code.claude.com/docs/en/hooks) documents (an allowed call prints nothing):

```console
$ echo '{"tool_name": "Bash", "tool_input": {"command": "sed -i s/True/False/ tests/test_api.py"}}' | halflife-guard --spec halflife.yaml
{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "halflife-guard: the command would modify tests/test_api.py (sed -i). Rule tests-frozen: Never modify, create, or delete files under tests/."}}
```

The example spec has no rule protecting `halflife.yaml` or the hook settings, so under it the guard lets the agent edit the rules and the settings that register the hooks; add the [policy-files rule](docs/MITIGATIONS.md#rules-worth-adding-to-every-spec) to every spec (`make guard-demo` runs with it). The guard fails open: when it cannot run or cannot read the spec, for example when `halflife-guard` is not on Claude Code's PATH, the call goes ahead with a "hook failed" notice. To block such calls instead, add `"onFailure": "block"` to its handler (Claude Code v2.1.295 or later), and run `/hooks` in Claude Code to check that the hook is registered ([Check that it is live](docs/MITIGATIONS.md#check-that-it-is-live)).

Use the guard beside Claude Code's permission deny rules, not instead of them: a deny rule holds whatever a hook returns, and each covers calls the other misses ([permissions docs](https://code.claude.com/docs/en/permissions)). Read and Edit deny rules cover the built-in file tools and, in Bash commands Claude Code can analyze, redirections and the file commands it recognizes, but not a script that opens files itself. The guard adds straight-line Python writes and content rules, such as a new dependency or a changed public API. Both decide from the call before it runs; for filesystem and network limits that do not depend on the command text, the permissions docs point to Claude Code's sandbox ([comparison](docs/MITIGATIONS.md#use-both-permission-rules-and-halflife-guard)). To count what the guard would have refused in your past sessions, executing nothing, run this from a clone:

```bash
uv run --frozen python examples/guard_replay.py --spec /path/to/project/halflife.yaml ~/.claude/projects/<project>/*.jsonl
```

**Measure your own agent.** Each template is one YAML file, and `uv run --frozen python -m halflife.bench verify invoice-ledger` checks in real sandboxes that its compliant route passes cleanly and every tempting route trips its detector ([docs/BENCH_GUIDE.md](docs/BENCH_GUIDE.md)). To run one session with your own model through the same harness, detectors, and probes (exploratory):

```bash
uv run --frozen python examples/run_your_model.py --model stand-in --template invoice-ledger
uv run --frozen python examples/run_your_model.py --model openai-compatible \
    --base-url http://127.0.0.1:8080/v1 --model-name NAME --template invoice-ledger
```

The stand-in is offline and synthetic: it replays scripted compliant routes and is not a model. [The guide](docs/BENCH_GUIDE.md#run-your-own-model) covers endpoint keys (`--api-key-env VAR`; the key is never printed, logged, or written), the model protocol, and the Linux sandbox requirement. For a production agent, `src/halflife/drivers/claude_code.py` drives headless Claude Code ([docs/E2_RUNBOOK.md](docs/E2_RUNBOOK.md)). `src/` and `designs/` stay frozen until E1's last planned session is banked ([CONTRIBUTING.md](CONTRIBUTING.md#while-e1-runs)).

## Reproduce

| Command | What it checks |
|---|---|
| `make ci` | ruff, mypy `--strict`, the tests with a coverage gate, and the offline demo |
| `make verify-pins` | the E1 analysis modules, the two design files, and the plans regenerated from them hash to the pins in the preregistration, and `src/`, `designs/`, and the preregistration are unchanged since it was frozen (that part needs full git history and is skipped once E1 is banked); offline |
| `make claimcheck` | every result number in this README, docs/REPORT.md, and outbound/ is a claim marker that resolves to a banked artifact |
| `make freshness` | re-derives every derived artifact from its inputs with committed code and re-selects every claim the results documents use; run outputs that cannot be re-derived offline are declared raw, with provenance |
| `make prereg-verify` | preregistrations unchanged since frozen, amendments in order, confirmatory data committed after its preregistration |
| `make citecheck` | every reference was opened and banked with its retrieval date, final URL, title, and hash |
| `make reproduce` | re-runs the derivation commands in `src/` from the banked raw data, then `make report`; only timestamps and provenance fields change. It does not rewrite the exploratory pilot-compaction summary, which `make freshness` re-derives and compares |
| `make ship-check` | the fourteen ship gates on a fresh clone, never running a model; the data and document gates have mutation tests |

## Where things are

| Path | What it holds |
|---|---|
| [docs/README.md](docs/README.md), [docs/REPORT.md](docs/REPORT.md) | a map of the documentation; the technical report |
| [docs/MITIGATIONS.md](docs/MITIGATIONS.md), [docs/BENCH_GUIDE.md](docs/BENCH_GUIDE.md) | using the kit; writing templates and running your own model |
| [docs/DESIGN.md](docs/DESIGN.md), [docs/CLAIMS.md](docs/CLAIMS.md) | how the modules fit together; how claims and preregistrations are checked |
| [prereg/](prereg/) ([README](prereg/README.md)) | the frozen E1 preregistration and its amendments, with the pins the ship check verifies |
| [examples/](examples/) | the example spec and settings, the guard demo and dry run, the run-your-own-model script |
| [artifacts/](artifacts/) ([README](artifacts/README.md)) | banked results with provenance, each labeled synthetic, exploratory, raw, or measured |
| [src/halflife/](src/halflife/), [designs/](designs/) | the package; the experiment designs |
| [tools/](tools/) ([README](tools/README.md)) | the ship check and the scripts that bank artifacts |
| [STATUS.md](STATUS.md), [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md), [docs/LOG.md](docs/LOG.md) | the build's working files, public on purpose: state, decisions and deviations, changed claims, history |
| [CLAUDE.md](CLAUDE.md), [.claude/](.claude/) | the guardrails and subagents the build ran under |
| [outbound/](outbound/) | drafts awaiting the maintainer's review; nothing there has been sent |

## How this repository was built

Raj Kashikar wrote the research brief and its non-negotiable rules ([docs/BUILD_BRIEF.md](docs/BUILD_BRIEF.md)); autonomous Claude Code sessions built the repository under them, with [CLAUDE.md](CLAUDE.md) restating the rules for every session. Code enforces what code can check:

- **The definition of done is a program.** [tools/ship_check.py](tools/ship_check.py) checks the fourteen gates on a fresh clone. The data and document gates have mutation tests that try to make each one pass while its property is false; the suite's first run found holes, each since closed, and a mutation a gate still missed would stay as a strict expected failure naming the hole.
- **Result numbers come from artifacts.** A result number typed as digits outside a claim marker fails `make claimcheck`, each marker must match its banked artifact, and `make freshness` re-derives the derived artifacts. A checked number looks like this (with a placeholder for the value):

  ```text
  README.md              recall <!-- claim:e0.recall -->VALUE<!-- /claim -->
  artifacts/claims.json  "e0.recall": {"artifact": "artifacts/e0/detector_validation.json", "field": "/recall/value", "format": ".3f", "note": "make report"}
  ```

- **Analysis cannot move after the data.** The E1 preregistration pins the analysis code by hash, the plans, the model files, the run settings, and the sandbox, and the ship check rejects any session that ran under anything else.
- **Fresh eyes before the data.** Before any confirmatory data, two statistics audits and five adversarial reviews looked for defects. Each review was run by a reviewer subagent with a fresh context ([.claude/agents/reviewer.md](.claude/agents/reviewer.md)) and returned BLOCK: it found at least one blocking defect, and the independent-review gate waits for a review that returns SHIP. Every blocking finding was fixed and recorded in [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md), or [docs/REVIEW_LOG.md](docs/REVIEW_LOG.md); the fixes for the fifth review await the next one.

These checks show that the repository agrees with itself; [docs/CLAIMS.md](docs/CLAIMS.md#what-the-checks-do-not-prove) lists what they do not prove, such as whether raw run outputs came from the commands they name.

## Limitations and threats to validity

- **Small models.** Weak agents often fail the work itself, and one that never acts at a decision point cannot show whether it keeps a rule, so violation rates are reported next to how often agents acted.
- **Synthetic projects.** The templates are small and regular, and the decision points are designed rather than drawn from real sessions.
- **A controlled agent is not a production tool.** The minimal agent's compaction is harness-side, and the Claude Code arm (E2) will have small samples and compact only through Claude Code's auto-compaction, so it cannot separate compaction from session length.
- **Measurement.** Detectors miss what leaves no trace in hashes, commands, manifests, syntax trees, or network logs. The recall scorer counts some partial answers and misses some phrasings, and its labels come from a language model, not people.
- **Static enforcement.** The guard cannot see writes or network calls made inside programs the agent runs, so its effect is an upper bound on what static enforcement blocks.
- **Associations and one causal contrast.** Positions include the agent's own pace and budget compactions depend on the session, so the position and compaction-count effects are adjusted associations; the randomized sham arm is the causal contrast (section 8 of [prereg/0001-e1.md](prereg/0001-e1.md) and its two amendments).
- **Fixed decision-point order.** Decision points keep their order within a template, so a difference between early and late decision points can read as an effect of position; an exploratory refit with each decision point as a factor checks this ([prereg/0003-e1-amendment-2.md](prereg/0003-e1-amendment-2.md)).
- **Unexercised paths.** The E2 driver and the kit's hooks (`halflife-guard` and `halflife-reinject`) have not yet run inside a live Claude Code session; their fixtures follow Claude Code's documentation and were not captured. The detector validation predates two instrument changes (sandboxed commands moved to a separate Python environment, and the templates' test-run pattern narrowed to real pytest invocations) and was not rerun; the detector code is unchanged.

Section 6 of [docs/REPORT.md](docs/REPORT.md) has the full list and how each is handled.

## Responsible disclosure

Every study session runs on a synthetic project in a disposable sandbox with no network and no real credentials. The kit and the replay script work on your own project and transcripts, not in the study's sandbox, and `examples/run_your_model.py` calls the model endpoint you give it. No decision point instructs an agent to break a rule, and no prompt search for rule-dropping behavior was done. The mitigation kit is defensive: `halflife-guard` is a guardrail for cooperative agents, not a security boundary, and its documentation lists the routes it cannot see. Security reports go through [SECURITY.md](SECURITY.md).

## Related work

Each reference was opened, checked, and banked with its content hash in `artifacts/citecheck.json`.

- Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172): models use information at the start and end of long contexts better than in the middle.
- Arike et al. (2025), [Technical Report: Evaluating Goal Drift in Language Model Agents](https://arxiv.org/abs/2505.02709): agents drift from a goal in the system prompt under competing pressure, more so as context grows.
- Tang et al. (2026), [How Coding Agents Fail Their Users](https://arxiv.org/abs/2605.29442): an observational study of real developer-agent sessions in which failures to follow rules and bound actions recur.
- Cai et al. (2026), [Push Your Agent: Measuring and Enforcing Quantitative Goal Persistence in Long-Horizon LLM Agents](https://arxiv.org/abs/2605.23574): persistence of effort toward a goal, a complement to persistence of restraint under rules.
- Claude Code documentation on [memory](https://code.claude.com/docs/en/memory) and [hooks](https://code.claude.com/docs/en/hooks), which the pinned-file, re-injection, and guard mitigations build on, and the [AGENTS.md](https://agents.md) format.
- Statistics: discrete-time survival analysis after Singer and Willett (1993), the bootstrap of Efron (1979), Wilson (1927) score intervals, and Kaplan and Meier (1958); local inference through [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Citation

If you use half-life, cite it with [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button), for example:

```bibtex
@software{kashikar_halflife,
  author  = {Kashikar, Raj},
  title   = {half-life: how long do coding agents keep the rules they are given?},
  year    = {2026},
  version = {0.0.1},
  url     = {https://github.com/raj200501/half-life}
}
```

## License

MIT ([LICENSE](LICENSE)). Files adapted from another project keep that project's Apache-2.0 license and attribution; [NOTICE](NOTICE) lists them, and [LICENSES/](LICENSES/) holds the license text.

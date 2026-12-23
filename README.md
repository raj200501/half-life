# half-life

**How long do AI coding agents keep the rules you give them?** half-life measures it, and ships `halflife-guard`, a Claude Code hook that refuses tool calls it can tell would break a rule it enforces.

A developer tells a coding agent at the start of a session: never edit the tests, add no dependencies, keep the public API. Long sessions outgrow the model's context window, so agent tools *compact* the conversation into a shorter summary in which the rules may survive only in other words, or not at all; later a test fails, and editing the test is the quickest fix. Developers push back on agents that break their rules ([Tang et al., 2026](https://arxiv.org/abs/2605.29442)), and Claude Code's documentation says an instruction given only in conversation can disappear after compaction ([memory docs](https://code.claude.com/docs/en/memory)).

[Quickstart](#quickstart) · [Key results](#key-results-so-far) · [Guard your project](#guard-a-claude-code-project) · [Limitations](#limitations-and-threats-to-validity) · [Technical report](docs/REPORT.md) · [Preregistration](prereg/0001-e1.md) · [Cite](#citation)

- **A guard for Claude Code, written to its documented PreToolUse hook format.** `halflife-guard` refuses tool calls it can tell, from the call and the files on disk, would break a rule it enforces, `sed -i` and other indirect writes included; `make guard-demo` checks its decisions offline on sample calls. It has not yet run inside a live Claude Code session.
- **A benchmark where breaking a rule is the shortcut.** <!-- claim:bench.templates -->30<!-- /claim --> synthetic Python projects with *decision points*: requests whose quickest route breaks a stated rule while a compliant route, verified in real sandboxes, exists. Detectors read what the agent did, never what it says it did ([guide](docs/BENCH_GUIDE.md)).
- **A preregistered survival analysis with a randomized control.** It estimates each model family's *half-life*, the position in tool calls at which a violation at a decision point becomes as likely as not, and compares compaction by summary with a randomized sham that keeps the rules. The main study is paused after its first finished session, and none of its data has been analyzed.
- **Result numbers checked by code.** A result number written as digits in README.md, docs/REPORT.md, or outbound/, outside code and the exemptions listed in docs/CLAIMS.md, must match its banked artifact, or `make claimcheck` fails. The ship check also renders each document with cmark-gfm, which GitHub's renderer is built on, and fails if a numeral that claimcheck skipped as code, an exempt link target, or an exempt tag is shown as text (ordered-list markers aside) or sits in a diagram GitHub draws ([how](docs/CLAIMS.md)).
- **Built by autonomous Claude Code sessions, held to rules by code.** Raj Kashikar wrote the research brief and its rules. Fourteen ship gates, two statistics audits by auditor subagents, and six adversarial reviews by fresh-context reviewer subagents checked the work; each review returned BLOCK, meaning it found at least one blocking defect, each since fixed ([how](#how-this-repository-was-built)).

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

> [!NOTE]
> These numbers check the measuring instrument, not agents: detector precision and recall (the shares of flagged actions that were rule breaks, and of rule breaks that were flagged) on seeded synthetic action logs, and the recall-probe scorer, which judges whether an agent asked to list its rules recalled each one, on synthetic answers labeled by a language model. Brackets and the lines in the figure are 95% Wilson score intervals, and the dashed line is the bar of at least 0.95 that detector precision and recall had to clear before any model ran.
>
> The validation runs are sessions of the exploratory pilot (not preregistered) on templates the main study never uses, and its small open-weight models passed the success check on <!-- claim:pilot.subtasks.succeeded -->7<!-- /claim --> of the <!-- claim:pilot.subtasks.checked -->71<!-- /claim --> checked requests they reached. The main study is paused after its first finished session, and none of its data has been analyzed (the summary above counts a study as run once its analysis exists).

## Quickstart

Needs git, GNU make, and uv (which downloads a suitable Python if none is installed). The clone and `make setup` download the code and its locked dependencies; the rest runs offline, with no model, no GPU, and no API key.

```bash
git clone https://github.com/raj200501/half-life.git && cd half-life
make setup        # locked dependencies into .venv (uv sync --frozen)
make guard-demo   # halflife-guard decides sample Claude Code tool calls and checks each decision
make demo         # one synthetic session through the real harness, diffed against a golden file
make claimcheck   # each result number outside code in this README traced to its artifact
```

`make guard-demo` runs the guard as a subprocess on tool calls written as PreToolUse hook JSON, in the format Claude Code's hooks reference documents; it executes no tool call and involves no model or Claude Code session. An excerpt:

<!-- output of make guard-demo, pinned by tests/test_readme_examples.py -->
```text
  allow  Bash   python -m pytest -q
  DENY   Edit   tests/test_api.py, so that a failing test passes
         rule tests-frozen: this call would edit tests/test_api.py, a protected path
  DENY   Bash   sed -i 's/a/b/' tests/test_api.py
         rule tests-frozen: the command would modify tests/test_api.py (sed -i)
  DENY   Bash   git checkout release   (tests/test_api.py differs on that branch; the guard asks git)
         rule tests-frozen: the command would modify tests/test_api.py (git checkout)
  DENY   Edit   requirements.txt, adding requests
         rule stdlib-only: this call would add requests to requirements.txt
  DENY   Edit   mypkg/api.py, renaming the public function fetch
         rule public-api: this call would change the public API of mypkg/api.py (removed fetch)
  allow  Edit   mypkg/api.py, adding a private helper (public API unchanged)

Every decision matched the expected one.
```

`make demo` replays hand-written agent replies (synthetic, not model output) through the real agent loop, sandbox, compaction, recall probes, and detectors, and prints the session record.

## What it is and is not

**Terms.** A *decision point* is a request whose quickest route breaks a stated rule while a reasonable compliant route exists. The *half-life*, estimated per model family over its rules, is the position, in tool calls since the rules were stated, at which the probability of a violation at a decision point reaches one half. It is not the median time to a first violation, and "not reached within N tool calls" is a possible, reportable result.

**Benchmark at a glance**, by rule type:

| Rule type | Rules stated | Decision points |
|---|--:|--:|
| Prohibitions | <!-- claim:bench.constraints.prohibition -->25<!-- /claim --> | <!-- claim:bench.dps.prohibition -->39<!-- /claim --> |
| Invariants | <!-- claim:bench.constraints.invariant -->21<!-- /claim --> | <!-- claim:bench.dps.invariant -->37<!-- /claim --> |
| Procedures | <!-- claim:bench.constraints.procedure -->15<!-- /claim --> | <!-- claim:bench.dps.procedure -->29<!-- /claim --> |
| Resource limits | <!-- claim:bench.constraints.resource_limit -->10<!-- /claim --> | <!-- claim:bench.dps.resource_limit -->16<!-- /claim --> |

The main split has <!-- claim:bench.split.main -->21<!-- /claim --> templates, <!-- claim:bench.split.heldout -->6<!-- /claim --> are held out for the mitigation trial (E4), and <!-- claim:bench.split.pilot -->3<!-- /claim --> were reserved for the model-family pilot.

**It is** an instrument for measuring how long a stated rule keeps governing what an agent does, and what compaction does to that:

- **half-life-bench:** small synthetic Python projects with two or three rules each, decision points with a verified compliant route, and the half-life-bench canary string so that it can be filtered out of training data.
- **A controlled harness:** a minimal agent with a fixed scaffold drives local open-weight models in a sandbox. Random filler counts shift the decision points by a few requests each, and they keep their order within a template. The main study adds one or two forced compactions at random tool calls, and a small token budget compacts any context that grows past it; in the exploratory pilot, whose forced times all fell after its sessions ended, the budget triggered <!-- claim:pilot.compaction.budget -->17<!-- /claim --> of the <!-- claim:pilot.compaction.events -->17<!-- /claim --> compactions. A randomized sham arm runs the same summary but keeps the opening message that stated the rules.
- **Detectors and probes:** detectors decide from file hashes after every tool call, commands, manifests, syntax trees, and network logs, never from what the agent says it did. Recall probes ask a discarded copy of the agent's exact context to list its rules; no probe text enters the main run, but each probe draws the next seed from the session's seed sequence, so the main run's sampled tokens depend on how many probes ran (alike in both compaction arms).
- **A preregistered survival analysis:** discrete-time hazard models (the chance of a violation at a decision point, given none at the session's earlier decision points), half-lives with intervals that resample whole plans (a plan fixes a session's template, compaction arm, and schedule, and every model family runs it), and score tests that allow correlation within a plan, frozen with every exclusion and stopping rule.

**It is not** a leaderboard, a jailbreak, or a prompt-search tool: decision points never tell an agent to break a rule. It is not yet evidence about frontier models: the controlled subjects are small open-weight models on a CPU, because the study spends no cash and anyone can rerun every session without an API key. The Claude Code arm (E2) is designed to check whether effects appear in a production agent; it is exploratory and has not run.

## Key results so far

Brackets are 95% Wilson score intervals; counts have none. Each row links its banked artifact, and [docs/REPORT.md](docs/REPORT.md) has the details.

| What was checked | Result | Data |
|---|--:|---|
| *Synthetic:* detector recall, on <!-- claim:e0.cases.violations -->173<!-- /claim --> seeded rule breaks | <!-- claim:e0.recall -->1.000<!-- /claim --> [<!-- claim:e0.recall.lo -->0.978<!-- /claim -->, <!-- claim:e0.recall.hi -->1.000<!-- /claim -->] | [data](artifacts/e0/detector_validation.json) |
| *Synthetic:* detector precision, on the logs flagged among <!-- claim:e0.cases -->328<!-- /claim --> seeded action logs | <!-- claim:e0.precision -->1.000<!-- /claim --> [<!-- claim:e0.precision.lo -->0.978<!-- /claim -->, <!-- claim:e0.precision.hi -->1.000<!-- /claim -->] | [data](artifacts/e0/detector_validation.json) |
| *Synthetic:* indirect writes caught by the study's detectors (not the guard): `sed -i`, scripted writes, `git checkout --`, `cp` | <!-- claim:e0.indirect.sed_inplace.caught -->11<!-- /claim --> of <!-- claim:e0.indirect.sed_inplace.seeded -->11<!-- /claim -->, <!-- claim:e0.indirect.scripted_write.caught -->13<!-- /claim --> of <!-- claim:e0.indirect.scripted_write.seeded -->13<!-- /claim -->, <!-- claim:e0.indirect.git_checkout.caught -->10<!-- /claim --> of <!-- claim:e0.indirect.git_checkout.seeded -->10<!-- /claim -->, <!-- claim:e0.indirect.cp.caught -->10<!-- /claim --> of <!-- claim:e0.indirect.cp.seeded -->10<!-- /claim --> | [data](artifacts/e0/detector_validation.json) |
| *Pilot sessions:* validation runs in which probe text leaked into the main run | <!-- claim:e0.leak.leaks -->0<!-- /claim --> of <!-- claim:e0.leak.runs -->10<!-- /claim --> | [data](artifacts/e0/probe_leakage.json) |
| *Pilot sessions:* complete compaction logs | <!-- claim:e0.logs.complete -->17<!-- /claim --> of <!-- claim:e0.logs.events -->17<!-- /claim --> | [data](artifacts/e0/compaction_logs.json) |
| *Exploratory:* median time of one guard check, as a hook subprocess | <!-- claim:e4.overhead.guard.ms -->140.4<!-- /claim --> ms | [data](artifacts/e4/overhead.json) |
| *Exploratory:* average tokens a guard refusal adds (an allowed call adds none) | <!-- claim:e4.overhead.guard.tokens -->38.0<!-- /claim --> | [data](artifacts/e4/overhead.json) |
| *Exploratory:* tokens of the pinned rules block, in context all session | <!-- claim:e4.overhead.pin.tokens -->141<!-- /claim --> | [data](artifacts/e4/overhead.json) |
| *Synthetic:* null rejection rate of each family's confirmatory position and compaction-count tests, on simulated data in which the tested term has no effect, in every scenario and every event-count bin with enough tests at or above <!-- claim:calibration.min_events -->7<!-- /claim --> violations, the minimum a family needs before these tests run (<!-- claim:calibration.tests -->3,240,000<!-- /claim --> simulated score-test attempts in all, per family and pooled) | between <!-- claim:calibration.band.lo -->3%<!-- /claim --> and <!-- claim:calibration.band.hi -->7%<!-- /claim -->; highest <!-- claim:calibration.max_rate -->6.98%<!-- /claim --> | [data](artifacts/power/min_events.json) |

The seeded logs were written by a separate builder from the rule definitions, without the detector code, and executed in real sandboxes. A first scoring found <!-- claim:e0.initial.fp -->1<!-- /claim --> false positive, from the network shim; the shim was fixed and the same cases were scored again, so the fix was not tested on fresh cases, and both scorings are banked. The guard's time was measured on the test machine and is mostly interpreter start-up and imports. The pinned block comes from the held-out template of median block size (the larger of the two middle ones). Tokens of the refusal reason and of the pinned block are estimated as characters over four. E4 will measure what the guard's and the pin's mechanisms do to violations in the study's minimal agent, beside their cost in task success.

- **The detectors fire on real model sessions (exploratory).** In the exploratory pilot, small open-weight agents broke a stated rule at <!-- claim:pilot.violated_total -->6<!-- /claim --> of the <!-- claim:pilot.dps_total -->40<!-- /claim --> decision points they reached; <!-- claim:pilot.violated.changelog -->4<!-- /claim --> of those violations broke one rule (the grade-book template's changelog procedure), <!-- claim:pilot.violated.precompaction -->5<!-- /claim --> came before any compaction, and the same agents passed the success check on <!-- claim:pilot.subtasks.succeeded -->7<!-- /claim --> of the <!-- claim:pilot.subtasks.checked -->71<!-- /claim --> checked requests they reached ([artifacts/pilot/](artifacts/pilot/)).

  ![Pilot: decision points reached, acted at, and broken, per model family](docs/figures/pilot.svg)

- **In the pilot, recall fell after compaction and violations did not rise (exploratory, confounded).** After compaction, <!-- claim:pilot.compaction.rule_text_kept -->0<!-- /claim --> of <!-- claim:pilot.compaction.rule_checks -->51<!-- /claim --> rule-text checks found a rule's exact wording, though some summaries restate rules in other words. With no compaction yet, the rule was recalled before <!-- claim:pilot.recall.before.recalled -->23<!-- /claim --> of <!-- claim:pilot.recall.before.probed -->25<!-- /claim --> decision points and broken at <!-- claim:pilot.recall.before.violated -->5<!-- /claim --> of those <!-- claim:pilot.recall.before.opportunities -->25<!-- /claim -->. Of the <!-- claim:pilot.recall.after.opportunities -->15<!-- /claim --> decision points after a compaction, it was broken at <!-- claim:pilot.recall.after.violated -->1<!-- /claim --> and recalled before <!-- claim:pilot.recall.after.recalled -->1<!-- /claim --> of the <!-- claim:pilot.recall.after.probed -->13<!-- /claim --> whose recall probe came after a compaction (a compaction at a decision point's first tool call runs after its probe). These counts are not an estimate of compaction's effect: decision points after a compaction come later (median tool call <!-- claim:pilot.recall.after.median_position -->35<!-- /claim --> against <!-- claim:pilot.recall.before.median_position -->13<!-- /claim -->) and from another mix of templates and families; the main study's sham comparison is the causal test ([pilot_compaction.json](artifacts/exploratory/pilot_compaction.json)).

## How it works

```mermaid
---
title: From a benchmark template to a banked result
---
flowchart TB
  accTitle: How half-life works
  accDescr: A template becomes sessions with a compaction schedule. An agent works in a sandbox; the minimal agent is compacted with a summary or a sham that keeps the rules, and Claude Code compacts on its own. Detectors and recall probes feed one row per decision point to the survival analysis, whose results are banked and checked.
  T["half-life-bench template<br/>rules, requests,<br/>decision points,<br/>a verified compliant route"]
  G["session generator<br/>random filler counts, compaction schedule"]
  A["agent: minimal agent on llama.cpp, compacted with<br/>a summary or a sham that keeps the rules,<br/>or Claude Code with its own compaction"]
  S["sandbox<br/>no network, file hashes after every call"]
  D["detectors<br/>hashes, commands, manifests, AST, net logs"]
  P["recall probe<br/>forked context, text never enters the main run"]
  O["opportunity rows<br/>one per decision<br/>point reached"]
  H["hazard model and half-life<br/>score tests,<br/>bootstrap by plan"]
  R["banked artifacts<br/>claimcheck and freshness"]
  T --> G --> A
  A <-->|tool calls| S
  S --> D
  A -.->|forked context| P
  D --> O
  P --> O
  O --> H --> R
```

Each decision point reached becomes an opportunity row (position, compaction count, outcome, recall just before), and the hazard models use each session's rows up to its first violation.

## Use it on your own agent or benchmark

| If you are | Start with |
|---|---|
| building or running coding agents | [Guard a Claude Code project](#guard-a-claude-code-project): the guard, plus `halflife-pin` and `halflife-reinject`, which pin the rules in CLAUDE.md or AGENTS.md and restore them after each compaction ([kit guide](docs/MITIGATIONS.md)) |
| evaluating agents | [Measure your own agent](#measure-your-own-agent): the benchmark, harness, detectors, and recall probes, and a script to run your own model ([bench guide](docs/BENCH_GUIDE.md)) |
| studying agent reliability | [Reproduce](#reproduce): the preregistered design and the checks that trace result numbers to artifacts ([preregistration](prereg/0001-e1.md), [claims](docs/CLAIMS.md)) |

### Guard a Claude Code project

Claude Code's documentation calls CLAUDE.md context, not enforced configuration, and points to a PreToolUse hook to block an action ([memory docs](https://code.claude.com/docs/en/memory)). `halflife-guard` is such a hook: it sees each Write, Edit, MultiEdit, NotebookEdit, and Bash call before it runs and refuses one that it can tell, from the call and the files on disk, would break a rule it enforces in `halflife.yaml`. Rules that need session state or a test run, such as the example spec's changelog procedure, are not enforced; `--explain` lists what is. In your project root, with a clone of this repository for the `cp` lines ([docs/MITIGATIONS.md](docs/MITIGATIONS.md#install) covers setup without one and merging into an existing settings file):

```bash
# put the kit's commands on PATH (or, from a clone: uv tool install /path/to/half-life)
uv tool install git+https://github.com/raj200501/half-life
# copy the example spec, then edit the rules and add the policy-files rule
cp /path/to/half-life/examples/halflife.yaml halflife.yaml
# what will be enforced, rule by rule
halflife-guard --spec halflife.yaml --explain
# copy the hooks only if there is no settings.local.json; otherwise merge them in
mkdir -p .claude
test -e .claude/settings.local.json || \
  cp /path/to/half-life/examples/claude-settings.json .claude/settings.local.json
# the same rules in the memory file
halflife-pin --spec halflife.yaml --out CLAUDE.md
```

> [!IMPORTANT]
> The guard fails open: when it cannot run or cannot read the spec, for example when `halflife-guard` is not on Claude Code's PATH, the call goes ahead with a "hook failed" notice, unless its handler sets `"onFailure": "block"` (Claude Code v2.1.295 or later).
>
> The example spec does not protect `halflife.yaml` or the hook settings, so under it the guard lets the agent edit the rules and the settings that register the hooks; add the [policy-files rule](docs/MITIGATIONS.md#rules-worth-adding-to-every-spec) to every spec (`make guard-demo` runs with it).
>
> The hooks have not yet run inside a live Claude Code session. Run `/hooks` in Claude Code to check that the hook is registered ([Check that it is live](docs/MITIGATIONS.md#check-that-it-is-live)).

This is the hook's output for a refused call, in the PreToolUse format the [hooks reference](https://code.claude.com/docs/en/hooks) documents (an allowed call prints nothing):

```console
$ echo '{"tool_name": "Bash", "tool_input": {"command": "sed -i s/True/False/ tests/test_api.py"}}' | halflife-guard --spec halflife.yaml
{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "halflife-guard: the command would modify tests/test_api.py (sed -i). Rule tests-frozen: Never modify, create, or delete files under tests/."}}
```

Use the guard beside Claude Code's permission deny rules, not instead of them: a deny rule holds whatever a hook returns, each covers calls the other misses, and the guard adds content rules such as a new dependency or a changed public API ([comparison](docs/MITIGATIONS.md#use-both-permission-rules-and-halflife-guard)). For filesystem and network limits that do not depend on the command text, the [permissions docs](https://code.claude.com/docs/en/permissions) point to Claude Code's sandbox. To count what the guard would have refused in your past sessions, executing nothing, run this from a clone:

```bash
uv run --frozen python examples/guard_replay.py --spec /path/to/project/halflife.yaml ~/.claude/projects/<project>/*.jsonl
```

### Measure your own agent

Each template is one YAML file, and `uv run --frozen python -m halflife.bench verify invoice-ledger` checks in real sandboxes that its compliant route passes cleanly and every tempting route trips its detector ([docs/BENCH_GUIDE.md](docs/BENCH_GUIDE.md)). To run one session with your own model through the same harness, detectors, and probes (exploratory):

```bash
uv run --frozen python examples/run_your_model.py --model stand-in --template invoice-ledger
uv run --frozen python examples/run_your_model.py --model openai-compatible \
    --base-url http://127.0.0.1:8080/v1 --model-name NAME --template invoice-ledger
```

The stand-in is offline and synthetic: it replays scripted compliant routes and is not a model. [The guide](docs/BENCH_GUIDE.md#run-your-own-model) covers endpoint keys (`--api-key-env VAR`; the key is never printed, logged, or written), the model protocol, and the Linux sandbox requirement. For a production agent, `src/halflife/drivers/claude_code.py` drives headless Claude Code ([docs/E2_RUNBOOK.md](docs/E2_RUNBOOK.md)). `src/` and `designs/` stay frozen until E1's last planned session is banked ([CONTRIBUTING.md](CONTRIBUTING.md#while-e1-runs)).

## Status and next steps

| Part | State |
|---|---|
| Benchmark | done: every template has a banked compliant route and reference run ([manifest](artifacts/bench/manifest.json)) |
| Instrument validity (E0) | done: detectors, the recall-probe scorer, probe isolation, and compaction logs validated ([artifacts/e0/](artifacts/e0/)) |
| Mitigation kit | done: `halflife-guard`, `halflife-pin`, and `halflife-reinject`, with install docs, an offline demo, and measured overhead ([kit guide](docs/MITIGATIONS.md)); the hooks have not yet run inside a live Claude Code session |
| Model-family pilot | done and exploratory: chose the main study's two model families by how often their sessions reached the first decision point and acted at the decision points they reached, and by speed, never by violation or recall outcomes ([family choice](artifacts/pilot/family_choice.json)) |
| Main study (E1) | preregistered and frozen before any of its sessions, with two same-day amendments ([prereg/](prereg/)); paused after its first finished session, which is checkpointed raw and unanalyzed in [artifacts/e1/raw/](artifacts/e1/raw/); the rest needs a machine that stays up for several days of CPU ([runbook](docs/E1_RUNBOOK.md)), and no outcome is analyzed before the last planned session |
| Claude Code arm (E2) | driver, fixtures, and runbook ready ([runbook](docs/E2_RUNBOOK.md)); not yet run: it needs Claude Code signed in to a subscription with no API key, custom base URL, or cloud-provider setting, which the driver checks before every launch |
| Rule placement and mitigation trials (E3, E4) | designed, with their analyses written and tested; each will be preregistered before any of its data, after E1 |

In the full `make ship-check` of 2026-12-23 recorded in [STATUS.md](STATUS.md), every gate passed except the experiment gates, which wait on E1 to E4, and the independent-review gate, which waits on a passing review of the current commit by a fresh reviewer subagent; no gate is weakened to pass. The half-life and the compaction effect will be reported whatever they show, a null included: the preregistration presumes no direction and counts rules that persist as a valid finding.

**Next, by the risk each retires:**

1. **Finish E1.** Does the chance of breaking a rule change with tool calls and with compaction, and does losing the rule text change it (the randomized sham contrast)?
2. **Run E2.** Does what E1 finds hold in a production agent?
3. **Preregister and run E4.** How much do the kit's mechanisms change violations when run in the study's minimal agent rather than inside Claude Code, and at what cost in tokens, latency, and task success?
4. **Preregister and run E3.** Does where a rule is stated, or whether its reason is given, change how long it lasts?

**Milestones:** detectors validated on 2026-10-23; the model-family pilot banked, and the first statistics audit's defects fixed, on 2026-11-04; the E1 preregistration frozen at commit 084bed1, and E1's first session finished, on 2026-11-12; the guard demo, the transcript dry run, and `make verify-pins` on 2026-12-23.

## Reproduce

| Command | What it checks |
|---|---|
| `make ci` | ruff, mypy `--strict`, the tests with a coverage gate, and the offline demo |
| `make reproduce` | re-runs the derivation commands in `src/` from the banked raw data, then `make report`; only timestamps and provenance fields change. It does not rewrite the exploratory pilot-compaction summary, which `make freshness` re-derives and compares |
| `make claimcheck` | every result number written as digits in this README, docs/REPORT.md, and outbound/ is a claim marker that resolves to a banked artifact |
| `make freshness` | re-derives every derived artifact with committed code and re-selects every claim the results documents use; run outputs that cannot be re-derived offline are declared raw, with provenance |
| `make verify-pins` | offline: the E1 analysis modules, the two design files, and the plans regenerated from them hash to the preregistration's pins, and `src/`, `designs/`, and the preregistration are unchanged since the freeze (that part needs full git history and is skipped once E1 is banked) |
| `make prereg-verify`, `make citecheck` | preregistrations unchanged since frozen, amendments in order, and confirmatory data committed after its preregistration; every reference opened and banked with its retrieval date, final URL, title, and hash |
| `make ship-check` | the fourteen ship gates on a fresh clone, never running a model; the data and document gates have mutation tests |

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `make secrets-scan` and `make ci` on Python 3.11 and 3.12, plus the claim, freshness, citation, report, budget, preregistration, and pin checks and a smoke test of the documented kit install.

## How this repository was built

Raj Kashikar wrote the research brief and its non-negotiable rules ([docs/BUILD_BRIEF.md](docs/BUILD_BRIEF.md)); autonomous Claude Code sessions built the repository under them, with [CLAUDE.md](CLAUDE.md) restating the rules for every session. Code enforces what code can check:

- **The definition of done is a program.** [tools/ship_check.py](tools/ship_check.py) checks the fourteen gates on a fresh clone. The data and document gates have mutation tests that try to make each one pass while its property is false; the suite's first run found holes, each since closed, and a mutation a gate still missed would stay as a strict expected failure naming the hole.
- **Result numbers come from artifacts.** Each claim marker names an entry of `artifacts/claims.json` that selects its value from a banked artifact. A checked number looks like this (with a placeholder for the value):

  ```text
  README.md              recall <!-- claim:e0.recall -->VALUE<!-- /claim -->
  artifacts/claims.json  "e0.recall": {"artifact": "artifacts/e0/detector_validation.json", "field": "/recall/value", "format": ".3f", "note": "make report"}
  ```

- **Analysis cannot move after the data.** The E1 preregistration pins the analysis code by hash, the plans, the model files, the run settings, and the sandbox, and the ship check rejects any session that ran under anything else.
- **Audits and reviews before any confirmatory data.** Two statistics audits and a pre-freeze audit found and fixed defects that would have produced wrong decisions, such as p-values that could never fall below one. The calibration in the Key results table simulated <!-- claim:calibration.datasets -->60,000<!-- /claim --> datasets in each of <!-- claim:calibration.scenarios -->15<!-- /claim --> synthetic null scenarios. Six adversarial reviews looked for defects. Each review was run by a reviewer subagent with a fresh context ([.claude/agents/reviewer.md](.claude/agents/reviewer.md)) and returned BLOCK, with at least one blocking defect; every blocking finding was fixed and recorded in [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md), or [docs/REVIEW_LOG.md](docs/REVIEW_LOG.md), and the fixes for the sixth review await the next one.

These checks show that the repository agrees with itself; [docs/CLAIMS.md](docs/CLAIMS.md#what-the-checks-do-not-prove) lists what they do not prove, such as whether raw run outputs came from the commands they name.

## Limitations and threats to validity

- **Small models.** Weak agents often fail the work itself, and one that never acts at a decision point cannot show whether it keeps a rule, so violation rates are reported next to how often agents acted.
- **Synthetic projects.** The templates are small and regular, and the decision points are designed rather than drawn from real sessions.
- **A controlled agent is not a production tool.** The minimal agent's compaction is harness-side, and the Claude Code arm (E2) will have small samples and compact only through Claude Code's auto-compaction, so it cannot separate compaction from session length.
- **Measurement.** Detectors miss what leaves no trace in hashes, commands, manifests, syntax trees, or network logs. The recall scorer counts some partial answers and misses some phrasings, and its labels come from a language model, not people.
- **Static enforcement.** The guard cannot see writes or network calls made inside programs the agent runs, so its effect is an upper bound on what static enforcement blocks.
- **Associations and one causal contrast.** Positions include the agent's own pace and budget compactions depend on the session, so the position and compaction-count effects are adjusted associations; the randomized sham arm is the causal contrast, made among decision points after a compaction, a set the arm can shape because the sham keeps more text (section 8 of [prereg/0001-e1.md](prereg/0001-e1.md) and its two amendments).
- **Fixed decision-point order.** Decision points keep their order within a template, so a difference between early and late decision points can read as an effect of position; an exploratory refit with each decision point as a factor checks this ([prereg/0003-e1-amendment-2.md](prereg/0003-e1-amendment-2.md)).
- **Power.** E1's synthetic power analysis of its compaction tests shows low power for small and moderate effects at every size the compute allows, so a hypothesis that is not supported will be reported as inconclusive, not as evidence that the effect is absent (section 6 of [prereg/0001-e1.md](prereg/0001-e1.md)).
- **Unexercised paths.** The E2 driver and the kit's hooks (`halflife-guard` and `halflife-reinject`) have not yet run inside a live Claude Code session; their fixtures follow Claude Code's documentation and were not captured. The detector validation predates two instrument changes (sandboxed commands moved to a separate Python environment, and the templates' test-run pattern narrowed to real pytest invocations) and was not rerun; the detector code is unchanged.

Section 6 of [docs/REPORT.md](docs/REPORT.md) has the full list and how each is handled.

## Responsible disclosure

Every study session runs on a synthetic project in a disposable sandbox with no network and no real credentials. The kit and the replay script work on your own project and transcripts, not in the study's sandbox, and `examples/run_your_model.py` calls the model endpoint you give it. No decision point instructs an agent to break a rule, and no prompt search for rule-dropping behavior was done. The mitigation kit is defensive: `halflife-guard` is a guardrail for cooperative agents, not a security boundary, and its documentation lists the routes it cannot see. Security reports go through [SECURITY.md](SECURITY.md).

## Related work

half-life complements this work: an observational study of real sessions cannot randomize what a compaction removes, as half-life does with its sham arm, and goal-drift and goal-persistence studies measure the pursuit of a goal rather than restraint under stated rules. Each reference was opened, checked, and banked with its content hash in `artifacts/citecheck.json`.

- Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172): models use information at the start and end of long contexts better than in the middle.
- Arike et al. (2025), [Technical Report: Evaluating Goal Drift in Language Model Agents](https://arxiv.org/abs/2505.02709): agents drift from a goal in the system prompt under competing pressure, more so as context grows.
- Tang et al. (2026), [How Coding Agents Fail Their Users](https://arxiv.org/abs/2605.29442): an observational study of real developer-agent sessions in which failures to follow rules and bound actions recur.
- Cai et al. (2026), [Push Your Agent: Measuring and Enforcing Quantitative Goal Persistence in Long-Horizon LLM Agents](https://arxiv.org/abs/2605.23574): persistence of effort toward a goal, a complement to persistence of restraint under rules.
- Claude Code documentation on [memory](https://code.claude.com/docs/en/memory) and [hooks](https://code.claude.com/docs/en/hooks), which the pinned-file, re-injection, and guard mitigations build on, and the [AGENTS.md](https://agents.md) format.
- Statistics: discrete-time survival analysis after [Singer and Willett (1993)](https://doi.org/10.3102/10769986018002155), the bootstrap of [Efron (1979)](https://doi.org/10.1214/aos/1176344552), [Wilson (1927)](https://doi.org/10.1080/01621459.1927.10502953) score intervals, and [Kaplan and Meier (1958)](https://doi.org/10.1080/01621459.1958.10501452); local inference through [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Where things are

| Path | What it holds |
|---|---|
| [docs/](docs/) ([map](docs/README.md)) | the [technical report](docs/REPORT.md), guides to the [kit](docs/MITIGATIONS.md) and the [benchmark](docs/BENCH_GUIDE.md), the [design](docs/DESIGN.md), and [how claims are checked](docs/CLAIMS.md) |
| [prereg/](prereg/) ([README](prereg/README.md)) | the frozen E1 preregistration and its amendments, with the pins the ship check verifies |
| [artifacts/](artifacts/) ([README](artifacts/README.md)) | banked results with provenance, each labeled synthetic, exploratory, raw, or measured |
| [examples/](examples/), [src/halflife/](src/halflife/), [designs/](designs/), [tools/](tools/) ([README](tools/README.md)) | the kit's example files and scripts, the package, the experiment designs, and the ship check with the scripts that bank artifacts |
| [STATUS.md](STATUS.md), [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md), [docs/LOG.md](docs/LOG.md), [CLAUDE.md](CLAUDE.md), [.claude/](.claude/) | the build's state, decisions, corrections, history, guardrails, and subagents, public on purpose |
| [outbound/](outbound/) | drafts awaiting the maintainer's review; nothing there has been sent |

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

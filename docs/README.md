# docs/

**Start here**, by what you came to do (the repository's [README](../README.md) has the overview):

- **Guard a project:** [MITIGATIONS.md](MITIGATIONS.md), to install the policy guard and the other mitigations and see what each does not do.
- **Evaluate a model or agent:** [BENCH_GUIDE.md](BENCH_GUIDE.md), to run your own model on half-life-bench through the study's harness, or, for Claude Code itself, the headless driver in [E2_RUNBOOK.md](E2_RUNBOOK.md) (exploratory; not yet run inside a live Claude Code session).
- **Check the science:** [REPORT.md](REPORT.md) for the method, results, and limitations, and [prereg/](../prereg/) for the preregistrations.

The rest of this page maps the folder, grouped by purpose.

## Results and method

- [REPORT.md](REPORT.md): the technical report (method, experiments, results, limitations). Its abstract and sections 5.1 to 5.8 are generated from banked artifacts by `make report`; the rest, section 5.9 included, is written by hand.
- [DESIGN.md](DESIGN.md): how the modules fit together, the data flow, and the key definitions (tool call index, decision point, opportunity).
- [CLAIMS.md](CLAIMS.md): how claimcheck, freshness, prereg-verify, and citecheck read the repository, and what those checks do not prove.
- [ARTIFACTS.md](ARTIFACTS.md): the layout of every banked artifact that `make ship-check` verifies, gate by gate.
- [DATA.md](DATA.md): third-party data (the pinned model weights), its licenses, and the half-life-bench canary.
- `figures/`: the SVG figures that `make report` writes from banked artifacts. Do not edit them: `make report-check` fails on a figure changed by hand or a file the build does not write.

## Using it

- [MITIGATIONS.md](MITIGATIONS.md): the four mitigations for real agent tools (policy guard, pinned memory file, re-injection after compaction, rule-preserving compaction): install, use, limits, and measured overhead.
- [BENCH_GUIDE.md](BENCH_GUIDE.md): writing half-life-bench templates and running your own model on the bench.

## Running the experiments

- [E1_RUNBOOK.md](E1_RUNBOOK.md): running the preregistered main study (E1) on a machine that stays up for several days.
- [E2_RUNBOOK.md](E2_RUNBOOK.md): running the Claude Code arm (E2) on your own Linux machine with a Claude subscription login.

The preregistrations themselves are in [prereg/](../prereg/).

## Build records

- [BUILD_BRIEF.md](BUILD_BRIEF.md): the kickoff brief the autonomous build started from.
- [PLAN.md](PLAN.md): milestones mapped to the ship gates, with risks and fallbacks.
- [LOG.md](LOG.md): history moved out of [STATUS.md](../STATUS.md).
- [REVIEW_LOG.md](REVIEW_LOG.md): non-blocking issues raised in each review, dated, with their resolution once addressed.

Every deviation from the brief, assumption, and interpretation is in [DECISIONS.md](../DECISIONS.md), and every changed or withdrawn claim in [CORRECTIONS.md](../CORRECTIONS.md).

### About BUILD_BRIEF.md

BUILD_BRIEF.md is the prompt the autonomous Claude Code build started from, kept verbatim. It is never edited: its SHA-256 is in BUILD_BRIEF.sha256, and `sha256sum -c docs/BUILD_BRIEF.sha256`, run from the repository root, checks it. Its opening lines describe the repository before the build (a brief, not a finished project, in a private repository) and address the owner with launch steps; they are kept as written. Its section 6 is the Definition of Done that `make ship-check` checks, and its section 9 lists the rules the build follows.

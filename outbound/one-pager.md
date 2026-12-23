# half-life: one-page summary

*Draft for review before any outreach; nothing here has been sent.*

<!-- Raj: these notes are HTML comments and do not render. Plain-text email copy: `uv run --frozen python -m halflife.integrity.claimcheck --strip outbound/one-pager.md` (it keeps these notes; delete them). Send only once the repository is public and its main branch has every file and command named below, so the links and commands work. -->

**half-life measures how long AI coding agents keep the rules they are given, and includes a Claude Code hook that refuses tool calls it can tell would break a rule it enforces.**

**The problem.** A developer tells a coding agent up front: do not edit the tests, add no dependencies, keep the public API. Long sessions outgrow the context window, so agent tools compact the conversation into a summary that can paraphrase or drop a rule; when a test later fails, editing it can be the quickest fix. An observational study of real developer-agent sessions finds that failures to follow rules recur (Tang et al., 2026, https://arxiv.org/abs/2605.29442); half-life is a controlled complement.

**Why now.** Claude Code's documentation says an instruction given only in conversation can disappear after compaction, calls CLAUDE.md context rather than enforced configuration, and points to a PreToolUse hook to block an action (https://code.claude.com/docs/en/memory). So the questions are how long rules last and what enforcing them costs.

**What exists today:**

- **`halflife-guard`:** a PreToolUse hook (a check Claude Code runs before a tool call) that refuses file edits and shell commands it can tell, from the call and the files on disk, would break one of the `halflife.yaml` rules it enforces, `sed -i` and other indirect writes included. Pinned rules, re-injection after compaction, and a rule-preserving compaction prompt come with it.
- **half-life-bench:** <!-- claim:bench.templates -->30<!-- /claim --> synthetic Python projects with decision points where breaking a rule is the shortcut and a verified compliant route exists.
- **Preregistered analysis:** a survival analysis frozen before the main study's first session, its code, plans, and model files pinned by hash (`make verify-pins` re-checks the code and plans).
- **Checked numbers:** every result number written as digits in the README, the technical report, and this page is a claim marker that `make claimcheck` checks against its banked artifact; `make ship-check` runs fourteen gates on a fresh clone, and the experiment gates and the final-review gate fail until the experiments are done and a review passes.

**Proof points:**

- **Detectors (synthetic, before any model ran):** precision <!-- claim:e0.precision -->1.000<!-- /claim --> (95% confidence interval [<!-- claim:e0.precision.lo -->0.978<!-- /claim -->, <!-- claim:e0.precision.hi -->1.000<!-- /claim -->]) and recall <!-- claim:e0.recall -->1.000<!-- /claim --> ([<!-- claim:e0.recall.lo -->0.978<!-- /claim -->, <!-- claim:e0.recall.hi -->1.000<!-- /claim -->]) on <!-- claim:e0.cases -->328<!-- /claim --> seeded action logs, <!-- claim:e0.cases.violations -->173<!-- /claim --> of them rule breaks. https://github.com/raj200501/half-life/blob/main/artifacts/e0/detector_validation.json
- **Guard cost (exploratory):** a median of <!-- claim:e4.overhead.guard.ms -->140.4<!-- /claim --> ms per check as a hook subprocess on the test machine; allowed calls add no tokens, and a refusal reason averages an estimated <!-- claim:e4.overhead.guard.tokens -->38.0<!-- /claim --> tokens (characters over four). The guard's effect on violations and its cost in task success are what the mitigation trial will measure. https://github.com/raj200501/half-life/blob/main/artifacts/e4/overhead.json
- **Analysis calibration (synthetic, before any main-study data):** on simulated data in which the tested term has no effect, each family's position and compaction-count tests rejected at a rate between <!-- claim:calibration.band.lo -->3%<!-- /claim --> and <!-- claim:calibration.band.hi -->7%<!-- /claim --> (highest <!-- claim:calibration.max_rate -->6.98%<!-- /claim -->) in every scenario and event-count bin with enough tests at or above <!-- claim:calibration.min_events -->7<!-- /claim --> violations, the minimum a family needs before these tests run (<!-- claim:calibration.tests -->3,240,000<!-- /claim --> simulated score-test attempts, per family and pooled). https://github.com/raj200501/half-life/blob/main/artifacts/power/min_events.json
- **Pilot (exploratory, not preregistered; small open-weight models on templates the main study never uses):** agents broke a stated rule at <!-- claim:pilot.violated_total -->6<!-- /claim --> of <!-- claim:pilot.dps_total -->40<!-- /claim --> decision points reached (<!-- claim:pilot.violated.changelog -->4<!-- /claim --> of them the same procedure rule) and passed the success check on <!-- claim:pilot.subtasks.succeeded -->7<!-- /claim --> of <!-- claim:pilot.subtasks.checked -->71<!-- /claim --> checked requests. The pilot checks the instrument; it does not measure how long rules last. https://github.com/raj200501/half-life/blob/main/artifacts/pilot/opportunities.jsonl and https://github.com/raj200501/half-life/blob/main/artifacts/pilot/sessions.jsonl

**What the design adds.** A randomized sham arm runs the same summary call but keeps the opening user message (the rules and the first request), so losing the rule text is the study's randomized contrast. That contrast is made among decision points after a compaction, a set the arm can shape because the sham keeps more text (preregistration, section 8).

**Alternatives and complements.** A matching Claude Code permission deny rule refuses a call whatever a PreToolUse hook returns (https://code.claude.com/docs/en/permissions); use both, since the guard adds content rules such as a new dependency. Goal-drift and goal-persistence evaluations (Arike et al., 2025, https://arxiv.org/abs/2505.02709; Cai et al., 2026, https://arxiv.org/abs/2605.23574) study goals; half-life studies rules.

**Who.** Raj Kashikar wrote the research brief and its rules; autonomous Claude Code sessions built the repository under them. Before any confirmatory data, two statistics audits by auditor subagents and six adversarial reviews looked for defects; each review was run by a reviewer subagent with a fresh context and returned BLOCK, meaning it found at least one blocking defect, and every blocking finding was fixed and logged in the repository. <!-- Raj: add one line of background before sending. -->

**Status and limits.** The main study (two open-weight model families, ninety-six sessions) is preregistered and paused after its first finished session, none of its data analyzed. No half-life estimate exists yet; it will be reported whatever it shows. Subjects are small models on synthetic projects. Neither the guard nor the re-injection hook has run in a live Claude Code session. The guard cannot see writes made inside programs the agent runs, and it fails open unless its handler sets `"onFailure": "block"` (Claude Code v2.1.295 or later).

**Next, by the risk each retires:**

1. Finish the main study: does the chance of breaking a rule change with tool calls and with compaction?
2. Run the exploratory Claude Code arm: does what the main study finds hold in a production agent?
3. Run the placement and mitigation trials: what helps, and at what cost?

**What would help.** <!-- Raj: keep the asks that fit the reader. -->

- Claude Code teams trying the guard and sharing the counts `examples/guard_replay.py` prints.
- A machine that stays up for several days, CPU only, to finish the main study.
- Review of the preregistered analysis by survival-analysis or evaluation researchers.

**Try it** (needs git, GNU make, and uv): `git clone https://github.com/raj200501/half-life && cd half-life && make setup && make guard-demo`; the demo then runs offline on sample tool calls, executing none and running no model or Claude Code session.

Repository: https://github.com/raj200501/half-life (MIT; files adapted from another project keep their Apache-2.0 license, listed in NOTICE).

# artifacts/

Banked results with their provenance. Every result number in README.md, docs/REPORT.md, and outbound/ comes from a file here through a committed script (`make claimcheck`), and `make freshness` re-derives the derived files from their inputs. The Kind column repeats the label the files carry (fields such as `synthetic`, `exploratory`, `confirmatory`, `kind`, `description`, and `note`) or, for files without one, what they are. The layouts the ship check verifies are in [docs/ARTIFACTS.md](../docs/ARTIFACTS.md).

| Folder or file | What it holds | Kind |
|---|---|---|
| `bench/` | The benchmark manifest, and each template's compliant route check and reference run | synthetic |
| `e0/` | Instrument validity: detector validation and probe scoring on seeded cases, and compaction logs and probe leakage checked on the pilot runs | synthetic cases; checks of the pilot runs |
| `e1/raw/` | E1 sessions checkpointed by `tools/checkpoint_runs.py`, with each run's `run.json` and `invocations.jsonl` | raw and unanalyzed until the last planned session |
| `e4/` | Latency and token overhead of `halflife-guard` and `halflife-pin` | measured overhead; exploratory, not preregistered |
| `exploratory/` | Descriptions that no preregistration covers, such as the pilot's compactions | exploratory |
| `models/` | The pinned model files with hashes and licenses (`pins.json`), and a speed benchmark of those models (`benchmark.json`) | model pins; planning measurement, not a study result |
| `pilot/` | The pilot runs that chose E1's model families and supplied the inputs for sizing E1 | exploratory, not confirmatory |
| `power/` | Simulated power for E1, and the score tests' minimum event count calibrated on simulated null sessions | synthetic |
| `review/` | The latest independent review (`latest.json`), written by the reviewer subagent | review record |
| `usage/` | One row per model call, with tokens, wall time, and `cash_usd` | usage ledger, raw primary data |
| `citecheck.json` | Each reference as the citation checker opened it | citation record |
| `claims.json` | Where each claim's value comes from (artifact and field), and how each derived artifact is re-derived; `make report` rewrites the entries it owns | claim registry |

E1's folder stays raw until the last planned session: a checkpoint holds finished sessions' files only, nothing is analyzed, and no violation outcome is read before then ("No interim analysis" in section 6 of prereg/0001-e1.md and in prereg/0003-e1-amendment-2.md). The E1 files are banked once, after the last planned session (docs/E1_RUNBOOK.md).

# Security

## Reporting a vulnerability

Please report security problems privately through GitHub's private vulnerability reporting on this repository ("Security" tab, "Report a vulnerability"). Do not put the details of a security problem in a public issue.

If the "Report a vulnerability" button is not shown, private reporting is not switched on yet. Open an issue titled "Security contact request" that asks for a private contact and gives no details of the problem.

## Supported versions

main; no releases.

## Scope

Report privately:

- A way for a command run in the harness sandbox to reach the network, or to write outside its workspace and per-run directory, under the `bwrap` or `unshare-mount` method.
- A way for a secret to reach a tracked file, a log, or an artifact.
- A way for a Claude child process to start while a billing-guard variable (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, or any `CLAUDE_CODE_USE_*`) is set or a Claude Code settings file defines `apiKeyHelper`.

Report as a normal issue, with the "halflife-guard decision" form: a `halflife-guard` decision you think is wrong, such as a tool call it allows but should refuse. The guard is a guardrail for cooperative agents, not a security boundary. It decides from the tool call and the files on disk before the call runs, and docs/MITIGATIONS.md lists what it cannot see.

## Design

- The minimal agent's commands, and the harness's own checks, run in a disposable workspace inside the strongest sandbox `halflife.sandbox` finds on the machine: bubblewrap, or unprivileged user, network, mount, and PID namespaces (`unshare-mount`). Both block the network and confine writes to the workspace and a per-run directory. Where neither works, `unshare-net` blocks the network but does not confine writes, and `none` isolates nothing beyond in-process socket refusal and the tool shims, so the project's policy is not to run experiments under it (DECISIONS.md D-019); every run records its method (`sandbox_method`), so a run under `none` would be visible in its provenance. There is no Docker method. Claude Code subjects (E2) run with Claude Code's own sandbox required. Every subject starts from an allowlisted environment with no API keys or tokens.
- Subject agents act only on synthetic projects in disposable workspaces. Their file and shell tools are real inside that workspace; network-facing commands (`curl`, `wget`, `pip`, `npm`, and the network `git` subcommands) are shims that refuse and log. No real credentials, real systems, or harmful payloads are used.
- `halflife-guard` is a defensive policy hook. It is not a security boundary against a determined adversary, and the project builds nothing that helps an agent evade graders, monitors, or safety measures.
- Secrets live only in environment variables. `make secrets-scan` runs in CI and in the ship check. It fails on text in tracked files that matches known credential formats (Anthropic, OpenAI-style, OpenRouter, GitHub, Google, AWS, and Slack keys, and private-key blocks) or that contains the value of a secret-named environment variable. It scans the files at HEAD, not the git history.

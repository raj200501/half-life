## What and why

<!-- One or two sentences. Link the issue or the DECISIONS.md entry if there is one. -->

## Checklist (CONTRIBUTING.md)

- [ ] Nothing under `src/` or `designs/` changes while E1 runs ("While E1 runs" in CONTRIBUTING.md), and `make verify-pins` passes.
- [ ] `make ci` passes: lint, typecheck, tests with coverage, offline demo.
- [ ] No hand-typed result numbers: every result number in README.md, docs/REPORT.md, and outbound/ comes from a banked artifact through a claim marker, and `make claimcheck` passes.
- [ ] Synthetic, procedurally generated, and mock data is labeled as such.
- [ ] No frozen preregistration is edited; a change to one is a new dated amendment under `prereg/`.
- [ ] A changed or withdrawn claim has a dated entry in CORRECTIONS.md.
- [ ] Assumptions, deviations, and interpretations are recorded in DECISIONS.md.
- [ ] No secrets in files, logs, artifacts, or command lines (`make secrets-scan`).
- [ ] Plain writing: no em dashes and no hype words.

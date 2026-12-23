# prereg/

Preregistrations, committed before any confirmatory data they cover exists. `make prereg-verify` (gate G11) checks the rules below against git history.

- **Names.** Each file is `prereg/NNNN-slug.md`, numbered without gaps from `0001` and committed in number order. README files are ignored; any other file here is a failure.
- **Frozen.** A preregistration is frozen by the commit that first adds it. After that it is never edited, renamed, or deleted, and the check compares it with that first commit.
- **Amendments.** A needed change is a new file with the next number, dated, that names the file it amends on an `Amends:` line. It is committed before any data it affects and reported as a deviation. prereg/0002-e1-amendment-1.md and prereg/0003-e1-amendment-2.md amend prereg/0001-e1.md (E1).
- **Confirmatory artifacts.** Every artifact marked confirmatory names its preregistration, and that preregistration's first commit must come before the artifact's first commit.
- **Pins.** The last section of prereg/0001-e1.md holds SHA-256 pins for the E1 analysis code, designs, plans, and model files. `make verify-pins` checks the code, design, and plan pins against a checkout.

Both checks read first commits from git history, so run them in a full clone. In a shallow clone, run `git fetch --unshallow` first.

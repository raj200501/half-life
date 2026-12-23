#!/usr/bin/env python3
"""Check that this checkout matches what the E1 preregistration froze (``make verify-pins``).

Section 10 of prereg/0001-e1.md, its last, holds a JSON block of pins. This check reads that
block and compares, offline:

1. **Analysis code.** The SHA-256 of every module the E1 analysis runs, as
   ``python -m halflife.e1_analysis --code-sha256`` prints it, must equal ``code_sha256``.
2. **Designs.** Each pinned design file must have its ``design_sha256``.
3. **Plans.** The plans ``python -m halflife.experiment plan`` writes from each design,
   regenerated into a temporary directory, must have its ``plans_sha256``.
4. **History.** With the repository's full history, nothing under ``src/`` or ``designs/``,
   and not prereg/0001-e1.md itself, may differ from the commit that first added
   prereg/0001-e1.md (the freeze commit, found with git), either in a later commit or as an
   uncommitted change, untracked files included (files git ignores, such as
   ``__pycache__/``, are not). A shallow clone fails, because its history cannot show which
   commit first added the preregistration; run ``git fetch --unshallow`` first. Once
   ``artifacts/e1/sessions.jsonl`` is committed (E1 banked), changes after E1 are allowed
   and this part is skipped.

The modules run from this checkout's ``src/``: each command runs in a subprocess with
``src/`` first on its path, which refuses to report when Python imported the package from
anywhere else. The model files the preregistration also pins are not in the repository, so
they are not checked here; gate G7 checks the model hash that every E1 run records.

Output is one ``VERIFY-PINS: PASS ...`` line naming what matched, or one
``VERIFY-PINS: FAIL ...`` line per mismatch. The exit status is 0 on a pass and 1 otherwise.
Nothing is written in the checkout. This is a check for visitors and a CI step, not a ship
gate (DECISIONS.md D-070).

Usage: uv run --frozen python tools/verify_pins.py [--root DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

TOOL = "VERIFY-PINS"
PREREG = "prereg/0001-e1.md"
FROZEN = ("src", "designs", PREREG)
BANKED = "artifacts/e1/sessions.jsonl"
SHA256_RE = re.compile(r"[0-9a-f]{64}")
TIMEOUT_S = 600
# The same block ``prereg_settings`` in tools/ship_check.py reads for gate G7: the first
# fenced JSON block whose object has a ``halflife_prereg`` object.
PREREG_BLOCK = re.compile(r"^```json[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
# Runs ``<module>.main(<args>)`` with the checkout's src/ first on sys.path, after checking
# that the module was imported from there (argv: src directory, module, its arguments).
RUNNER = """\
import importlib, sys
from pathlib import Path
src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src))
module = importlib.import_module(sys.argv[2])
origin = Path(getattr(module, "__file__", None) or "").resolve()
if not origin.is_relative_to(src):
    sys.exit(f"{sys.argv[2]} was imported from {origin}, not from {src}")
sys.exit(module.main(sys.argv[3:]))
"""


def default_root() -> Path:
    """The checkout this script belongs to."""
    return Path(__file__).resolve().parents[1]


def prereg_pins(text: str) -> dict[str, Any] | None:
    """The ``halflife_prereg`` object of the first fenced JSON block that has one, or None."""
    for match in PREREG_BLOCK.finditer(text):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("halflife_prereg"), dict):
            block: dict[str, Any] = data["halflife_prereg"]
            return block
    return None


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_module(root: Path, module: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run ``module.main(args)`` from ``root/src`` in a fresh interpreter (see RUNNER).

    The interpreter is isolated (``-I``: no user site, no PYTHON* variables, no current
    directory on the path) and writes no bytecode (``-B``), so nothing lands in the checkout.
    """
    cmd = [sys.executable, "-I", "-B", "-c", RUNNER, str(root / "src"), module, *args]
    try:
        return subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {TIMEOUT_S} s")


def _why(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    return f"exit {result.returncode}" + (f": {lines[-1]}" if lines else "")


def code_problems(root: Path, pins: dict[str, Any]) -> tuple[list[str], int]:
    """Problems with the analysis-code pins (``code_sha256``), and how many modules matched."""
    pinned = pins.get("code_sha256")
    if not isinstance(pinned, dict) or not pinned:
        return [f"{PREREG} pins no analysis code (code_sha256)"], 0
    result = run_module(root, "halflife.e1_analysis", ["--code-sha256"])
    try:
        current = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        current = None
    if not isinstance(current, dict):
        return [f"python -m halflife.e1_analysis --code-sha256 failed ({_why(result)})"], 0
    problems: list[str] = []
    for module in sorted(set(pinned) | set(current)):
        if module not in current:
            problems.append(f"pinned analysis module {module} is no longer part of the analysis")
        elif module not in pinned:
            problems.append(f"analysis module {module} is not pinned in {PREREG}")
        elif current[module] != pinned[module]:
            problems.append(f"analysis module {module} differs from its pin in {PREREG}")
    return problems, len(pinned) if not problems else 0


def _design_path(value: object) -> str | None:
    """``value`` when it is a clean relative POSIX path under ``designs/``, else None."""
    if not isinstance(value, str) or "\\" in value or value.startswith("/") or "//" in value:
        return None
    path = PurePosixPath(value)
    parts = path.parts
    if len(parts) < 2 or parts[0] != "designs" or any(p in {".", ".."} for p in parts):
        return None
    return value if str(path) == value else None


def plan_problems(root: Path, pins: dict[str, Any]) -> tuple[list[str], int]:
    """Problems with the design and plans pins (``plans``), and how many plan sets matched."""
    plan_pins = pins.get("plans")
    if not isinstance(plan_pins, dict) or not plan_pins:
        return [f"{PREREG} pins no plans"], 0
    problems: list[str] = []
    matched = 0
    with tempfile.TemporaryDirectory(prefix="verify-pins-") as tmp:
        for name, pin in sorted(plan_pins.items()):
            if not isinstance(pin, dict):
                problems.append(f"{PREREG}: plans.{name} is not an object")
                continue
            design = _design_path(pin.get("design"))
            if design is None:
                problems.append(f"{PREREG}: plans.{name}.design is not a path under designs/")
                continue
            bad = [
                key
                for key in ("design_sha256", "plans_sha256")
                if not (isinstance(pin.get(key), str) and SHA256_RE.fullmatch(pin[key]))
            ]
            if bad:
                problems.append(f"{PREREG}: plans.{name}.{bad[0]} is not a SHA-256")
                continue
            path = root / design
            if not path.is_file():
                problems.append(f"{design} is missing (pinned as plans.{name}.design)")
                continue
            if sha256_file(path) != pin["design_sha256"]:
                problems.append(f"{design} differs from its pin in {PREREG}")
                continue
            target = Path(tmp) / f"{name}.jsonl"
            result = run_module(
                root, "halflife.experiment", ["plan", "--design", str(path), "--out", str(target)]
            )
            if result.returncode != 0 or not target.is_file():
                problems.append(f"plans could not be generated from {design} ({_why(result)})")
            elif sha256_file(target) != pin["plans_sha256"]:
                problems.append(f"the plans generated from {design} differ from their pin")
            else:
                matched += 1
    return problems, matched


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _changed(root: Path, *revs: str) -> set[str]:
    out = _git(root, "diff", "--name-only", "--no-renames", "-z", *revs, "--", *FROZEN)
    if out.returncode != 0:
        raise RuntimeError(f"git diff {' '.join(revs)} failed: {out.stderr.strip()}")
    return {path for path in out.stdout.split("\0") if path}


def _untracked(root: Path) -> set[str]:
    """Files under the frozen paths that git does not track, leaving out ignored files."""
    out = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *FROZEN)
    if out.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {out.stderr.strip()}")
    return {path for path in out.stdout.split("\0") if path}


def history_problems(root: Path) -> tuple[list[str], str]:
    """Problems with the freeze of ``src/``, ``designs/``, and the preregistration.

    Returns the problems and, when there are none, a description of what was checked.
    """
    try:
        top = _git(root, "rev-parse", "--show-toplevel")
    except OSError as exc:
        return [f"git is not available, so the freeze cannot be checked ({exc})"], ""
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        detail = top.stderr.strip().splitlines()[-1:] if top.returncode != 0 else []
        reason = f" ({detail[0]})" if detail else ""
        return [
            f"{root} is not the top of a git checkout, so the freeze cannot be checked{reason}"
        ], ""
    if _git(root, "cat-file", "-e", f"HEAD:{BANKED}").returncode == 0:
        return [], f"history check off ({BANKED} is committed: E1 is banked)"
    if _git(root, "rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        return [
            "shallow clone: the freeze check needs full history (run git fetch --unshallow)"
        ], ""
    log = _git(root, "log", "--diff-filter=A", "--format=%H", "--reverse", "--", PREREG)
    added = log.stdout.split()
    if log.returncode != 0 or not added:
        return [f"{PREREG} is not committed, so there is no freeze commit to compare with"], ""
    freeze = added[0]
    short = freeze[:7]
    try:
        committed = _changed(root, freeze, "HEAD")
        in_tree = _changed(root, freeze)
        # git diff lists an untracked file only when the freeze commit has it (it is out of
        # the index: a deletion not yet committed); the others are new to the freeze commit.
        new = _untracked(root) - in_tree
    except RuntimeError as exc:
        return [str(exc)], ""
    problems = [
        f"{path} changed after {short}, the commit that froze {PREREG}"
        if path in committed
        else f"{path} is untracked; {short}, the commit that froze {PREREG}, does not have it"
        if path in new
        else f"{path} has uncommitted changes against {short}, the commit that froze {PREREG}"
        for path in sorted(committed | in_tree | new)
    ]
    return (
        problems,
        f"src/, designs/, and the preregistration unchanged since its freeze commit {short}",
    )


def verify(root: Path) -> tuple[list[str], str]:
    """Every problem found in ``root``, and the PASS summary (used only when there are none)."""
    path = root / PREREG
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"cannot read {PREREG}: {exc}"], ""
    pins = prereg_pins(text)
    if pins is None:
        return [f"{PREREG} has no halflife_prereg block of pins"], ""
    code, n_modules = code_problems(root, pins)
    plans, n_plans = plan_problems(root, pins)
    history, checked = history_problems(root)
    summary = (
        f"{n_modules} analysis modules, {n_plans} designs, and the {n_plans} plan sets "
        f"regenerated from them match {PREREG}; {checked}"
    )
    return [*code, *plans, *history], summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check and print the PASS line or one FAIL line per mismatch."""
    parser = argparse.ArgumentParser(
        description="Check that this checkout matches the pins of the E1 preregistration."
    )
    parser.add_argument(
        "--root", type=Path, default=None, help="repository root (default: this checkout)"
    )
    args = parser.parse_args(argv)
    root = (args.root or default_root()).resolve()
    problems, summary = verify(root)
    for problem in problems:
        print(f"{TOOL}: FAIL {problem}")
    if problems:
        return 1
    print(f"{TOOL}: PASS {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

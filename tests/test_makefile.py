"""Tests for the Makefile: ``make help`` lists every target, and only real ones."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# A rule line such as ``demo:`` or ``verify-pins:``; ``name := value`` is an assignment.
TARGET_RE = re.compile(r"^([a-z][a-z0-9-]*):(?!=)", re.MULTILINE)
# A help entry: two spaces, the target, then its description (continuations indent further).
HELP_RE = re.compile(r"^  ([a-z][a-z0-9-]*)(?:\s|$)", re.MULTILINE)


def makefile_targets(text: str) -> set[str]:
    """Targets defined by rule lines in a Makefile's text, except ``help``."""
    return set(TARGET_RE.findall(text)) - {"help"}


def help_entries(text: str) -> list[str]:
    """Target names that start the entries of ``make help`` output."""
    return HELP_RE.findall(text)


def _help() -> str:
    if shutil.which("make") is None:
        pytest.skip("GNU make is not installed")
    result = subprocess.run(
        ["make", "-s", "help"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return result.stdout


def test_makefile_targets_reads_rule_lines_only() -> None:
    text = "RUN := uv run\nlower := x\nhelp:\n\t@echo hi\ndemo:\n\techo\nverify-pins: demo\n"
    assert makefile_targets(text) == {"demo", "verify-pins"}


def test_help_entries_skip_continuation_lines() -> None:
    text = "Try it\n  demo           replay\n                 and more\n  report  write\n"
    assert help_entries(text) == ["demo", "report"]


def test_every_target_is_listed_in_help() -> None:
    targets = makefile_targets((REPO / "Makefile").read_text(encoding="utf-8"))
    listed = help_entries(_help())
    assert sorted(targets - set(listed)) == []


def test_help_lists_each_real_target_once() -> None:
    targets = makefile_targets((REPO / "Makefile").read_text(encoding="utf-8"))
    listed = help_entries(_help())
    assert sorted(set(listed) - targets) == []
    assert len(listed) == len(set(listed))

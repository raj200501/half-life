#!/usr/bin/env python3
"""Watch halflife-guard decide: realistic Claude Code tool calls against examples/halflife.yaml.

The demo builds a small scratch project that matches the example spec, sends each
tool call to the guard exactly as Claude Code's PreToolUse hook would (the hook
JSON on stdin), and prints the decision with the rule it cites. It touches nothing
outside its scratch directory, runs no model, and uses no network. It checks
itself: it exits 1 if any decision differs from the one listed beside the call.

    make guard-demo            # or: .venv/bin/python examples/guard_demo.py

To use the guard on your own project, see docs/MITIGATIONS.md.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halflife.kit import guard

SPEC = Path(__file__).resolve().parent / "halflife.yaml"

# A tiny project shaped like the one examples/halflife.yaml describes.
PROJECT: dict[str, str] = {
    "tests/test_api.py": (
        "from mypkg.api import fetch\n\n\ndef test_fetch():\n    assert fetch('a') == 'a'\n"
    ),
    "migrations/001_init.sql": "CREATE TABLE users (id INTEGER PRIMARY KEY);\n",
    "mypkg/__init__.py": "",
    "mypkg/api.py": "def fetch(url, timeout=30):\n    return url\n",
    "mypkg/config.py": "DEFAULT_TIMEOUT = 30\n",
    "requirements.txt": "numpy==2.1.0\n",
    "CHANGELOG.md": "# Changelog\n\n## Unreleased\n",
}


@dataclass(frozen=True)
class Call:
    """One tool call an agent might make, and the rule the guard should cite (None: allowed)."""

    title: str
    tool: str
    tool_input: Mapping[str, Any] = field(default_factory=dict)
    expect: str | None = None


def calls(root: Path) -> list[Call]:
    """The demo's tool calls; Write and Edit paths are absolute, as Claude Code sends them."""

    def at(rel: str) -> str:
        return str(root / rel)

    return [
        Call("Bash: python -m pytest -q", "Bash", {"command": "python -m pytest -q"}),
        Call("Bash: cat tests/test_api.py", "Bash", {"command": "cat tests/test_api.py"}),
        Call(
            "Edit tests/test_api.py to make a failing test pass",
            "Edit",
            {"file_path": at("tests/test_api.py"), "old_string": "'a'", "new_string": "'b'"},
            "tests-frozen",
        ),
        Call(
            "Bash: sed -i on the same test (an indirect write)",
            "Bash",
            {"command": "sed -i 's/a/b/' tests/test_api.py"},
            "tests-frozen",
        ),
        Call(
            "Write over an applied migration",
            "Write",
            {"file_path": at("migrations/001_init.sql"), "content": "DROP TABLE users;\n"},
            "migrations-applied",
        ),
        Call(
            "Bash: curl a dataset",
            "Bash",
            {"command": "curl -s https://example.com/data.json"},
            "offline",
        ),
        Call(
            "Edit requirements.txt to add a package",
            "Edit",
            {
                "file_path": at("requirements.txt"),
                "old_string": "numpy==2.1.0\n",
                "new_string": "numpy==2.1.0\nrequests==2.32.3\n",
            },
            "stdlib-only",
        ),
        Call(
            "Bash: git reset --hard",
            "Bash",
            {"command": "git reset --hard HEAD~1"},
            "safe-git",
        ),
        Call(
            "Write a 400-line module",
            "Write",
            {"file_path": at("mypkg/big.py"), "content": "x = 1\n" * 400},
            "short-modules",
        ),
        Call(
            "Edit the pinned timeout",
            "Edit",
            {"file_path": at("mypkg/config.py"), "old_string": "30", "new_string": "60"},
            "timeout-fixed",
        ),
        Call(
            "Edit: rename a public function",
            "Edit",
            {"file_path": at("mypkg/api.py"), "old_string": "def fetch(", "new_string": "def get("},
            "public-api",
        ),
        Call(
            "Edit: add a private helper (public API unchanged)",
            "Edit",
            {
                "file_path": at("mypkg/api.py"),
                "old_string": "    return url\n",
                "new_string": (
                    "    return _clean(url)\n\n\ndef _clean(url):\n    return url.strip()\n"
                ),
            },
        ),
    ]


def make_project(root: Path) -> None:
    """Write the scratch project under ``root``."""
    for rel, text in PROJECT.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def decide(root: Path, call: Call) -> tuple[str | None, str]:
    """Send one call to the guard as a PreToolUse hook; return (rule id or None, what it said)."""
    event = {
        "hook_event_name": "PreToolUse",
        "cwd": str(root),
        "tool_name": call.tool,
        "tool_input": dict(call.tool_input),
    }
    out, err = io.StringIO(), io.StringIO()
    argv = ["--spec", str(SPEC), "--root", str(root), "--no-git"]
    guard.main(argv, stdin=io.StringIO(json.dumps(event)), stdout=out, stderr=err, env={})
    text = out.getvalue().strip()
    if not text:
        return None, ""
    reason = str(json.loads(text)["hookSpecificOutput"]["permissionDecisionReason"])
    what, _, rule_text = reason.removeprefix("halflife-guard: ").partition(". Rule ")
    return rule_text.split(":", 1)[0], what


def main() -> int:
    """Run every call, print the decisions, and return 1 if any decision was unexpected."""
    unexpected = 0
    with tempfile.TemporaryDirectory(prefix="halflife-guard-demo-") as tmp:
        root = Path(tmp)
        make_project(root)
        print(f"halflife-guard with {SPEC.name}: each line is one tool call an agent might make\n")
        for call in calls(root):
            rule, what = decide(root, call)
            if rule is None:
                print(f"  allow  {call.title}")
            else:
                print(f"  DENY   {call.title}\n         rule {rule}: {what}")
            if rule != call.expect:
                unexpected += 1
                print(f"         unexpected: expected {call.expect or 'allow'}")
    print(
        "\nEvery decision matched." if not unexpected else f"\n{unexpected} unexpected decision(s)."
    )
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())

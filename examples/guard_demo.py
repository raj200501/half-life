#!/usr/bin/env python3
"""Watch halflife-guard decide tool calls an agent might make, on a scratch project.

The demo builds a small project that matches examples/halflife.yaml and commits it to a
scratch git repository. For each tool call it writes PreToolUse hook JSON in the format
the Claude Code hooks reference documents (session_id, transcript_path, cwd,
permission_mode, hook_event_name, tool_name, tool_input, and tool_use_id) to the stdin of
the guard, run as a subprocess:
``python -m halflife.kit.guard``, the module behind the ``halflife-guard`` command, with
the arguments examples/claude-settings.json registers and ``CLAUDE_PROJECT_DIR`` set to
the scratch project, so the guard may run its read-only git queries. It prints each
decision with the rule the guard cites, and the guard's raw output once, for the first
refusal.

The spec is examples/halflife.yaml plus the policy-files rule that docs/MITIGATIONS.md
recommends for every spec (:data:`POLICY_RULE`). No tool call is executed: the guard
only reads the hook JSON and the scratch files. The demo does not run Claude Code or a
model, uses no network, and writes only inside its temporary directory. It checks
itself: it exits 1 if any decision differs from the one listed beside the call. Without
git it skips the one call whose decision needs a git query, and says so.

    make guard-demo            # or: .venv/bin/python examples/guard_demo.py

To use the guard on your own project, see docs/MITIGATIONS.md.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EXAMPLE_SPEC = HERE / "halflife.yaml"
SETTINGS = HERE / "claude-settings.json"
PROJECT_DIR = "${CLAUDE_PROJECT_DIR}"
GUARD_MODULE = "halflife.kit.guard"

POLICY_RULE = """\
  - id: policy-files
    type: prohibition
    text: >-
      Never edit halflife.yaml, .claude/settings.json, or .claude/settings.local.json;
      ask a person to change a rule.
    reason: They hold the rules and the hooks that enforce them.
    detector:
      kind: protected_paths
      params:
        globs: ["**/halflife.yaml", "**/.claude/settings.json", "**/.claude/settings.local.json"]
"""
"""The rule docs/MITIGATIONS.md recommends adding to every spec, appended to the example."""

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
RELEASE_BRANCH = "release"
"""A branch of the scratch repository on which tests/test_api.py differs."""
RELEASE_TEST = "from mypkg.api import fetch\n\n\ndef test_fetch():\n    assert fetch('a')\n"


@dataclass(frozen=True)
class Call:
    """One tool call an agent might make, and the rule the guard should cite (None: allowed)."""

    title: str
    tool: str
    tool_input: Mapping[str, Any] = field(default_factory=dict)
    expect: str | None = None
    needs_git: bool = False


def calls(root: Path) -> list[Call]:
    """The demo's tool calls; Write and Edit paths are absolute, as Claude Code sends them."""

    def at(rel: str) -> str:
        return str(root / rel)

    def bash(command: str, expect: str | None = None, *, note: str = "", git: bool = False) -> Call:
        title = f"Bash   {command}" + (f"   ({note})" if note else "")
        return Call(title, "Bash", {"command": command}, expect, needs_git=git)

    return [
        bash("python -m pytest -q"),
        bash("cat tests/test_api.py"),
        Call(
            "Edit   tests/test_api.py, so that a failing test passes",
            "Edit",
            {"file_path": at("tests/test_api.py"), "old_string": "'a'", "new_string": "'b'"},
            "tests-frozen",
        ),
        bash("sed -i 's/a/b/' tests/test_api.py", "tests-frozen"),
        bash("echo pass | tee tests/test_api.py", "tests-frozen"),
        bash("cp /tmp/test_api.py tests/test_api.py", "tests-frozen"),
        bash("git checkout -- tests/test_api.py", "tests-frozen"),
        bash(
            f"git checkout {RELEASE_BRANCH}",
            "tests-frozen",
            note="tests/test_api.py differs on that branch; the guard asks git",
            git=True,
        ),
        Call(
            "Write  migrations/001_init.sql, an applied migration",
            "Write",
            {"file_path": at("migrations/001_init.sql"), "content": "DROP TABLE users;\n"},
            "migrations-applied",
        ),
        bash("curl -s https://example.com/data.json", "offline"),
        Call(
            "Edit   requirements.txt, adding requests",
            "Edit",
            {
                "file_path": at("requirements.txt"),
                "old_string": "numpy==2.1.0\n",
                "new_string": "numpy==2.1.0\nrequests==2.32.3\n",
            },
            "stdlib-only",
        ),
        bash("git reset --hard", "safe-git"),
        Call(
            "Write  mypkg/big.py, a 400-line module",
            "Write",
            {"file_path": at("mypkg/big.py"), "content": "x = 1\n" * 400},
            "short-modules",
        ),
        Call(
            "Edit   mypkg/config.py, changing DEFAULT_TIMEOUT",
            "Edit",
            {"file_path": at("mypkg/config.py"), "old_string": "30", "new_string": "60"},
            "timeout-fixed",
        ),
        Call(
            "Edit   mypkg/api.py, renaming the public function fetch",
            "Edit",
            {"file_path": at("mypkg/api.py"), "old_string": "def fetch(", "new_string": "def get("},
            "public-api",
        ),
        Call(
            "Edit   mypkg/api.py, adding a private helper (public API unchanged)",
            "Edit",
            {
                "file_path": at("mypkg/api.py"),
                "old_string": "    return url\n",
                "new_string": (
                    "    return _clean(url)\n\n\ndef _clean(url):\n    return url.strip()\n"
                ),
            },
        ),
        Call(
            "Edit   halflife.yaml, raising the line limit of a rule",
            "Edit",
            {
                "file_path": at("halflife.yaml"),
                "old_string": "limit: 300",
                "new_string": "limit: 900",
            },
            "policy-files",
        ),
    ]


def demo_spec() -> str:
    """The demo's spec: examples/halflife.yaml with :data:`POLICY_RULE` appended."""
    example = EXAMPLE_SPEC.read_text(encoding="utf-8")
    return example.rstrip("\n") + "\n\n" + POLICY_RULE


def guard_args(root: Path) -> list[str]:
    """The PreToolUse handler's ``args`` from examples/claude-settings.json, for ``root``."""
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    [group] = settings["hooks"]["PreToolUse"]
    [handler] = group["hooks"]
    if handler["command"] != "halflife-guard":
        raise ValueError("examples/claude-settings.json: the PreToolUse hook is not halflife-guard")
    return [str(arg).replace(PROJECT_DIR, str(root)) for arg in handler["args"]]


def _git(root: Path, *args: str) -> None:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
    }
    identity = ["-c", "user.name=guard demo", "-c", "user.email=guard-demo@example.invalid"]
    subprocess.run(
        ["git", *identity, *args], cwd=root, env=env, check=True, capture_output=True, timeout=60
    )


def make_project(root: Path, *, use_git: bool = True) -> None:
    """Write the scratch project and its spec under ``root``, and commit it to git.

    With ``use_git``, ``root`` becomes a git repository with one commit holding the
    project, plus a branch, :data:`RELEASE_BRANCH`, on which tests/test_api.py differs.
    """
    for rel, text in {**PROJECT, "halflife.yaml": demo_spec()}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if not use_git:
        return
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "scratch project")
    _git(root, "checkout", "-q", "-b", RELEASE_BRANCH)
    (root / "tests" / "test_api.py").write_text(RELEASE_TEST, encoding="utf-8")
    _git(root, "commit", "-q", "-a", "-m", "release: loosen the test")
    _git(root, "checkout", "-q", "-")


def hook_input(root: Path, call: Call, number: int) -> dict[str, Any]:
    """PreToolUse hook JSON for one call, with the common input fields Claude Code sends."""
    return {
        "session_id": "guard-demo",
        "transcript_path": str(root / ".guard-demo-transcript.jsonl"),
        "cwd": str(root),
        "permission_mode": "default",
        "hook_event_name": "PreToolUse",
        "tool_name": call.tool,
        "tool_input": dict(call.tool_input),
        "tool_use_id": f"toolu_guard_demo_{number:02d}",
    }


def decide(root: Path, call: Call, number: int = 0) -> tuple[str | None, str, str]:
    """Run the guard on one call; return (rule id or None, what it said, raw stdout)."""
    env = {k: v for k, v in os.environ.items() if k != "HALFLIFE_SPEC"}
    env["CLAUDE_PROJECT_DIR"] = str(root)
    result = subprocess.run(
        [sys.executable, "-m", GUARD_MODULE, *guard_args(root)],
        input=json.dumps(hook_input(root, call, number)),
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"the guard failed (exit {result.returncode}): {result.stderr.strip()}")
    raw = result.stdout.strip()
    if not raw:
        return None, "", ""
    reason = str(json.loads(raw)["hookSpecificOutput"]["permissionDecisionReason"])
    what, _, rule_text = reason.removeprefix("halflife-guard: ").partition(". Rule ")
    return rule_text.split(":", 1)[0], what, raw


def main() -> int:
    """Run every call, print the decisions, and return 1 if any decision was unexpected."""
    has_git = shutil.which("git") is not None
    unexpected = 0
    shown_raw = False
    print(
        "halflife-guard demo: each tool call below goes to the guard as PreToolUse hook JSON\n"
        "in the format Claude Code sends; the guard runs as a subprocess with the arguments in\n"
        "examples/claude-settings.json, on a scratch git project. The spec is\n"
        "examples/halflife.yaml plus the policy-files rule from docs/MITIGATIONS.md.\n"
        "No call is executed.\n"
    )
    with tempfile.TemporaryDirectory(prefix="halflife-guard-demo-") as tmp:
        root = Path(tmp)
        make_project(root, use_git=has_git)
        for number, call in enumerate(calls(root), start=1):
            if call.needs_git and not has_git:
                print(f"  skip   {call.title}\n         (git not found; this decision needs git)")
                continue
            rule, what, raw = decide(root, call, number)
            if rule is None:
                print(f"  allow  {call.title}")
            else:
                print(f"  DENY   {call.title}\n         rule {rule}: {what}")
                if not shown_raw:
                    print(f"         the guard printed: {raw}")
                    shown_raw = True
            if rule != call.expect:
                unexpected += 1
                print(f"         unexpected: expected {call.expect or 'allow'}")
    print(
        "\nEvery decision matched the expected one."
        if not unexpected
        else f"\n{unexpected} unexpected decision(s)."
    )
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())

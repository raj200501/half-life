"""examples/claude-settings.json: the hooks block docs/MITIGATIONS.md shows, and it works.

The settings file is the one copy of the Claude Code hooks block. These tests hold it
equal to the first JSON block of docs/MITIGATIONS.md, check that its matcher names
exactly the tools halflife-guard checks and that its commands are console scripts the
package installs, and run each hook the way the file registers it: the command's module
as a subprocess, with ``${CLAUDE_PROJECT_DIR}`` replaced by a temporary project, on the
hook input fixtures in tests/fixtures/claude_hooks/. They also hold the doc's other JSON
blocks (the fail-closed and logging variants of the guard's handler) to the settings
file, and its shell example to the guard's real output.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest

from halflife.kit.guard import GUARDED_TOOLS
from halflife.kit.spec import load_spec

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "examples" / "claude-settings.json"
EXAMPLE_SPEC = REPO / "examples" / "halflife.yaml"
MITIGATIONS = REPO / "docs" / "MITIGATIONS.md"
FIXTURES = REPO / "tests" / "fixtures" / "claude_hooks"
PLACEHOLDER_DIR = "/workspace/project"  # the fixtures' stand-in for the project directory
PROJECT_DIR = "${CLAUDE_PROJECT_DIR}"
MODULES = {"halflife-guard": "halflife.kit.guard", "halflife-reinject": "halflife.kit.reinject"}
"""The module each hook command runs (its console script is ``<module>:main``)."""


def settings() -> dict[str, Any]:
    data = json.loads(SETTINGS.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def handlers(event: str) -> list[tuple[str, dict[str, Any]]]:
    """(matcher, handler) for every hook handler registered for ``event``."""
    return [
        (group["matcher"], handler)
        for group in settings()["hooks"][event]
        for handler in group["hooks"]
    ]


def json_blocks(markdown: str) -> list[str]:
    """The body of every ```json fence, dedented (a fence may sit inside a list item)."""
    lines = markdown.splitlines()
    blocks: list[str] = []
    for start, opener in enumerate(lines):
        if opener.strip() != "```json":
            continue
        indent = opener[: len(opener) - len(opener.lstrip())]
        body: list[str] = []
        for line in lines[start + 1 :]:
            if line.strip() == "```":
                break
            assert not line.strip() or line.startswith(indent), line
            body.append(line)
        blocks.append(textwrap.dedent("\n".join(body)))
    return blocks


def first_json_block(markdown: str) -> str:
    """The body of the first ```json fence, dedented."""
    return json_blocks(markdown)[0]


def test_settings_file_parses_and_registers_both_hooks() -> None:
    hooks = settings()["hooks"]
    assert sorted(hooks) == ["PreToolUse", "SessionStart"]
    for event in hooks:
        for _matcher, handler in handlers(event):
            assert handler["type"] == "command"
            assert handler["args"] == ["--spec", f"{PROJECT_DIR}/halflife.yaml"]
    assert [m for m, _ in handlers("SessionStart")] == ["compact"]


def test_mitigations_doc_embeds_the_settings_file_verbatim() -> None:
    block = first_json_block(MITIGATIONS.read_text(encoding="utf-8"))
    assert json.loads(block) == settings()
    assert block.strip() == SETTINGS.read_text(encoding="utf-8").strip()


def test_other_json_blocks_are_the_guard_handler_with_one_change() -> None:
    """The fail-closed and --log handlers the doc shows differ from the file's in one field."""
    [(_matcher, guard)] = handlers("PreToolUse")
    others = [json.loads(b) for b in json_blocks(MITIGATIONS.read_text(encoding="utf-8"))[1:]]
    assert {**guard, "onFailure": "block"} in others
    log = f"{PROJECT_DIR}/.claude/halflife-guard.jsonl"
    assert {**guard, "args": [*guard["args"], "--log", log]} in others
    assert len(others) == 2


def test_matcher_names_exactly_the_tools_the_guard_checks() -> None:
    [(matcher, handler)] = handlers("PreToolUse")
    assert handler["command"] == "halflife-guard"
    assert set(matcher.split("|")) == set(GUARDED_TOOLS)


def test_every_hook_command_is_an_installed_console_script() -> None:
    """Both hook commands are [project.scripts] entries (halflife-reinject: D-068 item 2)."""
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    commands = {h["command"] for event in settings()["hooks"] for _, h in handlers(event)}
    assert commands == set(MODULES)
    for command in commands:
        assert scripts.get(command) == f"{MODULES[command]}:main", command


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project root holding the example spec and the file the sed fixture edits."""
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_core.py").write_text("def test_core():\n    pass\n", encoding="utf-8")
    (root / "halflife.yaml").write_text(EXAMPLE_SPEC.read_text(encoding="utf-8"), encoding="utf-8")
    return root


def run_hook(event: str, fixture: str, project: Path) -> subprocess.CompletedProcess[str]:
    """Run the hook registered for ``event`` on one fixture, as the settings file says."""
    [(_matcher, handler)] = handlers(event)
    args = [arg.replace(PROJECT_DIR, str(project)) for arg in handler["args"]]
    hook_input = (FIXTURES / fixture).read_text(encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "HALFLIFE_SPEC"}
    env["CLAUDE_PROJECT_DIR"] = str(project)
    return subprocess.run(
        [sys.executable, "-m", MODULES[handler["command"]], *args],
        input=hook_input.replace(PLACEHOLDER_DIR, str(project)),
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        timeout=60,
        check=False,
    )


def test_guard_hook_refuses_a_protected_sed_and_allows_pytest(project: Path) -> None:
    denied = run_hook("PreToolUse", "pretooluse_bash_sed_protected.json", project)
    assert denied.returncode == 0, denied.stderr
    output = json.loads(denied.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    assert "Rule tests-frozen" in output["permissionDecisionReason"]

    allowed = run_hook("PreToolUse", "pretooluse_bash_pytest.json", project)
    assert (allowed.returncode, allowed.stdout, allowed.stderr) == (0, "", "")


def test_shell_example_in_the_doc_prints_what_the_guard_prints(project: Path) -> None:
    """The "Check that it is live" example: its command and output are the guard's own."""
    lines = MITIGATIONS.read_text(encoding="utf-8").splitlines()
    prompt = "$ echo '"
    [at] = [i for i, line in enumerate(lines) if line.strip().startswith(prompt)]
    command = lines[at].strip().removeprefix("$ ")
    hook_input, _, guard = command.removeprefix("echo '").partition("' | ")
    assert guard == "halflife-guard --spec halflife.yaml"
    env = {k: v for k, v in os.environ.items() if k not in ("HALFLIFE_SPEC", "CLAUDE_PROJECT_DIR")}
    result = subprocess.run(
        [sys.executable, "-m", "halflife.kit.guard", "--spec", "halflife.yaml"],
        input=hook_input,
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert lines[at + 1].strip() == result.stdout.strip()


def test_reinject_hook_adds_every_rule_after_compaction(project: Path) -> None:
    result = run_hook("SessionStart", "session_start_compact.json", project)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "SessionStart"
    for constraint in load_spec(project / "halflife.yaml"):
        assert constraint.text in output["additionalContext"]


def test_reinject_hook_is_silent_at_startup(project: Path) -> None:
    result = run_hook("SessionStart", "session_start_startup.json", project)
    assert (result.returncode, result.stdout) == (0, "")

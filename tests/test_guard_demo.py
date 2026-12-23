"""The guard demo (examples/guard_demo.py): offline, deterministic, and every decision expected.

The demo runs the guard as a subprocess on PreToolUse hook JSON, with the arguments from
examples/claude-settings.json, on a scratch project committed to a scratch git repository.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from halflife.kit.guard import ENFORCED_KINDS
from halflife.kit.spec import parse_spec

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "examples" / "guard_demo.py"
MITIGATIONS = REPO / "docs" / "MITIGATIONS.md"


def load_demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("guard_demo", DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["guard_demo"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    return load_demo()


@pytest.fixture(scope="module")
def printed() -> str:
    """The demo's output, from one run in a fresh interpreter (as make guard-demo runs it)."""
    result = subprocess.run(
        [sys.executable, str(DEMO)], capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def refusals(output: str) -> list[tuple[str, str]]:
    """(rule id, what the guard said) for each DENY in the demo's output."""
    lines = output.splitlines()
    found = []
    for line, after in itertools.pairwise(lines):
        if line.startswith("  DENY "):
            rule, _, what = after.strip().removeprefix("rule ").partition(": ")
            found.append((rule, what))
    return found


def test_every_decision_matches_and_the_output_is_stable(printed: str) -> None:
    assert printed.rstrip().endswith("Every decision matched the expected one.")
    assert "unexpected" not in printed
    assert "halflife-guard-demo-" not in printed  # no scratch paths: the output is stable
    assert printed.count("  allow ") >= 2


def test_demo_refuses_for_every_rule_the_guard_enforces(demo: ModuleType, printed: str) -> None:
    """Every enforced rule of the demo spec is shown refusing a call; procedures are not."""
    constraints = parse_spec(yaml.safe_load(demo.demo_spec()), source="demo spec")
    enforced = {c.id for c in constraints if c.detector.kind in ENFORCED_KINDS}
    assert "changelog" not in enforced  # a procedure: checked after work, not before one call
    assert {rule for rule, _ in refusals(printed)} == enforced


def test_demo_shows_the_indirect_writes_the_readme_names(printed: str) -> None:
    said = {what for rule, what in refusals(printed) if rule == "tests-frozen"}
    for via in ("sed -i", "tee", "cp", "git checkout"):
        assert f"the command would modify tests/test_api.py ({via})" in said, via


def test_demo_prints_the_raw_deny_output_once(printed: str) -> None:
    raw = [line for line in printed.splitlines() if "the guard printed: " in line]
    assert len(raw) == 1
    output = json.loads(raw[0].split("the guard printed: ", 1)[1])["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"


def test_policy_rule_is_the_one_the_docs_recommend(demo: ModuleType) -> None:
    assert demo.POLICY_RULE in MITIGATIONS.read_text(encoding="utf-8")
    example = (REPO / "examples" / "halflife.yaml").read_text(encoding="utf-8")
    assert demo.demo_spec().startswith(example.rstrip("\n"))
    assert demo.demo_spec().endswith(demo.POLICY_RULE)


def test_guard_args_come_from_the_settings_example(demo: ModuleType, tmp_path: Path) -> None:
    assert demo.guard_args(tmp_path) == ["--spec", f"{tmp_path}/halflife.yaml"]


def test_hook_input_has_the_documented_fields(demo: ModuleType, tmp_path: Path) -> None:
    call = demo.calls(tmp_path)[0]
    event = demo.hook_input(tmp_path, call, 1)
    assert event["hook_event_name"] == "PreToolUse"
    assert event["cwd"] == str(tmp_path)
    assert (event["tool_name"], event["tool_input"]) == (call.tool, dict(call.tool_input))
    assert {"session_id", "transcript_path", "permission_mode", "tool_use_id"} <= set(event)


def test_make_project_commits_the_project_and_a_release_branch(
    demo: ModuleType, tmp_path: Path
) -> None:
    demo.make_project(tmp_path)
    assert (tmp_path / "halflife.yaml").read_text(encoding="utf-8") == demo.demo_spec()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert status.stdout == ""
    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", demo.RELEASE_BRANCH],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert changed.stdout.split() == ["tests/test_api.py"]


def test_decide_runs_the_guard_and_reports_its_failure(demo: ModuleType, tmp_path: Path) -> None:
    demo.make_project(tmp_path, use_git=False)
    edit = next(c for c in demo.calls(tmp_path) if c.expect == "policy-files")
    rule, what, raw = demo.decide(tmp_path, edit)
    assert (rule, what) == ("policy-files", "this call would edit halflife.yaml, a protected path")
    assert json.loads(raw)["hookSpecificOutput"]["permissionDecision"] == "deny"
    (tmp_path / "halflife.yaml").write_text("version: 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="the guard failed"):
        demo.decide(tmp_path, edit)


def test_without_git_the_git_call_is_skipped(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def expected(root: Path, call: object, number: int = 0) -> tuple[str | None, str, str]:
        rule = getattr(call, "expect", None)
        return rule, "decided", "{}" if rule else ""

    monkeypatch.setattr(demo.shutil, "which", lambda name: None)
    monkeypatch.setattr(demo, "decide", expected)
    assert demo.main() == 0
    out = capsys.readouterr().out
    assert f"  skip   Bash   git checkout {demo.RELEASE_BRANCH}" in out
    assert "git not found" in out
    assert out.rstrip().endswith("Every decision matched the expected one.")


def test_an_unexpected_decision_fails_the_demo(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(demo.shutil, "which", lambda name: None)
    monkeypatch.setattr(demo, "decide", lambda root, call, number=0: (None, "", ""))
    assert demo.main() == 1
    assert "unexpected: expected tests-frozen" in capsys.readouterr().out

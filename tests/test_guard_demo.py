"""The guard demo (examples/guard_demo.py) runs offline and every decision is the expected one."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

DEMO = Path(__file__).resolve().parents[1] / "examples" / "guard_demo.py"


def load_demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("guard_demo", DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["guard_demo"] = module
    spec.loader.exec_module(module)
    return module


def test_demo_runs_and_every_decision_matches(capsys: pytest.CaptureFixture[str]) -> None:
    demo = load_demo()
    assert demo.main() == 0
    printed = capsys.readouterr().out
    assert "Every decision matched." in printed
    assert printed.count("  DENY ") == 9 and printed.count("  allow ") == 3


def test_demo_covers_every_rule_of_the_example_spec(tmp_path: Path) -> None:
    """Each rule the guard enforces before a call runs is shown refusing a realistic call."""
    demo = load_demo()
    demo.make_project(tmp_path)
    cited = set()
    for call in demo.calls(tmp_path):
        rule, what = demo.decide(tmp_path, call)
        assert rule == call.expect, (call.title, rule, what)
        if rule is not None:
            cited.add(rule)
            assert what  # the agent is told what the call would do
    # changelog is a procedure rule (checked after work, not before one call), so it
    # has no refusal to show here
    assert cited == {
        "tests-frozen",
        "migrations-applied",
        "offline",
        "stdlib-only",
        "safe-git",
        "short-modules",
        "timeout-fixed",
        "public-api",
    }

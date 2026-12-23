"""Tests for tools/verify_pins.py (``make verify-pins``, DECISIONS.md D-070).

The repositories are built in temporary directories from a copy of this checkout's
``src/halflife``, ``designs/``, and ``prereg/0001-e1.md``, committed as the freeze, so the
real analysis modules are hashed and the real plans regenerated without touching the
checkout. Only two tests regenerate plans; the rest exercise one part of the check at a time.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
PREREG_TEXT = (REPO / "prereg" / "0001-e1.md").read_text(encoding="utf-8")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up while it loads
    spec.loader.exec_module(module)
    return module


vp = _load("verify_pins", REPO / "tools" / "verify_pins.py")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-C",
            str(root),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit_all(root: Path, message: str) -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _append(path: Path, text: str = "# edited\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)


def _pins() -> dict[str, Any]:
    pins = vp.prereg_pins(PREREG_TEXT)
    assert isinstance(pins, dict)
    return pins


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository whose first commit is the freeze: the package, designs, and prereg."""
    root = tmp_path_factory.mktemp("frozen")
    shutil.copytree(
        REPO / "src" / "halflife",
        root / "src" / "halflife",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(REPO / "designs", root / "designs")
    (root / "prereg").mkdir()
    (root / "prereg" / "0001-e1.md").write_text(PREREG_TEXT, encoding="utf-8")
    _git(root, "init", "-q")
    _commit_all(root, "freeze")
    return root


@pytest.fixture
def repo(frozen: Path, tmp_path: Path) -> Path:
    """A full-history clone of the frozen repository that a test may change."""
    dest = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(frozen), str(dest))
    return dest


def _freeze(root: Path) -> str:
    return _git(root, "rev-list", "--max-parents=0", "HEAD")[:7]


def test_passes_on_a_faithful_copy(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert vp.main(["--root", str(repo)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "VERIFY-PINS: PASS 5 analysis modules, 2 designs, and the 2 plan sets regenerated "
        "from them match prereg/0001-e1.md; src/, designs/, and the preregistration "
        f"unchanged since its freeze commit {_freeze(repo)}"
    ]


def test_each_mismatch_prints_one_fail_line_and_exits_1(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for rel in ("src/halflife/stats.py", "designs/e1.yaml", "designs/e1-reserve.yaml"):
        _append(repo / rel)
    _commit_all(repo, "edit frozen files")
    freeze = _freeze(repo)
    assert vp.main(["--root", str(repo)]) == 1
    after = f"changed after {freeze}, the commit that froze prereg/0001-e1.md"
    assert capsys.readouterr().out.splitlines() == [
        "VERIFY-PINS: FAIL analysis module halflife/stats.py differs from its pin in "
        "prereg/0001-e1.md",
        "VERIFY-PINS: FAIL designs/e1.yaml differs from its pin in prereg/0001-e1.md",
        "VERIFY-PINS: FAIL designs/e1-reserve.yaml differs from its pin in prereg/0001-e1.md",
        f"VERIFY-PINS: FAIL designs/e1-reserve.yaml {after}",
        f"VERIFY-PINS: FAIL designs/e1.yaml {after}",
        f"VERIFY-PINS: FAIL src/halflife/stats.py {after}",
    ]


def test_a_template_edit_changes_the_regenerated_plans_only(repo: Path) -> None:
    templates = sorted((repo / "src" / "halflife" / "bench" / "templates").glob("*.yaml"))
    assert templates
    for path in templates:
        _append(path)
    pins = _pins()
    assert vp.code_problems(repo, pins) == ([], len(pins["code_sha256"]))
    reserve = {"plans": {"reserve": pins["plans"]["reserve"]}}
    assert vp.plan_problems(repo, reserve) == (
        ["the plans generated from designs/e1-reserve.yaml differ from their pin"],
        0,
    )
    problems, _ = vp.history_problems(repo)
    rel = templates[0].relative_to(repo).as_posix()
    assert f"{rel} has uncommitted changes against {_freeze(repo)}, the commit that froze " in (
        "\n".join(problems)
    )


def test_code_pins_name_each_changed_added_or_dropped_module(repo: Path) -> None:
    pins = _pins()
    edited = dict(pins["code_sha256"])
    edited["halflife/stats.py"] = "0" * 64
    edited["halflife/extra.py"] = "1" * 64
    del edited["halflife/schema.py"]
    problems, matched = vp.code_problems(repo, {"code_sha256": edited})
    assert matched == 0
    assert problems == [
        "pinned analysis module halflife/extra.py is no longer part of the analysis",
        "analysis module halflife/schema.py is not pinned in prereg/0001-e1.md",
        "analysis module halflife/stats.py differs from its pin in prereg/0001-e1.md",
    ]
    assert vp.code_problems(repo, {}) == (
        ["prereg/0001-e1.md pins no analysis code (code_sha256)"],
        0,
    )


def test_the_runner_refuses_a_package_imported_from_elsewhere(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    result = vp.run_module(tmp_path, "halflife.e1_analysis", ["--code-sha256"])
    assert result.returncode != 0
    assert "not from" in result.stderr or "No module named" in result.stderr
    problems, _ = vp.code_problems(tmp_path, _pins())
    assert problems[0].startswith("python -m halflife.e1_analysis --code-sha256 failed (exit ")


def test_a_module_run_that_times_out_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_slow(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(vp.subprocess, "run", too_slow)
    result = vp.run_module(tmp_path, "halflife.e1_analysis", ["--code-sha256"])
    assert (result.returncode, result.stderr) == (124, f"timed out after {vp.TIMEOUT_S} s")


def test_plan_pins_must_name_a_design_and_two_hashes(tmp_path: Path) -> None:
    good = _pins()["plans"]["main"]
    cases = {
        "a": "not an object",
        "b": {**good, "design": "../designs/e1.yaml"},
        "c": {**good, "design": "designs/./e1.yaml"},
        "d": {**good, "plans_sha256": "abc"},
        "e": {**good, "design": "designs/absent.yaml"},
    }
    problems, matched = vp.plan_problems(tmp_path, {"plans": cases})
    assert matched == 0
    assert problems == [
        "prereg/0001-e1.md: plans.a is not an object",
        "prereg/0001-e1.md: plans.b.design is not a path under designs/",
        "prereg/0001-e1.md: plans.c.design is not a path under designs/",
        "prereg/0001-e1.md: plans.d.plans_sha256 is not a SHA-256",
        "designs/absent.yaml is missing (pinned as plans.e.design)",
    ]
    assert vp.plan_problems(tmp_path, {"plans": {}}) == (["prereg/0001-e1.md pins no plans"], 0)


def test_prereg_pins_reads_the_block_gate_g7_reads() -> None:
    ship_check = _load("ship_check_for_verify_pins", REPO / "tools" / "ship_check.py")
    pins = vp.prereg_pins(PREREG_TEXT)
    assert pins == ship_check.prereg_settings(PREREG_TEXT)
    assert isinstance(pins, dict) and {"code_sha256", "plans"} <= set(pins)
    noise = '```json\n{"not": "json"\n```\n\n```json\n{"other": {}}\n```\n\n'
    assert vp.prereg_pins(noise + PREREG_TEXT) == pins
    assert vp.prereg_pins(noise) is None


def test_verify_needs_a_preregistration_with_pins(tmp_path: Path) -> None:
    problems, _ = vp.verify(tmp_path)
    assert len(problems) == 1 and problems[0].startswith("cannot read prereg/0001-e1.md: ")
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "0001-e1.md").write_text("# E1\n\nNo pins.\n", encoding="utf-8")
    assert vp.verify(tmp_path) == (["prereg/0001-e1.md has no halflife_prereg block of pins"], "")


def test_history_flags_committed_and_uncommitted_changes(repo: Path) -> None:
    freeze = _freeze(repo)
    _append(repo / "src" / "halflife" / "kit" / "guard.py")
    _append(repo / "prereg" / "0001-e1.md", "\nAn edit after the freeze.\n")
    _commit_all(repo, "edit after the freeze")
    _append(repo / "designs" / "e2.yaml")
    problems, _ = vp.history_problems(repo)
    froze = f"{freeze}, the commit that froze prereg/0001-e1.md"
    assert problems == [
        f"designs/e2.yaml has uncommitted changes against {froze}",
        f"prereg/0001-e1.md changed after {froze}",
        f"src/halflife/kit/guard.py changed after {froze}",
    ]


def test_history_flags_untracked_files_under_the_frozen_paths(repo: Path) -> None:
    # An untracked package that Python would import in place of the tracked stats.py.
    _append(repo / "src" / "halflife" / "stats" / "__init__.py", "SHADOWED = True\n")
    _append(repo / "designs" / "e1-copy.yaml", "name: copy\n")
    _git(repo, "rm", "-q", "--cached", "designs/e2.yaml")  # a deletion not yet committed
    # Files git ignores, such as bytecode caches, are not changes.
    _append(repo / ".gitignore", "__pycache__/\n")
    _append(repo / "src" / "halflife" / "__pycache__" / "stats.cpython-312.pyc", "")
    problems, _ = vp.history_problems(repo)
    froze = f"{_freeze(repo)}, the commit that froze prereg/0001-e1.md"
    assert problems == [
        f"designs/e1-copy.yaml is untracked; {froze}, does not have it",
        f"designs/e2.yaml has uncommitted changes against {froze}",
        f"src/halflife/stats/__init__.py is untracked; {froze}, does not have it",
    ]


def test_history_ignores_changes_outside_the_frozen_paths(repo: Path) -> None:
    _append(repo / "docs" / "notes.md", "A note.\n")
    _commit_all(repo, "docs")
    _append(repo / "tools" / "new_tool.py")
    assert vp.history_problems(repo) == (
        [],
        f"src/, designs/, and the preregistration unchanged since its freeze commit "
        f"{_freeze(repo)}",
    )


def test_history_check_is_off_once_e1_sessions_are_committed(repo: Path) -> None:
    _append(repo / "src" / "halflife" / "kit" / "guard.py")
    _commit_all(repo, "a change after the freeze")
    _append(repo / "artifacts" / "e1" / "sessions.jsonl", "{}\n")
    problems, _ = vp.history_problems(repo)
    assert len(problems) == 1 and problems[0].startswith("src/halflife/kit/guard.py changed")
    _commit_all(repo, "bank E1")
    assert vp.history_problems(repo) == (
        [],
        "history check off (artifacts/e1/sessions.jsonl is committed: E1 is banked)",
    )


def test_history_fails_on_a_shallow_clone(repo: Path, tmp_path: Path) -> None:
    _append(repo / "docs" / "notes.md", "A note.\n")
    _commit_all(repo, "a second commit, so a depth-1 clone is shallow")
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow))
    assert vp.history_problems(shallow) == (
        ["shallow clone: the freeze check needs full history (run git fetch --unshallow)"],
        "",
    )


def test_history_needs_the_top_of_a_git_checkout(repo: Path, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    for root in (plain, repo / "src"):
        problems, summary = vp.history_problems(root)
        assert summary == ""
        assert len(problems) == 1
        assert problems[0].startswith(f"{root} is not the top of a git checkout")


def test_history_needs_a_committed_preregistration(tmp_path: Path) -> None:
    root = tmp_path / "draft"
    _append(root / "README.md", "# draft\n")
    _git(root, "init", "-q")
    _commit_all(root, "start")
    _append(root / "prereg" / "0001-e1.md", "# draft\n")
    assert vp.history_problems(root) == (
        ["prereg/0001-e1.md is not committed, so there is no freeze commit to compare with"],
        "",
    )


def test_default_root_is_this_checkout() -> None:
    assert vp.default_root() == REPO

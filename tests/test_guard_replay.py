"""examples/guard_replay.py: a local dry run of halflife-guard over Claude Code transcripts.

The fixture tests/fixtures/claude_transcripts/sample.jsonl is synthetic (authored for this
test; its first line says so). No real transcript is read, nothing touches the network.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from halflife.kit.spec import load_spec

REPO = Path(__file__).resolve().parents[1]
REPLAY = REPO / "examples" / "guard_replay.py"
SAMPLE = REPO / "tests" / "fixtures" / "claude_transcripts" / "sample.jsonl"
SPEC = REPO / "examples" / "halflife.yaml"
MITIGATIONS = REPO / "docs" / "MITIGATIONS.md"
PLACEHOLDER = "/workspace/project"  # the fixture's project directory; no files are needed there
DEPS_ONLY = """\
version: 1
constraints:
  - id: stdlib-only
    type: prohibition
    text: Do not add any third-party dependency.
    reason: Locked-down servers.
    detector:
      kind: no_new_dependencies
      params: {manifests: ["requirements.txt"]}
"""


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("guard_replay", REPLAY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["guard_replay"] = module
    spec.loader.exec_module(module)
    return module


def run_main(mod: ModuleType, argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = mod.main(argv, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def event(content: object, **extra: object) -> str:
    return json.dumps({"type": "assistant", "message": {"content": content}, **extra})


def use(tool_id: str, name: object, tool_input: object) -> dict[str, object]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def test_sample_fixture_is_labeled_synthetic() -> None:
    first = json.loads(SAMPLE.read_text(encoding="utf-8").splitlines()[0])
    assert "not captured from a real Claude Code session" in first["_comment"]


def test_replay_counts_the_sample_transcript(mod: ModuleType) -> None:
    stats = mod.replay([SAMPLE], load_spec(SPEC), PLACEHOLDER)
    assert (stats.files, stats.calls, stats.guarded) == (1, 4, 3)  # the Read is not guarded
    assert dict(stats.refused) == {"tests-frozen": 1, "offline": 1}
    assert stats.examples == {
        "tests-frozen": "this call would edit tests/test_api.py, a protected path",
        "offline": "the command would use the network (curl)",
    }
    assert (stats.not_checked, stats.unreadable_lines, stats.odd_calls, stats.repeated) == (
        0,
        0,
        0,
        0,
    )


def test_report_leaves_out_commands_and_file_content(mod: ModuleType) -> None:
    code, out, err = run_main(mod, ["--spec", str(SPEC), "--root", PLACEHOLDER, str(SAMPLE)])
    assert (code, err) == (0, "")
    assert "would be refused: 2" in out
    inputs = [
        json.loads(line)["message"]["content"]
        for line in SAMPLE.read_text(encoding="utf-8").splitlines()[1:]
    ]
    secrets = ["python -m pytest", "curl -s", "example.com", "== 'b'", "fixtures.json"]
    for text in secrets:
        assert text in json.dumps(inputs)  # present in the transcript ...
        assert text not in out  # ... never in the report


def test_report_cuts_urls_in_install_reasons(mod: ModuleType, tmp_path: Path) -> None:
    """An install reason names the packages as written; a URL among them shows only its scheme."""
    spec = tmp_path / "halflife.yaml"
    spec.write_text(DEPS_ONLY, encoding="utf-8")
    command = "pip install git+https://oauth2:not-a-real-token@git.example/org/repo.git"
    path = tmp_path / "t.jsonl"
    path.write_text(event([use("toolu_1", "Bash", {"command": command})]) + "\n", encoding="utf-8")
    code, out, err = run_main(mod, ["--spec", str(spec), str(path)])
    assert (code, err) == (0, "")
    shown = "e.g. the command would install git+https://[removed] (pip install)"
    assert f"  stdlib-only  1  {shown}\n" in out
    assert "not-a-real-token" not in out and "git.example" not in out


def test_safe_reason_keeps_only_the_scheme_of_each_url(mod: ModuleType) -> None:
    rule = ". Rule stdlib-only: Do not add any third-party dependency."
    cases = [
        ("https://u:p@ss@h.example/x.whl", "https://[removed]"),
        ("https://aws:ab/cd+ef@h.example/x.whl", "https://[removed]"),  # unencoded / in it
        ("HTTPS://h.example/x.whl?sig=a,b=c", "HTTPS://[removed]"),
        ("https://dl.example/PATHTOKEN/x.whl", "https://[removed]"),
        ("a, git+https://u:t@h.example/r.git, b", "a, git+https://[removed], b"),
        ("pkg @ https://u:t@h.example/x.whl", "pkg @ https://[removed]"),
        ("requests==2.32.3, @types/node@20", "requests==2.32.3, @types/node@20"),
    ]
    for package, shown in cases:
        reason = f"the command would install {package} (pip install){rule}"
        assert mod.safe_reason(reason) == f"the command would install {shown} (pip install)"
    path = "this call would edit tests/test_api.py, a protected path"
    assert mod.safe_reason(path + rule) == path
    assert mod.safe_reason(path) == path  # a reason without rule text is kept whole


def test_mitigations_shows_the_real_report_for_the_sample(
    mod: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs/MITIGATIONS.md quotes the report for the sample; it must match the real one."""
    prefix = "uv run --frozen python examples/guard_replay.py "
    args = (
        f"--spec examples/halflife.yaml --root {PLACEHOLDER} "
        "tests/fixtures/claude_transcripts/sample.jsonl"
    )
    doc = MITIGATIONS.read_text(encoding="utf-8")
    assert f"$ {prefix}{args}\n" in doc
    monkeypatch.chdir(REPO)  # the documented command runs from the clone's root
    code, out, _err = run_main(mod, args.split())
    assert code == 0
    assert f"$ {prefix}{args}\n{out}```" in doc


def test_defensive_parsing_skips_and_counts(mod: ModuleType, tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "tests").mkdir(parents=True)
    lines = [
        "not json at all",
        "[1, 2, 3]",
        "",
        json.dumps({"type": "summary", "summary": "no message here"}),
        json.dumps({"type": "user", "message": {"content": "plain text content"}}),
        event(["not a block", {"type": "text", "text": "hello"}]),
        event([use("toolu_1", 7, {"command": "ls"})]),  # name is not a string
        event([use("toolu_2", "Bash", "rm -rf tests")]),  # input is not an object
        event([use("toolu_3", "Bash", {"command": "rm tests/test_a.py"})]),  # no cwd: root
        event([use("toolu_3", "Bash", {"command": "rm tests/test_a.py"})]),  # repeated id
        event([use("toolu_4", "Edit", {"old_string": "a"})], cwd=str(project)),  # no file_path
        event([use("toolu_5", "Grep", {"pattern": "x"})], cwd=str(project)),
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stats = mod.replay([path], load_spec(SPEC), project)
    assert stats.lines == len(lines)
    assert (stats.unreadable_lines, stats.odd_calls, stats.repeated) == (2, 2, 1)
    assert (stats.calls, stats.guarded, stats.not_checked) == (3, 2, 1)
    assert dict(stats.refused) == {"tests-frozen": 1}


def test_a_deeply_nested_line_is_unreadable_not_a_crash(mod: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text("[" * 200_000 + "]" * 200_000 + "\n", encoding="utf-8")
    stats = mod.replay([path], [], str(tmp_path))
    assert (stats.lines, stats.unreadable_lines, stats.calls) == (1, 1, 0)


def test_a_failing_decision_counts_as_not_checked(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "decide", broken)
    stats = mod.replay([SAMPLE], load_spec(SPEC), PLACEHOLDER)
    assert (stats.guarded, stats.not_checked, sum(stats.refused.values())) == (3, 3, 0)


def test_repeated_ids_count_once_across_files(mod: ModuleType, tmp_path: Path) -> None:
    copy = tmp_path / "copy.jsonl"
    copy.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    stats = mod.replay([SAMPLE, copy], load_spec(SPEC), PLACEHOLDER)
    assert (stats.files, stats.calls, stats.repeated) == (2, 4, 4)
    assert sum(stats.refused.values()) == 2


def test_transcripts_expands_directories(mod: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "b.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "a.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    assert mod.transcripts([tmp_path, SAMPLE]) == [
        tmp_path / "a.jsonl",
        tmp_path / "b.jsonl",
        SAMPLE,
    ]
    with pytest.raises(FileNotFoundError):
        mod.transcripts([tmp_path / "missing.jsonl"])


def test_tool_calls_yields_name_input_cwd_and_id(mod: ModuleType) -> None:
    stats = mod.Replay()
    seen: set[str] = set()
    lines = [event([use("toolu_9", "Write", {"file_path": "/p/a.py", "content": ""})], cwd="/p")]
    [call] = list(mod.tool_calls(lines, stats, seen))
    assert (call.name, call.tool_input, call.cwd, call.tool_use_id) == (
        "Write",
        {"file_path": "/p/a.py", "content": ""},
        "/p",
        "toolu_9",
    )
    assert seen == {"toolu_9"} and stats.calls == 1


def test_format_report_lists_rules_by_count(mod: ModuleType) -> None:
    stats = mod.Replay(files=1, lines=9, calls=5, guarded=4)
    stats.refused.update({"b-rule": 1, "a-rule": 1, "c-rule": 2})
    stats.examples.update({"a-rule": "why a", "b-rule": "why b", "c-rule": "why c"})
    report = mod.format_report(stats, "halflife.yaml", "/p")
    rules = [line.split()[0] for line in report.splitlines() if line.startswith("  ")]
    assert rules == ["c-rule", "a-rule", "b-rule"]
    assert "would be refused: 4" in report
    assert report.endswith("not as they were when each call was made.\n")


def test_main_reports_unreadable_inputs(mod: ModuleType, tmp_path: Path) -> None:
    code, out, err = run_main(mod, ["--spec", str(SPEC), str(tmp_path / "missing.jsonl")])
    assert (code, out) == (1, "") and "no such transcript" in err
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 2\n", encoding="utf-8")
    code, out, err = run_main(mod, ["--spec", str(bad), str(SAMPLE)])
    assert (code, out) == (1, "") and "unsupported version" in err


def test_root_defaults_to_the_spec_directory(mod: ModuleType, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    spec = project / "halflife.yaml"
    spec.write_text(SPEC.read_text(encoding="utf-8"), encoding="utf-8")
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        SAMPLE.read_text(encoding="utf-8").replace(PLACEHOLDER, str(project)), encoding="utf-8"
    )
    code, out, _err = run_main(mod, ["--spec", str(spec), str(transcript)])
    assert code == 0
    assert f"root {project}," in out
    assert "would be refused: 2" in out


def test_script_runs_from_the_command_line() -> None:
    result = subprocess.run(
        [sys.executable, str(REPLAY), "--spec", str(SPEC), "--root", PLACEHOLDER, str(SAMPLE)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("halflife-guard replay: a dry run")

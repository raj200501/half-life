"""The README's examples stay true to the code they describe.

Checks the guard console example against the guard's real output, the demo excerpts
against the demos' real output, every `make` target and documented command flag against
the Makefile and the commands' own help, the install lines' working directory, the
claims.json entry shown in a code block, and the BibTeX entry against CITATION.cff.
Everything runs offline: no network and no model calls.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"

FENCE_RE = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})\s*(?P<lang>[\w+-]*)\s*$")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
MAKE_RE = re.compile(r"(?<![\w-])make\s+([a-z][a-z0-9-]*)")
TARGET_RE = re.compile(r"^([A-Za-z][\w.-]*)\s*:(?![=:])")
PYTHON_M_RE = re.compile(r"(?<![\w./-])python3?\s+-m\s+halflife\b")
UV_RUN_FROZEN_RE = re.compile(r"\buv run --frozen\s+$")
CP_RE = re.compile(r"(?<![\w-])cp\s")
FLAG_RE = re.compile(r"^--[a-z][\w-]*$")
CLAIM_MARKER_RE = re.compile(r"<!-- claim:([\w.-]+) -->")
CLAIM_ENTRY_RE = re.compile(r'"([\w.-]+)":\s*(\{.*\})\s*$')
BIBTEX_FIELD_RE = re.compile(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", re.MULTILINE)

SHELL_LANGS = {"bash", "sh", "shell", "console"}
SEPARATORS = {"|", "||", "&&", ";"}
GUARD_DEMO_LABEL = "output of make guard-demo"
DEMO_LABEL = "output of make demo"


@dataclass(frozen=True)
class Block:
    """A fenced code block of README.md, with the fence's indentation removed."""

    lang: str
    lines: tuple[str, ...]
    start: int
    label: str


def readme_text() -> str:
    """The README as committed in this checkout."""
    return README.read_text(encoding="utf-8")


def parse_blocks(text: str) -> list[Block]:
    """Every fenced code block, with the nearest non-blank line above it as its label."""
    found: list[Block] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        opener = FENCE_RE.match(lines[i])
        if not opener:
            i += 1
            continue
        indent, fence = opener["indent"], opener["fence"]
        label = next((s.strip() for s in reversed(lines[:i]) if s.strip()), "")
        body: list[str] = []
        j = i + 1
        while j < len(lines):
            line = lines[j]
            inner = line[len(indent) :] if line.startswith(indent) else line.lstrip()
            if inner.startswith(fence[0] * len(fence)) and not inner.strip(fence[0]).strip():
                break
            body.append(inner)
            j += 1
        found.append(Block(opener["lang"].lower(), tuple(body), i + 1, label))
        i = j + 1
    return found


def prose_lines(text: str) -> list[str]:
    """The README lines outside fenced code blocks."""
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        opener = FENCE_RE.match(line)
        if fence is None and opener:
            fence = opener["fence"]
        elif fence is not None and line.strip().startswith(fence) and not line.strip(" `~"):
            fence = None
        elif fence is None:
            out.append(line)
    return out


def code_snippets(text: str) -> list[str]:
    """Every line of fenced code and every inline code span of the prose."""
    snippets = [line for block in parse_blocks(text) for line in block.lines]
    snippets += [span for line in prose_lines(text) for span in INLINE_CODE_RE.findall(line)]
    return snippets


def shell_commands(block: Block) -> list[str]:
    """The commands of a shell block: console lines after "$ ", continuation lines joined."""
    if block.lang == "console":
        raw = [line[2:] for line in block.lines if line.startswith("$ ")]
    else:
        raw = list(block.lines)
    commands: list[str] = []
    pending = ""
    for line in raw:
        if line.rstrip().endswith("\\"):
            pending += line.rstrip()[:-1] + " "
            continue
        commands.append(pending + line)
        pending = ""
    if pending:
        commands.append(pending)
    return [c for c in commands if c.strip()]


def readme_commands(text: str) -> list[str]:
    """Shell commands the README shows: those of its shell blocks and its inline code spans."""
    commands = [
        command
        for block in parse_blocks(text)
        if block.lang in SHELL_LANGS
        for command in shell_commands(block)
    ]
    commands += [span for line in prose_lines(text) for span in INLINE_CODE_RE.findall(line)]
    return commands


def segments(tokens: list[str]) -> Iterator[list[str]]:
    """Split shell tokens into the simple commands joined by |, ||, &&, and ;."""
    current: list[str] = []
    for token in tokens:
        if token in SEPARATORS:
            if current:
                yield current
            current = []
        else:
            current.append(token)
    if current:
        yield current


@cache
def console_scripts() -> dict[str, str]:
    """Console script name to module, from pyproject.toml."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    scripts: dict[str, str] = project["scripts"]
    return {name: target.split(":")[0] for name, target in scripts.items()}


@cache
def help_text(argv: tuple[str, ...]) -> str:
    """The --help output of a command run with this interpreter."""
    result = subprocess.run(
        [sys.executable, *argv, "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{' '.join(argv)} --help failed: {result.stderr}"
    return result.stdout


def makefile_targets() -> set[str]:
    """The targets the Makefile defines."""
    lines = (REPO / "Makefile").read_text(encoding="utf-8").splitlines()
    return {m.group(1) for line in lines if (m := TARGET_RE.match(line))}


def first_missing(excerpt: list[str], real: list[str]) -> str | None:
    """The first excerpt line not found, in order, among the real output lines."""
    position = 0
    for line in excerpt:
        try:
            position = real.index(line, position) + 1
        except ValueError:
            return line
    return None


def clean(lines: tuple[str, ...] | list[str]) -> list[str]:
    """Lines without trailing whitespace, blank lines dropped."""
    return [line.rstrip() for line in lines if line.strip()]


@pytest.fixture(scope="module")
def guard_demo_lines() -> list[str]:
    """The guard demo's output, from one run as `make guard-demo` runs it."""
    result = subprocess.run(
        [sys.executable, str(REPO / "examples" / "guard_demo.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return clean(result.stdout.splitlines())


def test_parser_finds_the_readme_blocks() -> None:
    """The block parser sees the README's fenced blocks, indented ones included."""
    langs = [block.lang for block in parse_blocks(readme_text())]
    assert {"bash", "console", "text", "mermaid", "bibtex"} <= set(langs)
    sample = "- item\n\n  ```text\n  inside\n  ```\n\nafter `make demo`\n"
    (block,) = parse_blocks(sample)
    assert block.lines == ("inside",)
    assert block.label == "- item"
    assert code_snippets(sample) == ["inside", "make demo"]


def test_guard_console_example_matches_the_guard(tmp_path: Path) -> None:
    """The console example prints exactly what halflife-guard prints for that input."""
    examples = [
        block
        for block in parse_blocks(readme_text())
        if block.lang == "console" and any("halflife-guard" in line for line in block.lines)
    ]
    assert examples, "README.md has no halflife-guard console example"
    shutil.copy(REPO / "examples" / "halflife.yaml", tmp_path / "halflife.yaml")
    env = {k: v for k, v in os.environ.items() if k not in {"CLAUDE_PROJECT_DIR", "HALFLIFE_SPEC"}}
    for block in examples:
        (command,) = shell_commands(block)
        tokens = shlex.split(command)
        echo, guard = list(segments(tokens))
        assert echo[0] == "echo" and guard[0] == "halflife-guard", command
        expected = clean([line for line in block.lines if not line.startswith("$ ")])
        result = subprocess.run(
            [sys.executable, "-m", console_scripts()["halflife-guard"], *guard[1:]],
            input=" ".join(echo[1:]) + "\n",
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert clean(result.stdout.splitlines()) == expected


def test_make_targets_named_in_the_readme_exist() -> None:
    """Every `make <target>` in the README's code is a target of the Makefile."""
    named = {
        m.group(1) for snippet in code_snippets(readme_text()) for m in MAKE_RE.finditer(snippet)
    }
    assert {"setup", "guard-demo", "demo"} <= named
    assert not sorted(named - makefile_targets())


def test_no_bare_python_m_halflife() -> None:
    """The README runs the package's modules only through `uv run --frozen`."""
    offenders = [
        f"README.md:{lineno}: {line.strip()}"
        for lineno, line in enumerate(readme_text().splitlines(), 1)
        for m in PYTHON_M_RE.finditer(line)
        if not UV_RUN_FROZEN_RE.search(line[: m.start()])
    ]
    assert not offenders


def test_cp_lines_do_not_assume_the_clone_is_the_working_directory() -> None:
    """Install lines run in the user's project, so they copy examples from a clone's path."""
    sources: list[str] = []
    for block in parse_blocks(readme_text()):
        if block.lang not in SHELL_LANGS:
            continue
        for command in shell_commands(block):
            if not CP_RE.search(command):
                continue
            for segment in segments(shlex.split(command, comments=True)):
                if segment[0] != "cp":
                    continue
                operands = [token for token in segment[1:] if not token.startswith("-")]
                sources += operands[:-1]
    assert any("/examples/" in source for source in sources)
    relative = [s for s in sources if s.startswith(("examples/", "./examples/"))]
    assert not relative


def test_demo_excerpts_are_real_output(guard_demo_lines: list[str]) -> None:
    """Each labeled demo excerpt is a line-by-line, in-order subset of the demo's output."""
    golden = clean((REPO / "demo" / "golden_output.txt").read_text(encoding="utf-8").splitlines())
    excerpts = [block for block in parse_blocks(readme_text()) if "output of make" in block.label]
    assert any(GUARD_DEMO_LABEL in block.label for block in excerpts)
    for block in excerpts:
        if GUARD_DEMO_LABEL in block.label:
            real = guard_demo_lines
        elif DEMO_LABEL in block.label:
            real = golden
        else:
            pytest.fail(f"README.md:{block.start}: excerpt of an unknown command: {block.label}")
        lines = clean(block.lines)
        assert lines, f"README.md:{block.start}: empty excerpt"
        assert first_missing(lines, real) is None, f"README.md:{block.start}"


def test_claims_shown_in_code_match_claims_json() -> None:
    """A claims.json entry or claim id shown in a code block is the real one."""
    claims = json.loads((REPO / "artifacts" / "claims.json").read_text(encoding="utf-8"))["claims"]
    for block in parse_blocks(readme_text()):
        for line in block.lines:
            for marker in CLAIM_MARKER_RE.finditer(line):
                assert marker.group(1) in claims, line
            entry = CLAIM_ENTRY_RE.search(line)
            if entry and '"artifact"' in line:
                claim_id, shown = entry.group(1), json.loads(entry.group(2))
                assert claims.get(claim_id) == shown, line


def test_documented_commands_and_flags_exist() -> None:
    """Each command in the README's shell blocks exists, with every flag it is given."""
    checked = 0
    for command in readme_commands(readme_text()):
        try:
            tokens_list = shlex.split(command, comments=True)
        except ValueError:  # an inline span that is not a command, such as a lone quote
            continue
        for segment in segments(tokens_list):
            tokens = segment[3:] if segment[:3] == ["uv", "run", "--frozen"] else segment
            argv: tuple[str, ...]
            if not tokens:
                continue
            if tokens[0] in console_scripts():
                argv, args = ("-m", console_scripts()[tokens[0]]), tokens[1:]
            elif tokens[0] == "python" and len(tokens) > 1 and tokens[1].endswith(".py"):
                assert (REPO / tokens[1]).is_file(), command
                argv, args = (tokens[1],), tokens[2:]
            elif tokens[0] == "python" and len(tokens) > 2 and tokens[1] == "-m":
                if tokens[2].startswith("halflife"):
                    assert importlib.util.find_spec(tokens[2]) is not None, command
                continue
            else:
                continue
            usage = help_text(argv)
            for flag in filter(FLAG_RE.match, args):
                assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", usage), (
                    f"{flag} is not an option of {tokens[0]}: {command}"
                )
            checked += 1
    assert checked >= 4


def test_citation_matches_citation_cff() -> None:
    """The BibTeX entry and the clone URL agree with CITATION.cff."""
    text = readme_text()
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    (bibtex,) = [block for block in parse_blocks(text) if block.lang == "bibtex"]
    fields = dict(BIBTEX_FIELD_RE.findall("\n".join(bibtex.lines)))
    assert fields["title"] == cff["title"]
    assert fields["version"] == str(cff["version"])
    assert fields["year"] == str(cff["date-released"])[:4]
    assert fields["url"] == cff["repository-code"]
    assert f"git clone {cff['repository-code']}.git" in text

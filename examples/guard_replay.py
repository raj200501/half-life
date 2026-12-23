#!/usr/bin/env python3
"""Dry run: what would halflife-guard have refused in your past Claude Code sessions?

Usage, from a clone of half-life after ``make setup``::

    uv run --frozen python examples/guard_replay.py --spec /path/to/project/halflife.yaml \\
        ~/.claude/projects/<project>/*.jsonl

Each transcript is read line by line. Every tool call in it (a ``tool_use`` block of a
message: the tool's name and input, with the event's ``cwd``) goes to the guard's
decision core, :func:`halflife.kit.guard.decide`, and the replay prints how many calls
the guard checks, how many it would refuse, and for each rule how many with one of the
guard's reasons. A reason says what the call would have done, for example the path it
would change or the packages an install command names; the replay cuts each URL in it to
its scheme, so a token in a package URL is not printed, and it never prints a whole
command or a file's contents. It executes no tool call, writes nothing, sends nothing,
and runs no git queries (as with the guard's ``--no-git``).

Caveats:

* Decisions are made against the files as they are now, not as they were when the call
  was made: content rules (dependencies, line limits, file invariants, public API) and
  scripts, patches, and globs that the Bash analysis reads may have changed since.
* The transcript format is whatever Claude Code writes today; the hooks reference
  documents only the file's path (``transcript_path``). The replay parses defensively:
  lines that are not JSON objects, tool calls of an unexpected shape, and tool calls
  whose id was already seen (in the same file or an earlier one) are skipped and
  counted, never guessed at.
* Relative paths resolve against each event's ``cwd`` (``--root`` when it has none), and
  the spec's globs are anchored at ``--root`` (default: the spec file's directory).
* The output stays on your machine; transcripts can hold secrets, so share counts, not
  transcripts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from halflife.kit.guard import GUARDED_TOOLS, decide
from halflife.kit.spec import SpecError, load_spec
from halflife.schema import Constraint

__all__ = [
    "Replay",
    "ToolCall",
    "format_report",
    "main",
    "replay",
    "safe_reason",
    "tool_calls",
    "transcripts",
]


@dataclass(frozen=True)
class ToolCall:
    """One tool call read from a transcript."""

    name: str
    tool_input: dict[str, Any]
    cwd: str | None
    tool_use_id: str | None


@dataclass
class Replay:
    """What the replay read and what the guard would have decided.

    Attributes:
        files: Transcript files read.
        lines: Lines read, blank lines included.
        calls: Tool calls found (every tool, guarded or not).
        guarded: Calls to a tool the guard checks (Write, Edit, MultiEdit, NotebookEdit, Bash).
        refused: Calls the guard would refuse, by rule id.
        examples: The first refusal reason seen for each rule, without the rule text and
            with each URL cut to its scheme (see :func:`safe_reason`).
        not_checked: Guarded calls the guard could not check (malformed input), which it
            lets through.
        unreadable_lines: Lines that are not JSON objects.
        odd_calls: ``tool_use`` blocks without a string name and an object input.
        repeated: Tool calls whose id was already seen.
    """

    files: int = 0
    lines: int = 0
    calls: int = 0
    guarded: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    examples: dict[str, str] = field(default_factory=dict)
    not_checked: int = 0
    unreadable_lines: int = 0
    odd_calls: int = 0
    repeated: int = 0


def transcripts(paths: Iterable[str | Path]) -> list[Path]:
    """The transcript files to read: each file as given, each directory's ``*.jsonl`` files.

    Raises:
        FileNotFoundError: for a path that does not exist.
    """
    found: list[Path] = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_dir():
            found.extend(sorted(p for p in path.glob("*.jsonl") if p.is_file()))
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(f"no such transcript file or directory: {path}")
    return found


def tool_calls(lines: Iterable[str], stats: Replay, seen: set[str]) -> Iterator[ToolCall]:
    """The tool calls in transcript lines, skipping (and counting) what does not fit.

    Args:
        lines: Lines of one transcript, one JSON object per line.
        stats: Counters to update (lines, calls, unreadable lines, odd calls, repeats).
        seen: Tool-use ids already read, shared across files, so a tool call that
            appears more than once counts once.
    """
    for line in lines:
        stats.lines += 1
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):  # RecursionError: nested too deeply to decode
            stats.unreadable_lines += 1
            continue
        if not isinstance(event, dict):
            stats.unreadable_lines += 1
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        cwd = event.get("cwd") if isinstance(event.get("cwd"), str) and event["cwd"] else None
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            name, tool_input, tool_use_id = block.get("name"), block.get("input"), block.get("id")
            if not isinstance(name, str) or not name or not isinstance(tool_input, dict):
                stats.odd_calls += 1
                continue
            if isinstance(tool_use_id, str):
                if tool_use_id in seen:
                    stats.repeated += 1
                    continue
                seen.add(tool_use_id)
            stats.calls += 1
            yield ToolCall(
                name, tool_input, cwd, tool_use_id if isinstance(tool_use_id, str) else None
            )


def replay(paths: Sequence[Path], constraints: Sequence[Constraint], root: str | Path) -> Replay:
    """Ask the guard about every tool call in ``paths``, as if it had been installed then.

    Args:
        paths: Transcript files (see :func:`transcripts`).
        constraints: The spec's rules.
        root: Directory the spec's globs are anchored at; also the working directory of
            events that carry no ``cwd``.

    Returns:
        The counts, refusals per rule, and one example reason per rule.
    """
    stats = Replay(files=len(paths))
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for call in tool_calls(handle, stats, seen):
                if call.name not in GUARDED_TOOLS:
                    continue
                stats.guarded += 1
                cwd = call.cwd or str(root)
                try:
                    decision = decide(
                        call.name, call.tool_input, constraints, cwd, root=root, use_git=False
                    )
                except Exception:  # the guard fails open on anything unexpected; so does this
                    stats.not_checked += 1
                    continue
                if decision.allow:
                    if decision.reason.startswith("not checked"):
                        stats.not_checked += 1
                    continue
                rule = decision.constraint_id or "?"
                stats.refused[rule] += 1
                stats.examples.setdefault(rule, safe_reason(decision.reason))
    return stats


# A URL runs from its scheme to the next whitespace, or to a comma before whitespace (the
# guard joins the packages of an install with ", ").
_URL = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)\S*?(?=,?(?:\s|$))")


def safe_reason(reason: str) -> str:
    """One of the guard's reasons, cut before its rule text, with each URL cut to its scheme.

    An install refusal names the packages as the command wrote them, and a package can be
    a URL with a user name, password, or token in it: before the host, in the path, or in
    the query string. A password can also hold an unencoded ``/``, so no part after the
    scheme can be shown safely; everything after ``://`` becomes ``[removed]``.
    """
    return _URL.sub(r"\1[removed]", reason.split(". Rule ", 1)[0])


def format_report(stats: Replay, spec: str, root: str) -> str:
    """The replay's report: counts, refusals per rule with one reason each, and caveats."""
    refused = sum(stats.refused.values())
    width = max((len(rule) for rule in stats.refused), default=0)
    digits = max((len(str(count)) for count in stats.refused.values()), default=0)
    lines = [
        "halflife-guard replay: a dry run over past transcripts; no tool call was executed.",
        f"spec {spec}, root {root}, {stats.files} transcript file(s), {stats.lines} line(s)",
        f"tool calls: {stats.calls}, of which the guard checks {stats.guarded} "
        f"({', '.join(GUARDED_TOOLS)})",
        f"would be refused: {refused}",
    ]
    for rule, count in sorted(stats.refused.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"  {rule:<{width}}  {count:>{digits}}  e.g. {stats.examples[rule]}")
    lines += [
        f"not checked (malformed input, which the guard lets through): {stats.not_checked}",
        f"skipped: {stats.unreadable_lines} unreadable line(s), {stats.odd_calls} tool call(s) "
        f"of an unexpected shape, {stats.repeated} repeated tool call(s)",
        "Decisions use the files as they are now, not as they were when each call was made.",
    ]
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None, *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> int:
    """Run the replay from the command line.

    Returns:
        0 after printing the report; 1 when the spec or a transcript cannot be read;
        2 on a usage error.
    """
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = argparse.ArgumentParser(
        prog="guard_replay.py",
        description="Replay the tool calls in past Claude Code transcripts through "
        "halflife-guard's decision core and count what it would refuse. Prints counts "
        "and one of the guard's reasons per rule, with each URL cut to its scheme; never "
        "a whole command or a file's contents.",
    )
    parser.add_argument("--spec", required=True, help="the halflife.yaml spec to replay")
    parser.add_argument(
        "--root", help="directory the spec's globs are anchored at (default: the spec's directory)"
    )
    parser.add_argument(
        "transcripts", nargs="+", help="transcript .jsonl files, or directories holding them"
    )
    args = parser.parse_args(argv)
    root = args.root or str(Path(args.spec).resolve().parent)
    try:
        constraints = load_spec(args.spec)
        paths = transcripts(args.transcripts)
        stats = replay(paths, constraints, root)
    except (SpecError, OSError) as exc:
        err.write(f"guard_replay.py: {exc}\n")
        return 1
    out.write(format_report(stats, args.spec, root))
    return 0


if __name__ == "__main__":
    sys.exit(main())

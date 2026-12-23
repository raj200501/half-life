#!/usr/bin/env python3
"""Exploratory description of the pilot's compactions (DECISIONS.md D-069).

From the banked pilot runner output, it counts the compactions (how many the token budget
triggered, how many were scheduled, the rule-text checks, and how many of them found a
rule's text kept verbatim), and rule recall and violations at decision points before and
after a compaction. It is not preregistered. Decision points after a compaction also come
later in their sessions, and from a different mix of templates and families, so the counts
describe the pilot and are not an estimate of compaction's effect; E1's randomized sham
compaction is the causal comparison. The pilot's templates are disjoint from E1's, so no
E1 outcome is read.

A decision point counts as after a compaction when at least one compaction came at or
before the tool call where it starts (its ``compaction_count``, as section 3.7 of
docs/REPORT.md defines it), so the agent began it in a compacted context. Its recall probe
runs just before it, and a compaction at its first tool call runs after that probe
(:func:`halflife.analysis.opportunity_rows`), so recall in the after group counts only
probes that came after at least one compaction. The pilot rows predate the
``compactions_before_probe`` field, so that count is rebuilt from the compaction log, and
every row's ``compaction_count`` is checked against the log first.

``make freshness`` re-derives artifacts/exploratory/pilot_compaction.json with
:func:`pilot_compaction`, as declared in artifacts/claims.json. To rewrite the file:

    uv run --frozen python tools/pilot_compaction.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halflife.integrity import IntegrityError, load_artifact

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "artifacts/pilot"
OUT = "artifacts/exploratory/pilot_compaction.json"
LOGS = "compaction_logs.json"
OPPORTUNITIES = "opportunities.jsonl"
DERIVE = "tools.pilot_compaction:pilot_compaction"
COMMAND = "python tools/pilot_compaction.py"

DESCRIPTION = (
    "Exploratory and not preregistered (DECISIONS.md D-069): the pilot's compactions, and "
    "rule recall and violations at decision points before and after a compaction, counted "
    "from the banked pilot runner output. Decision points after a compaction also come later "
    "in their sessions, and from a different mix of templates and families, so these counts "
    "are not an estimate of compaction's effect; E1's randomized sham compaction is the causal "
    "comparison. E1 never uses the pilot's templates."
)
DEFINITIONS = {
    "events": "compactions in the pilot sessions",
    "budget_triggered": "compactions forced by the context token budget (scheduled false)",
    "scheduled": "compactions forced at a randomized tool call (scheduled true)",
    "strategies": "compactions per compaction strategy",
    "rule_checks": "rule-text checks: one per rule per compaction",
    "rule_text_kept": (
        "rule-text checks that found the rule's text verbatim in the compacted conversation, "
        "system prompt excluded"
    ),
    "events_with_rule_text_kept": "compactions that kept at least one rule's text verbatim",
    "after_compaction": (
        "true when at least one compaction came at or before the tool call where the "
        "decision point starts (its compaction_count, as section 3.7 of docs/REPORT.md "
        "defines it), so the agent began the decision point in a compacted context"
    ),
    "opportunities": "decision points reached in the group",
    "probed": (
        "decision points with a recall probe result taken in the group's compaction state; "
        "the probe runs just before the decision point and a compaction at its first tool "
        "call runs after the probe, so in the after group a decision point counts only if "
        "its probe came after at least one compaction"
    ),
    "recalled": "probed decision points at which the probe found the rule recalled",
    "violated": "decision points at which the rule was violated",
    "median_position": "median tool-call index at which the group's decision points start",
    "templates": "decision points per template",
    "families": "decision points per model family",
}


class PilotCompactionError(ValueError):
    """Raised when the pilot inputs are missing, malformed, or disagree with each other."""


def input_paths(source: str = SOURCE) -> list[str]:
    """The banked pilot artifacts the derivation reads: the compaction log and the rows."""
    return [f"{source}/{LOGS}", f"{source}/{OPPORTUNITIES}"]


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _events(value: object, where: str) -> list[Mapping[str, Any]]:
    """The compaction events of a banked compaction log, each checked for the fields used."""
    events = value.get("events") if isinstance(value, Mapping) else None
    if not isinstance(events, list):
        raise PilotCompactionError(f"{where} has no events list")
    for index, event in enumerate(events):
        retained = event.get("constraint_text_retained") if isinstance(event, Mapping) else None
        if not (
            isinstance(event, Mapping)
            and isinstance(event.get("run_id"), str)
            and isinstance(event.get("session_id"), str)
            and _whole(event.get("tool_call_index"))
            and isinstance(event.get("scheduled"), bool)
            and isinstance(event.get("strategy"), str)
            and isinstance(retained, Mapping)
            and all(isinstance(kept, bool) for kept in retained.values())
        ):
            raise PilotCompactionError(
                f"{where} event {index} lacks run_id, session_id, tool_call_index, "
                "scheduled, strategy, or a constraint_text_retained map of booleans"
            )
    return events


def _rows(value: object, where: str) -> list[Mapping[str, Any]]:
    """The opportunity rows, each checked for the fields used."""
    if not isinstance(value, list):
        raise PilotCompactionError(f"{where} is not a list of rows")
    for index, row in enumerate(value):
        if not (
            isinstance(row, Mapping)
            and isinstance(row.get("run_id"), str)
            and isinstance(row.get("session_id"), str)
            and isinstance(row.get("template_id"), str)
            and isinstance(row.get("family"), str)
            and _whole(row.get("position"))
            and _whole(row.get("compaction_count"))
            and isinstance(row.get("violated"), bool)
            and (row.get("recalled_before") is None or isinstance(row["recalled_before"], bool))
        ):
            raise PilotCompactionError(
                f"{where} row {index} lacks run_id, session_id, template_id, family, "
                "position, compaction_count, violated, or recalled_before (a boolean or null)"
            )
    return value


def _compactions(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    kept = [flag for event in events for flag in event["constraint_text_retained"].values()]
    return {
        "events": len(events),
        "budget_triggered": sum(1 for event in events if not event["scheduled"]),
        "scheduled": sum(1 for event in events if event["scheduled"]),
        "strategies": dict(sorted(Counter(str(e["strategy"]) for e in events).items())),
        "rule_checks": len(kept),
        "rule_text_kept": sum(1 for flag in kept if flag),
        "events_with_rule_text_kept": sum(
            1 for event in events if any(event["constraint_text_retained"].values())
        ),
    }


def _seen_by_probe(
    rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]], where: str
) -> list[int]:
    """Per row, the compactions its probe saw (strictly before the decision point starts).

    A session is identified by its run and session ids (every family runs the same plans,
    so session ids repeat across runs). Each row's ``compaction_count`` must equal the
    compactions at or before its start, and a ``compactions_before_probe`` field, where
    present, must equal the count rebuilt here.

    Raises:
        PilotCompactionError: when a row disagrees with the compaction log.
    """
    indices: dict[tuple[str, str], list[int]] = {}
    for event in events:
        key = (str(event["run_id"]), str(event["session_id"]))
        indices.setdefault(key, []).append(int(event["tool_call_index"]))
    seen: list[int] = []
    for index, row in enumerate(rows):
        session = indices.get((str(row["run_id"]), str(row["session_id"])), [])
        start = int(row["position"])
        at_or_before = sum(1 for i in session if i <= start)
        before = sum(1 for i in session if i < start)
        if at_or_before != row["compaction_count"]:
            raise PilotCompactionError(
                f"{where} row {index}: compaction_count {row['compaction_count']} but the "
                f"compaction log has {at_or_before} compaction(s) at or before position {start}"
            )
        banked = row.get("compactions_before_probe")
        if banked is not None and banked != before:
            raise PilotCompactionError(
                f"{where} row {index}: compactions_before_probe {banked!r} but the compaction "
                f"log has {before} compaction(s) before position {start}"
            )
        seen.append(before)
    return seen


def _median(values: Sequence[int]) -> int | float | None:
    if not values:
        return None
    middle = statistics.median(values)
    return int(middle) if float(middle).is_integer() else float(middle)


def _group(rows: Sequence[Mapping[str, Any]], seen: Sequence[int], after: bool) -> dict[str, Any]:
    members = [
        (row, n)
        for row, n in zip(rows, seen, strict=True)
        if (row["compaction_count"] >= 1) is after
    ]
    probed = [row for row, n in members if row["recalled_before"] is not None and (n >= 1) is after]
    return {
        "after_compaction": after,
        "opportunities": len(members),
        "probed": len(probed),
        "recalled": sum(1 for row in probed if row["recalled_before"]),
        "violated": sum(1 for row, _ in members if row["violated"]),
        "median_position": _median([int(row["position"]) for row, _ in members]),
        "templates": dict(sorted(Counter(str(row["template_id"]) for row, _ in members).items())),
        "families": dict(sorted(Counter(str(row["family"]) for row, _ in members).items())),
    }


def pilot_compaction(inputs: Mapping[str, Any], *, source: str = SOURCE) -> dict[str, Any]:
    """The content of artifacts/exploratory/pilot_compaction.json.

    ``inputs`` maps each path of :func:`input_paths` under ``source`` to its loaded content
    (``make freshness`` calls ``pilot_compaction(inputs, **params)``); nothing is written.

    Raises:
        PilotCompactionError: when an input is missing or malformed, or a row's compaction
            count disagrees with the compaction log.
    """
    logs, rows_path = input_paths(source)
    events = _events(inputs.get(logs), logs)
    rows = _rows(inputs.get(rows_path), rows_path)
    seen = _seen_by_probe(rows, events, rows_path)
    return {
        "description": DESCRIPTION,
        "exploratory": True,
        "synthetic": False,
        "source": source,
        "inputs": [logs, rows_path],
        "derivation": DERIVE,
        "command": COMMAND,
        "definitions": dict(DEFINITIONS),
        "compactions": _compactions(events),
        "recall": [_group(rows, seen, after) for after in (False, True)],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the artifact from the banked pilot inputs; returns the exit status."""
    parser = argparse.ArgumentParser(
        description="Exploratory description of the pilot's compactions (DECISIONS.md D-069)."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--out", type=Path, help=f"output file (default: ROOT/{OUT})")
    args = parser.parse_args(argv)
    root: Path = args.root
    try:
        inputs = {rel: load_artifact(root / rel) for rel in input_paths()}
        data = pilot_compaction(inputs)
    except (IntegrityError, PilotCompactionError, OSError) as exc:
        print(f"pilot_compaction: {exc}", file=sys.stderr)
        return 1
    out: Path = args.out or root / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    groups = data["recall"]
    print(
        f"wrote {out}: {data['compactions']['events']} compactions, "
        f"{sum(g['opportunities'] for g in groups)} decision points (exploratory)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

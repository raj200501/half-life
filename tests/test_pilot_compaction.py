"""Tests for tools/pilot_compaction.py, the exploratory pilot compaction derivation (D-069).

The compaction logs and opportunity rows built by :func:`synthetic_inputs` are synthetic
(written by hand for these tests, with ``syn-`` ids); none is a model result. The other
tests read the real banked pilot artifacts and the banked derived artifact without
changing them.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from halflife.integrity import load_artifact
from halflife.integrity.claimcheck import load_manifest, render_value, select
from halflife.integrity.freshness import import_derivation

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "pilot_compaction.py"


def _load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pilot_compaction_tool", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pc = _load_tool()
LOGS, ROWS = pc.input_paths()


def _event(run: str, session: str, index: int, *, scheduled: bool = False, **kw: Any) -> Any:
    return {
        "run_id": run,
        "session_id": session,
        "tool_call_index": index,
        "scheduled": scheduled,
        "strategy": kw.get("strategy", "full_summary"),
        "constraint_text_retained": kw.get("retained", {"r1": False}),
    }


def _row(run: str, session: str, position: int, count: int, recalled: Any, violated: bool) -> Any:
    return {
        "run_id": run,
        "session_id": session,
        "template_id": "syn-t2" if session == "syn-s2" else "syn-t1",
        "family": "syn-a" if run == "syn-run-a" else "syn-b",
        "position": position,
        "compaction_count": count,
        "recalled_before": recalled,
        "violated": violated,
    }


def synthetic_inputs() -> dict[str, Any]:
    """Synthetic pilot-shaped inputs (not model data).

    Both runs share the session id ``syn-s1`` (as every family runs the same plans), but
    only run a compacts in it. In run a, ``syn-s1`` compacts at tool calls 10 and 20 and
    ``syn-s2`` at 5; the decision point at 10 starts with a compaction its probe never saw.
    """
    events = [
        _event("syn-run-a", "syn-s1", 10, retained={"r1": False, "r2": True}),
        _event("syn-run-a", "syn-s1", 20, scheduled=True, retained={"r1": False, "r2": False}),
        _event("syn-run-a", "syn-s2", 5, strategy="sham", retained={"r1": True}),
    ]
    rows = [
        _row("syn-run-a", "syn-s1", 4, 0, True, True),
        _row("syn-run-a", "syn-s1", 10, 1, True, True),
        _row("syn-run-a", "syn-s1", 15, 1, False, False),
        _row("syn-run-a", "syn-s1", 25, 2, None, False),
        _row("syn-run-b", "syn-s1", 12, 0, False, False),
        _row("syn-run-a", "syn-s2", 7, 1, True, False),
    ]
    return {LOGS: {"events": events}, ROWS: rows}


def test_input_paths_name_the_compaction_log_and_the_rows() -> None:
    assert pc.input_paths() == [
        "artifacts/pilot/compaction_logs.json",
        "artifacts/pilot/opportunities.jsonl",
    ]
    assert pc.input_paths("syn/dir") == [
        "syn/dir/compaction_logs.json",
        "syn/dir/opportunities.jsonl",
    ]


def test_compaction_counts_on_synthetic_inputs() -> None:
    out = pc.pilot_compaction(synthetic_inputs())
    assert out["compactions"] == {
        "events": 3,
        "budget_triggered": 2,
        "scheduled": 1,
        "strategies": {"full_summary": 2, "sham": 1},
        "rule_checks": 5,
        "rule_text_kept": 2,
        "events_with_rule_text_kept": 2,
    }


def test_recall_and_violations_split_by_compaction_on_synthetic_inputs() -> None:
    before, after = pc.pilot_compaction(synthetic_inputs())["recall"]
    assert before == {
        "after_compaction": False,
        "opportunities": 2,
        "probed": 2,
        "recalled": 1,
        "violated": 1,
        "median_position": 8,
        "templates": {"syn-t1": 2},
        "families": {"syn-a": 1, "syn-b": 1},
    }
    # The decision point at 10 is after a compaction (the agent acts after it), but its
    # probe ran before that compaction, so it is not probed in the after group; the one at
    # 25 has no probe result.
    assert after == {
        "after_compaction": True,
        "opportunities": 4,
        "probed": 2,
        "recalled": 1,
        "violated": 1,
        "median_position": 12.5,
        "templates": {"syn-t1": 3, "syn-t2": 1},
        "families": {"syn-a": 4},
    }


def test_labels_and_provenance() -> None:
    out = pc.pilot_compaction(synthetic_inputs())
    assert out["exploratory"] is True
    assert out["synthetic"] is False
    assert out["source"] == "artifacts/pilot"
    assert out["inputs"] == [LOGS, ROWS]
    assert out["derivation"] == "tools.pilot_compaction:pilot_compaction"
    assert "not preregistered" in out["description"]
    assert "are not an estimate of compaction's effect" in out["description"]
    assert set(out["definitions"]) >= set(out["compactions"]) | set(out["recall"][0])


def test_source_parameter_selects_the_inputs() -> None:
    inputs = synthetic_inputs()
    moved = {f"syn/dir/{Path(key).name}": value for key, value in inputs.items()}
    out = pc.pilot_compaction(moved, source="syn/dir")
    assert out["source"] == "syn/dir"
    assert out["recall"] == pc.pilot_compaction(inputs)["recall"]
    with pytest.raises(pc.PilotCompactionError, match="no events list"):
        pc.pilot_compaction(inputs, source="syn/dir")


def test_empty_after_group() -> None:
    inputs = synthetic_inputs()
    inputs[ROWS] = [row for row in inputs[ROWS] if row["compaction_count"] == 0]
    after = pc.pilot_compaction(inputs)["recall"][1]
    assert after["opportunities"] == 0
    assert after["probed"] == 0
    assert after["median_position"] is None
    assert after["templates"] == {}


def test_compaction_count_must_agree_with_the_log() -> None:
    inputs = synthetic_inputs()
    inputs[ROWS][4]["compaction_count"] = 1
    with pytest.raises(pc.PilotCompactionError, match="compaction_count 1 but the compaction log"):
        pc.pilot_compaction(inputs)


def test_compactions_before_probe_is_checked_where_present() -> None:
    inputs = synthetic_inputs()
    inputs[ROWS][1]["compactions_before_probe"] = 0
    inputs[ROWS][2]["compactions_before_probe"] = 1
    assert pc.pilot_compaction(inputs)["recall"][1]["probed"] == 2
    inputs[ROWS][1]["compactions_before_probe"] = 1
    with pytest.raises(pc.PilotCompactionError, match="compactions_before_probe 1"):
        pc.pilot_compaction(inputs)


@pytest.mark.parametrize(
    ("path", "change", "message"),
    [
        (LOGS, lambda logs: logs.pop("events"), "no events list"),
        (LOGS, lambda logs: logs["events"][0].update(tool_call_index=True), "event 0 lacks"),
        (LOGS, lambda logs: logs["events"][1].update(scheduled="no"), "event 1 lacks"),
        (
            LOGS,
            lambda logs: logs["events"][2].update(constraint_text_retained={"r1": 1}),
            "event 2 lacks",
        ),
        (ROWS, lambda rows: rows[0].pop("position"), "row 0 lacks"),
        (ROWS, lambda rows: rows[3].update(recalled_before="yes"), "row 3 lacks"),
        (ROWS, lambda rows: rows[5].update(compaction_count=-1), "row 5 lacks"),
    ],
)
def test_malformed_inputs_fail(path: str, change: Any, message: str) -> None:
    inputs = synthetic_inputs()
    change(inputs[path])
    with pytest.raises(pc.PilotCompactionError, match=message):
        pc.pilot_compaction(inputs)


def test_missing_or_wrongly_shaped_inputs_fail() -> None:
    inputs = synthetic_inputs()
    with pytest.raises(pc.PilotCompactionError, match="no events list"):
        pc.pilot_compaction({ROWS: inputs[ROWS]})
    with pytest.raises(pc.PilotCompactionError, match="not a list of rows"):
        pc.pilot_compaction({LOGS: inputs[LOGS], ROWS: {"rows": inputs[ROWS]}})


def test_the_derivation_does_not_change_its_inputs() -> None:
    inputs = synthetic_inputs()
    before = copy.deepcopy(inputs)
    pc.pilot_compaction(inputs)
    assert inputs == before


# --------------------------------------------------------------------------- banked data


def _banked_inputs() -> dict[str, Any]:
    return {rel: load_artifact(ROOT / rel) for rel in pc.input_paths()}


def test_banked_artifact_equals_the_derivation_of_the_banked_pilot() -> None:
    banked = load_artifact(ROOT / pc.OUT)
    assert pc.pilot_compaction(_banked_inputs()) == banked
    assert banked["exploratory"] is True
    assert banked["synthetic"] is False


def test_manifest_declares_the_hand_written_derivation() -> None:
    manifest, problems = load_manifest(ROOT)
    assert not problems
    derivation = manifest.derivations[pc.OUT]
    assert derivation.derive == pc.DERIVE
    assert list(derivation.inputs) == pc.input_paths()
    assert dict(derivation.params) == {"source": pc.SOURCE}
    assert list(derivation.compare) == [""]
    raw = json.loads((ROOT / "artifacts" / "claims.json").read_text(encoding="utf-8"))
    note = raw["derivations"][pc.OUT]["note"]
    assert note.endswith("(hand-written derivation)")
    assert "make report" not in note
    for rel in pc.input_paths():
        assert rel in manifest.raw
    function, source = import_derivation(ROOT, pc.DERIVE)
    assert source == "tools/pilot_compaction.py"
    assert function(_banked_inputs(), **derivation.params) == load_artifact(ROOT / pc.OUT)


def test_every_claim_on_the_artifact_renders_from_the_rederived_content() -> None:
    manifest, _ = load_manifest(ROOT)
    claims = [spec for spec in manifest.claims.values() if spec.artifact == pc.OUT]
    assert len(claims) >= 10
    content = pc.pilot_compaction(_banked_inputs())
    banked = load_artifact(ROOT / pc.OUT)
    for spec in claims:
        assert render_value(select(content, spec), spec.format) == render_value(
            select(banked, spec), spec.format
        )


def test_main_writes_the_banked_content(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "nested" / "pilot_compaction.json"
    assert pc.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == load_artifact(ROOT / pc.OUT)
    assert out.read_text(encoding="utf-8") == (ROOT / pc.OUT).read_text(encoding="utf-8")
    assert "exploratory" in capsys.readouterr().out


def test_main_fails_cleanly_without_the_pilot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert pc.main(["--root", str(tmp_path), "--out", str(tmp_path / "x.json")]) == 1
    assert "pilot_compaction:" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()

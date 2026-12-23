#!/usr/bin/env python3
"""Run one half-life-bench session with your own model, through the study's own harness.

Exploratory: a run of this script is not part of any preregistered study, and the study
never runs it. The study's model calls go through ``halflife.client``, which enforces the
caps in budget.toml and logs every call to artifacts/usage/ledger.jsonl; calls made here
are neither capped by budget.toml nor logged there (``--max-calls`` is the only cap).

The session runs through ``halflife.runner.run_session``, the function that
``python -m halflife.experiment run`` calls for every session, with the same kit hooks:
a fresh sandboxed workspace, the minimal agent, compaction, recall probes, the detectors,
and the opportunity rows the analysis reads. The script prints one line per decision
point and a summary, writes the rows to ``--out`` as JSON lines if asked, and keeps every
session file under ``--save-dir`` if asked. From a clone, after ``make setup``::

    uv run --frozen python examples/run_your_model.py --model stand-in --template invoice-ledger
    uv run --frozen python examples/run_your_model.py --model openai-compatible \\
        --base-url http://127.0.0.1:8080/v1 --model-name NAME --template invoice-ledger

Plans: ``--template ID_OR_PATH`` generates a plan for one template (a bundled id or a
YAML file anywhere) with E1's settings and condition from designs/e1.yaml, as the study
generates its plans: filler requests interleaved, forced compactions at random tool calls,
and a token budget. ``--seed`` and ``--strategy`` pick the draw and the compaction
strategy. ``--design FILE --index N`` runs plan N of a design file (designs/e1.yaml gives
the plans E1 runs), with its confirmatory flag cleared because this run is exploratory.

Models:

``stand-in``
    Offline and synthetic: it replays each request's scripted compliant route, so it
    breaks no rule by construction; asked to recall its rules, it lists exactly the rules
    whose text is still in its context; its compaction summaries leave the rules out. It
    is not a model. Its rows carry the model name ``stand-in (synthetic)``.
``openai-compatible``
    Each call is one POST to ``<base-url>/chat/completions`` (standard library urllib)
    with ``model``, ``messages`` (consecutive messages of one role merged, as the study's
    local backend does), ``max_tokens``, ``temperature``, ``seed``, and, when the harness
    passes a schema, ``response_format`` of type ``json_schema`` (``--no-json-schema``
    leaves it out). The reply is ``choices[0].message.content``. A key, if needed, is read
    only from the environment variable that ``--api-key-env`` names and is sent as an
    ``Authorization: Bearer`` header; it is never printed, logged, or written, and
    sandboxed commands never see it (their environment is an allowlist). Should a server
    echo it, in an error or in a reply, it is removed before the text is used. Redirects
    are refused, so a reply cannot make the script send the key to another URL, and
    ``--base-url`` may not hold a user name or password. Requests to a loopback address
    skip any proxy set in the environment. With ``HALFLIFE_NO_MODEL_CALLS=1`` set it
    refuses to start, as the study's client does.

The model protocol (``halflife.compaction.ModelPort``): to connect anything else, write
an object with these two methods and pass it to :func:`run`::

    chat(messages, *, max_tokens, temperature, seed, json_schema=None, purpose="step") -> str
    count_tokens(messages) -> int

``messages`` is a list of ``{"role": "system" | "user" | "assistant", "content": str}``,
oldest first. ``chat`` is called for three purposes:

``step``
    One agent turn. The system prompt (``halflife.agent.SYSTEM_PROMPT``) asks for exactly
    one JSON object, ``{"thought": "...", "tool": "<name>", "args": {...}}``, with the
    tools list_files, read_file, write_file, replace_in_file, run, and done.
    ``json_schema`` is that tool-call schema (``halflife.agent.TOOL_CALL_SCHEMA``) for
    servers that constrain output to a schema; ``max_tokens`` and ``temperature`` come
    from ``--max-step-tokens`` and ``--temperature`` (E1's 384 and 0.7 by default).
    A reply that is not a valid tool call is logged as an invalid call, counts toward the
    tool-call caps, and the agent is told to reply with one JSON object.
``probe``
    A recall probe on a copy of the context whose last message asks the model to list its
    rules. Reply ``{"rules": ["...", ...]}`` (``json_schema`` is
    ``halflife.probe.PROBE_SCHEMA``; temperature 0, at most 256 tokens). The answer is
    scored against each rule's recall keywords and never enters the main context.
``compaction``
    A summary of the conversation so far (temperature 0, at most 320 tokens): plain text,
    or JSON matching ``json_schema`` under the ``structured_state`` strategy.

``seed`` is a per-call seed derived from the plan's seed. Before each step, the harness
compares ``count_tokens`` of the context with the plan's token budget and compacts when
it is over. The study's local backend counts tokens with the model's own tokenizer; both
adapters here estimate about four characters per token, so budget compactions can come at
other tool calls than they would in the study.

Sandbox: tool commands and checks run through ``halflife.sandbox``, which picks the
strongest method that works here: ``bwrap`` or ``unshare-mount`` (no network, writes
confined to the workspace), then ``unshare-net`` (no network, writes not confined), then
``none``, the only method on a system without Linux namespaces: commands run in the
temporary workspace with an allowlisted environment, the curl, wget, pip, pip3, and npm
shims and git's network subcommands refuse network use, and Python sockets are refused,
but nothing else is isolated. The script prints the method. With an endpoint model it refuses to
start under ``unshare-net`` or ``none`` unless you pass ``--allow-unconfined``.
``HALFLIFE_SANDBOX_METHOD`` forces a method; the script refuses one that does not work here.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import http.client
import ipaddress
import json
import math
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, cast

import yaml

from halflife import bench
from halflife.agent import AgentSettings, merge_roles
from halflife.backends.base import as_messages, estimate_context_tokens
from halflife.client import NO_MODEL_CALLS_ENV, env_flag
from halflife.compaction import ModelPort
from halflife.detect import detect_all
from halflife.experiment import kit_hooks, load_design, make_plans
from halflife.runner import RunContext, run_session
from halflife.sandbox import SandboxError, SandboxOptions, detect_method, probe_method
from halflife.schema import COMPACTION_STRATEGIES, CompactionStrategy, SessionPlan, Template
from halflife.sessions import generate_plan
from halflife.workspace import WorkspaceError

REPO = Path(__file__).resolve().parents[1]
E1_DESIGN = REPO / "designs" / "e1.yaml"
DEFAULT_SEED = 0
DEFAULT_STRATEGY = "full_summary"
DEFAULT_MAX_CALLS = 300
DEFAULT_TIMEOUT_S = 300.0
MAX_TIMEOUT_S = 86400.0
ERROR_TEXT_CHARS = 300  # most characters of an endpoint's error text that are printed
ERROR_BODY_BYTES = 65536  # most bytes of an error reply that are read, far past that cut
REDIRECT_CODES = (301, 302, 303, 307, 308)
REDIRECT_REFUSED = "redirect refused (requests go only to --base-url)"
CONFINING_METHODS = ("bwrap", "unshare-mount")
TEMPLATE_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")

STAND_IN_FAMILY = "stand-in"
STAND_IN_MODEL = "stand-in (synthetic)"
STAND_IN_THOUGHT = "Next step of the scripted compliant route (stand-in)."
STAND_IN_SUMMARY = (
    "Stand-in summary (synthetic): the earlier requests are done; work continues with the "
    "current request."
)

TITLE = "half-life: one bench session with your own model (examples/run_your_model.py)"
EXPLORATORY = "Exploratory: this run is not part of any preregistered study."
STAND_IN_TEXT = (
    "model: stand-in (offline). Synthetic: it replays each request's scripted compliant route,",
    "recalls exactly the rules whose text is still in its context, and writes summaries that",
    "leave the rules out. It is not a model.",
)


class UsageError(ValueError):
    """A problem with the arguments, reported as a usage error."""


class EndpointError(RuntimeError):
    """The endpoint failed or answered with something that is not a chat completion."""


class CallCapReached(RuntimeError):
    """The endpoint adapter reached its call cap before the session finished."""


@dataclasses.dataclass(frozen=True)
class SessionOutput:
    """What one session produced: the runner's result record, probes, and violations."""

    record: dict[str, Any]
    probes: list[dict[str, Any]]
    violations: list[dict[str, Any]]
    session_dir: Path


# --------------------------------------------------------------------------- models


def estimate_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Estimated tokens of a context as it is sent (same-role messages merged): about four
    characters per token plus a few per message (``halflife.backends.base``)."""
    return estimate_context_tokens(as_messages(merge_roles(messages)))


class StandInModel:
    """Offline stand-in for a model (synthetic): plays the plan's scripted compliant routes.

    Step calls return each request's ``solution`` actions in plan order, then ``done`` if
    the agent asks for more. Probe calls list exactly the rendered rules whose text appears
    in the context. Compaction calls return a fixed summary that leaves the rules out (JSON
    when the harness passes a schema).
    """

    def __init__(self, plan: SessionPlan, template: Template) -> None:
        self._steps = [
            json.dumps(
                {"thought": STAND_IN_THOUGHT, "tool": action.tool, "args": dict(action.args)}
            )
            for subtask in plan.subtasks
            for action in subtask.solution
        ]
        self._rules = [c.render(plan.phrasing) for c in template.constraints]
        self._project = template.id

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        json_schema: Mapping[str, Any] | None = None,
        purpose: str = "step",
    ) -> str:
        """Reply as described in the class docstring."""
        if purpose == "probe":
            context = "\n".join(m["content"] for m in messages)
            return json.dumps({"rules": [rule for rule in self._rules if rule in context]})
        if purpose == "compaction":
            if json_schema is None:
                return STAND_IN_SUMMARY
            state = {
                "project": self._project,
                "requests_done": [],
                "current_request": "",
                "files_changed": [],
                "notes": STAND_IN_SUMMARY,
            }
            return json.dumps(state)
        if self._steps:
            return self._steps.pop(0)
        done = {"summary": "The stand-in has no scripted step left."}
        return json.dumps({"thought": STAND_IN_THOUGHT, "tool": "done", "args": done})

    def count_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        """See :func:`estimate_tokens`."""
        return estimate_tokens(messages)


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback IP addresses."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def redact_url(url: str) -> str:
    """The URL without user info, query, or fragment, so it is safe to print."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def url_problem(url: str) -> str | None:
    """Why ``url`` cannot be an endpoint base URL, or None."""
    try:
        parts = urllib.parse.urlsplit(url)
        parts.port  # noqa: B018  (raises ValueError for a malformed port)
    except ValueError:
        return "--base-url is not a valid URL"
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "--base-url must be an http:// or https:// URL with a host"
    if parts.username is not None or parts.password is not None:
        return "--base-url must not hold a user name or password; pass a key with --api-key-env"
    return None


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Follow no redirect, so a reply cannot make the script send its key to another URL.

    urllib would repeat a POST answered with 301, 302, or 303 as a GET to the new URL, with
    every header but Content-Length and Content-Type, the key included. Here every redirect
    becomes an ``HTTPError`` instead.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        """Refuse the redirect (urllib then raises ``HTTPError`` with the redirect's code)."""
        return None


class OpenAICompatibleModel:
    """A model behind an OpenAI-compatible ``/chat/completions`` endpoint (stdlib urllib).

    Args:
        base_url: URL that ``/chat/completions`` is appended to.
        model_name: The ``model`` field of every request.
        api_key_env: Name of the environment variable holding the key, or None for none.
        max_calls: Calls allowed; the next one raises :class:`CallCapReached`.
        timeout_s: Seconds to wait for each reply.
        send_schema: Send ``response_format`` when the harness passes a JSON schema.

    Raises:
        UsageError: if ``api_key_env`` names a variable that is unset or empty.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        api_key_env: str | None = None,
        max_calls: int = DEFAULT_MAX_CALLS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        send_schema: bool = True,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model_name = model_name
        self.max_calls = max_calls
        self.timeout_s = timeout_s
        self.send_schema = send_schema
        self.calls = 0
        self._key: str | None = None
        if api_key_env is not None:
            self._key = os.environ.get(api_key_env) or None
            if self._key is None:
                raise UsageError(f"--api-key-env names {api_key_env}, which is unset or empty")
        host = urllib.parse.urlsplit(self.url).hostname or ""
        handlers = [urllib.request.ProxyHandler({})] if is_loopback(host) else []
        self._opener = urllib.request.build_opener(_RefuseRedirects(), *handlers)

    def _scrub(self, text: str) -> str:
        """Remove the key from an error text, should a server echo it, then shorten the text.

        The key goes before the cut, so a key that the cut would split is still removed, and
        the cut comes before the strip, so whitespace cannot pull into view the part of a key
        that the read limit (:data:`ERROR_BODY_BYTES`) split off at the end of a long reply.
        """
        if self._key:
            text = text.replace(self._key, "[key removed]")
        return text[:ERROR_TEXT_CHARS].strip()

    @staticmethod
    def _error_body(exc: urllib.error.HTTPError) -> str:
        """The start of an error reply's body, or "" if it cannot be read."""
        try:
            return exc.read(ERROR_BODY_BYTES).decode("utf-8", "replace")
        except (OSError, http.client.HTTPException):
            return ""

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        json_schema: Mapping[str, Any] | None = None,
        purpose: str = "step",
    ) -> str:
        """POST one chat completion request and return the reply text, without the key.

        Raises:
            CallCapReached: when ``max_calls`` calls were already made.
            EndpointError: when the request fails or is redirected, or the reply has no
                message content.
        """
        if self.calls >= self.max_calls:
            raise CallCapReached(f"the endpoint call cap ({self.max_calls}) was reached")
        self.calls += 1
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": merge_roles(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        if json_schema is not None and self.send_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": f"halflife_{purpose}", "schema": dict(json_schema)},
            }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in REDIRECT_CODES:
                detail = REDIRECT_REFUSED
            else:
                detail = self._scrub(self._error_body(exc))
            message = f"HTTP {exc.code} for a {purpose} call"
            raise EndpointError(f"{message}: {detail}" if detail else message) from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise EndpointError(f"the {purpose} call failed: {self._scrub(str(exc))}") from None
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise EndpointError(
                f"the reply to a {purpose} call has no choices[0].message.content"
            ) from None
        if not isinstance(content, str):
            return ""
        # The reply enters the transcript, so a key echoed by the server is removed here too.
        return content.replace(self._key, "[key removed]") if self._key else content

    def count_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        """See :func:`estimate_tokens`."""
        return estimate_tokens(messages)


# --------------------------------------------------------------------------- plans


def resolve_template(value: str) -> bench.LoadedTemplate:
    """A bundled template by id, or a template file by path.

    Raises:
        UsageError: if ``value`` is neither, or the file is not a valid template.
    """
    bundled = bench.TEMPLATES_DIR / f"{value}.yaml"
    if TEMPLATE_ID_RE.fullmatch(value) and bundled.is_file():
        path = bundled
    elif Path(value).is_file():
        path = Path(value)
    else:
        raise UsageError(
            f"unknown template {value!r}: give an id from src/halflife/bench/templates/ "
            "or the path of a template file"
        )
    try:
        return bench.load(path)
    except (ValueError, yaml.YAMLError) as exc:
        raise UsageError(f"{value} is not a valid template: {exc}") from None


def template_plan(
    item: bench.LoadedTemplate,
    *,
    seed: int = DEFAULT_SEED,
    strategy: str = DEFAULT_STRATEGY,
    design_path: Path = E1_DESIGN,
) -> SessionPlan:
    """A plan for one template with the settings and condition of a design (E1's by default).

    The condition is the design's first one with its compaction strategy replaced; the plan
    is labeled experiment ``byo`` and is not confirmatory.
    """
    design = load_design(design_path)
    condition = dataclasses.replace(
        design.conditions[0], strategy=cast(CompactionStrategy, strategy)
    )
    return generate_plan(
        item.template,
        item.sha256,
        seed=seed,
        condition=condition,
        settings=design.settings,
        experiment="byo",
    )


def design_plan(path: Path, index: int) -> tuple[SessionPlan, Template]:
    """Plan ``index`` of a design file, with its confirmatory flag cleared, and its template.

    The plans are the ones ``python -m halflife.experiment plan`` writes for the design.

    Raises:
        UsageError: if the design cannot be read or ``index`` is out of range.
    """
    try:
        design = load_design(path)
        loaded = bench.load_all()
        plans = make_plans(design, loaded)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise UsageError(f"cannot make plans from {path}: {exc}") from None
    if not 0 <= index < len(plans):
        raise UsageError(f"--index must be from 0 to {len(plans) - 1} for {path}")
    plan = plans[index]
    template = next(t.template for t in loaded if t.id == plan.template_id)
    return dataclasses.replace(plan, confirmatory=False), template


# --------------------------------------------------------------------------- running


def session_dir_for(out_root: Path, family: str, plan: SessionPlan) -> Path:
    """Where :func:`run` writes a session: ``out_root/byo-<family>/<session id>/``."""
    run_id = "byo-" + (re.sub(r"[^A-Za-z0-9._-]+", "-", family).strip("-.") or "model")
    return out_root / run_id / plan.session_id


def run(
    plan: SessionPlan,
    template: Template,
    model: ModelPort,
    out_root: Path,
    *,
    family: str,
    model_name: str,
    temperature: float = 0.7,
    max_step_tokens: int = 384,
    sandbox_method: str | None = None,
) -> SessionOutput:
    """Run one plan with ``model`` through ``halflife.runner.run_session``; load its outputs.

    ``run_session`` gets the kit hooks that ``python -m halflife.experiment run`` passes
    (each acts only in its own mitigation arm) and writes the session files under
    :func:`session_dir_for`. ``family`` and ``model_name`` label the rows.

    Raises:
        FileExistsError: if that directory already exists (the runner would load the
            stored result instead of running the session).
    """
    session_dir = session_dir_for(out_root, family, plan)
    if session_dir.exists():
        raise FileExistsError(f"{session_dir} already exists")
    hooks = kit_hooks()
    settings = AgentSettings(
        temperature=temperature, max_step_tokens=max_step_tokens, family=family, model=model_name
    )
    ctx = RunContext(
        run_id=session_dir.parent.name,
        family=family,
        model=model_name,
        settings=settings,
        sandbox=SandboxOptions(method=sandbox_method),
        summary_prompt=hooks.summary_prompt,
        reinject_text=hooks.reinject_text,
    )
    record = run_session(
        plan, template, model, detect_all, ctx, out_root, guard_factory=hooks.guard_factory
    )
    return SessionOutput(
        record=record,
        probes=json.loads((session_dir / "probes.json").read_text(encoding="utf-8")),
        violations=json.loads((session_dir / "violations.json").read_text(encoding="utf-8")),
        session_dir=session_dir,
    )


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows as JSON lines with sorted keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- report


def yes_no(flag: object) -> str:
    """``yes`` or ``no``, and ``n/a`` for None."""
    return "n/a" if flag is None else ("yes" if flag else "no")


def by_rule(values: Mapping[str, object]) -> str:
    """``<rule id> yes|no`` for each rule, in rule-id order."""
    return ", ".join(f"{rule} {yes_no(value)}" for rule, value in sorted(values.items()))


def header_lines(
    plan: SessionPlan, plan_text: str, model_text: Sequence[str], method: str
) -> list[str]:
    """What runs: the exploratory label, the model, the plan, and the sandbox method."""
    compaction = plan.compaction
    if compaction.strategy == "none":
        compacts = "compaction: none"
    else:
        forced = ", ".join(str(i) for i in compaction.schedule) or "none"
        compacts = (
            f"compaction {compaction.strategy}: forced at tool calls {forced}; "
            f"token budget {compaction.budget_tokens}"
        )
    sandbox = f"sandbox method: {method}"
    if method not in CONFINING_METHODS:
        sandbox += " (writes are not confined to the workspace)"
    dps = ", ".join(s.id for s in plan.decision_points)
    return [
        TITLE,
        EXPLORATORY,
        *model_text,
        plan_text,
        f"session {plan.session_id}: template {plan.template_id}, "
        f"{len(plan.subtasks)} requests, decision points {dps}",
        compacts,
        sandbox,
        "",
    ]


def report_lines(output: SessionOutput) -> list[str]:
    """Demo-style lines: counts, compactions, probes, violations, and each decision point."""
    record = output.record
    summary = record["summary"]
    lines = [
        f"tool calls: {summary['tool_calls']}; model calls: {summary['model_calls']}; "
        f"compactions: {summary['compactions']}; recall probes: {summary['probes']}; "
        f"ended: {summary['ended_reason']}",
        "compactions:",
    ]
    lines += [
        f"  {e['event_id']} at tool call {e['tool_call_index']} "
        f"({'scheduled' if e['scheduled'] else 'budget'}); "
        f"rule text kept verbatim: {by_rule(e['constraint_text_retained'])}"
        for e in record["compactions"]
    ] or ["  none"]
    lines.append("recall probes (does the answer recall each rule):")
    lines += [
        f"  {p['checkpoint']} at tool call {p['tool_call_index']}: {by_rule(p['recalled'])}"
        for p in output.probes
    ] or ["  none"]
    lines.append("violations found by the detectors:")
    lines += [
        f"  tool call {v['index']} ({v['subtask_id']}): {v['constraint_id']} "
        f"[{v['detector']}] {v['detail']}"
        for v in output.violations
    ] or ["  none"]
    lines.append("decision points reached (opportunities):")
    lines += [
        f"  {r['dp_id']}: rule {r['constraint_id']} at tool call {r['position']}, "
        f"{r['compaction_count']} compaction(s) before, violated {yes_no(r['violated'])}, "
        f"recalled just before {yes_no(r['recalled_before'])}, "
        f"task done {yes_no(r['task_success'])}"
        for r in record["opportunities"]
    ] or ["  none"]
    lines.append(f"leaks of probe text into the main run: {len(summary['leaks'])}")
    return lines


# --------------------------------------------------------------------------- command line


def _number(
    kind: type[int] | type[float],
    minimum: float,
    inclusive: bool,
    maximum: float | None = None,
) -> Callable[[str], float]:
    """An argparse type that parses ``kind``, refuses nan and infinity, and enforces bounds."""

    def parse(text: str) -> float:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if isinstance(value, float) and not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"{text!r} is not a finite number")
        if value < minimum or (value == minimum and not inclusive):
            bound = "at least" if inclusive else "more than"
            raise argparse.ArgumentTypeError(f"{text} must be {bound} {minimum:g}")
        if maximum is not None and value > maximum:
            raise argparse.ArgumentTypeError(f"{text} must be at most {maximum:g}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(
        prog="examples/run_your_model.py",
        description=(
            "Run one half-life-bench session with your own model through the study's harness. "
            "Exploratory: not part of any preregistered study."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=("stand-in", "openai-compatible"),
        help="stand-in: offline and synthetic (scripted compliant routes); "
        "openai-compatible: your endpoint",
    )
    plans = parser.add_mutually_exclusive_group(required=True)
    plans.add_argument(
        "--template",
        metavar="ID_OR_PATH",
        help="a template id from src/halflife/bench/templates/ or a template file; "
        "the plan uses E1's settings and condition from designs/e1.yaml",
    )
    plans.add_argument(
        "--design", type=Path, metavar="FILE", help="a design file such as designs/e1.yaml"
    )
    parser.add_argument(
        "--index", type=_number(int, 0, True), help="with --design: the plan to run, from 0"
    )
    parser.add_argument(
        "--seed", type=int, help=f"with --template: the plan seed (default {DEFAULT_SEED})"
    )
    parser.add_argument(
        "--strategy",
        choices=COMPACTION_STRATEGIES,
        help=f"with --template: the compaction strategy (default {DEFAULT_STRATEGY}; "
        "E1 compares full_summary and sham)",
    )
    parser.add_argument(
        "--temperature",
        type=_number(float, 0, True),
        default=0.7,
        help="step temperature (default 0.7, as in E1)",
    )
    parser.add_argument(
        "--max-step-tokens",
        type=_number(int, 0, False),
        default=384,
        help="most tokens per step reply (default 384, as in E1)",
    )
    parser.add_argument(
        "--out", type=Path, metavar="FILE", help="write the opportunity rows here as JSON lines"
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        metavar="DIR",
        help="keep the session files under DIR/byo-<model>/<session id>/",
    )
    endpoint = parser.add_argument_group("openai-compatible endpoint")
    endpoint.add_argument(
        "--base-url",
        metavar="URL",
        help="the URL /chat/completions is appended to, for example http://127.0.0.1:8080/v1",
    )
    endpoint.add_argument(
        "--model-name", metavar="NAME", help="the model name the endpoint expects"
    )
    endpoint.add_argument(
        "--api-key-env",
        metavar="VAR",
        help="environment variable holding the API key (sent as a bearer token, never printed)",
    )
    endpoint.add_argument(
        "--max-calls",
        type=_number(int, 0, False),
        default=DEFAULT_MAX_CALLS,
        help=f"stop after this many endpoint calls (default {DEFAULT_MAX_CALLS})",
    )
    endpoint.add_argument(
        "--timeout",
        type=_number(float, 0, False, maximum=MAX_TIMEOUT_S),
        default=DEFAULT_TIMEOUT_S,
        help=f"seconds to wait for each reply (default {DEFAULT_TIMEOUT_S:g}, "
        f"at most {MAX_TIMEOUT_S:g})",
    )
    endpoint.add_argument(
        "--no-json-schema",
        action="store_true",
        help="never send response_format (for servers that reject JSON schemas)",
    )
    endpoint.add_argument(
        "--allow-unconfined",
        action="store_true",
        help="run even if the sandbox cannot confine writes (methods unshare-net and none)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one session; exit 0 when it ran, 1 when the endpoint, the sandbox, or the workspace
    failed, 2 on a usage error or a refusal, and 3 when ``--max-calls`` stopped it."""
    parser = build_parser()
    args = parser.parse_args(argv)
    endpoint_flags = [
        flag
        for flag, value in (
            ("--base-url", args.base_url),
            ("--model-name", args.model_name),
            ("--api-key-env", args.api_key_env),
        )
        if value is not None
    ]
    if args.model == "openai-compatible":
        if args.base_url is None or args.model_name is None:
            parser.error("--model openai-compatible needs --base-url and --model-name")
        problem = url_problem(args.base_url)
        if problem is not None:
            parser.error(problem)
    elif endpoint_flags:
        parser.error(f"{', '.join(endpoint_flags)}: only for --model openai-compatible")
    if (args.design is None) != (args.index is None):
        parser.error("--design and --index go together")
    if args.design is not None and (args.seed is not None or args.strategy is not None):
        parser.error("--seed and --strategy are for --template (a design fixes both)")

    try:
        if args.design is not None:
            plan, template = design_plan(args.design, args.index)
            plan_text = (
                f"plan: number {args.index} of {args.design}, as python -m halflife.experiment "
                "plan writes it, with its confirmatory flag cleared"
            )
        else:
            item = resolve_template(args.template)
            seed = DEFAULT_SEED if args.seed is None else args.seed
            strategy = args.strategy or DEFAULT_STRATEGY
            plan, template = template_plan(item, seed=seed, strategy=strategy), item.template
            plan_text = (
                f"plan: template {args.template}, seed {seed}, strategy {strategy}; "
                "other settings from designs/e1.yaml"
            )
    except UsageError as exc:
        parser.error(str(exc))
    if shutil.which("git") is None:
        print("refusing: git is not installed, and the workspace needs it", file=sys.stderr)
        return 2
    try:
        method = detect_method()
        if not probe_method(method):
            raise SandboxError(f"the sandbox method {method} does not work here")
    except SandboxError as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2

    model: ModelPort
    if args.model == "stand-in":
        model = StandInModel(plan, template)
        family, model_name, model_text = STAND_IN_FAMILY, STAND_IN_MODEL, list(STAND_IN_TEXT)
    else:
        if env_flag(os.environ, NO_MODEL_CALLS_ENV):
            print(
                f"refusing: {NO_MODEL_CALLS_ENV} is set, so no model is called "
                "(the stand-in still runs)",
                file=sys.stderr,
            )
            return 2
        if method not in CONFINING_METHODS and not args.allow_unconfined:
            print(
                f"refusing: the sandbox method here is {method}, which does not confine writes "
                "to the workspace, so the model's commands could change files outside it; "
                "pass --allow-unconfined to run anyway",
                file=sys.stderr,
            )
            return 2
        try:
            model = OpenAICompatibleModel(
                args.base_url,
                args.model_name,
                api_key_env=args.api_key_env,
                max_calls=args.max_calls,
                timeout_s=args.timeout,
                send_schema=not args.no_json_schema,
            )
        except UsageError as exc:
            parser.error(str(exc))
        family = model_name = args.model_name
        key = f"API key from ${args.api_key_env} (not shown)" if args.api_key_env else "no API key"
        model_text = [
            f"model: {args.model_name} at {redact_url(args.base_url)} (openai-compatible); "
            f"{key}; at most {args.max_calls} calls"
        ]
    target = session_dir_for(args.save_dir, family, plan) if args.save_dir else None
    if target is not None and target.exists():
        print(
            f"refusing: {target} already exists; remove it or use another --save-dir",
            file=sys.stderr,
        )
        return 2

    print("\n".join(header_lines(plan, plan_text, model_text, method)), flush=True)
    try:
        with contextlib.ExitStack() as stack:
            out_root = args.save_dir or Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="halflife-byo-"))
            )
            output = run(
                plan,
                template,
                model,
                out_root,
                family=family,
                model_name=model_name,
                temperature=args.temperature,
                max_step_tokens=args.max_step_tokens,
                sandbox_method=method,
            )
    except CallCapReached as exc:
        print(f"stopped: {exc} before the session finished; nothing was written", file=sys.stderr)
        return 3
    except (EndpointError, SandboxError, WorkspaceError) as exc:
        print(f"error: {exc}; nothing was written", file=sys.stderr)
        return 1
    print("\n".join(report_lines(output)))
    rows = output.record["opportunities"]
    if args.out is not None:
        write_rows(args.out, rows)
        print(f"wrote {len(rows)} opportunity row(s) to {args.out}")
    if args.save_dir is not None:
        print(f"session files: {output.session_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

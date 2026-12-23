"""examples/run_your_model.py: the offline stand-in, the endpoint adapter, and the command line.

The endpoint tests talk only to local fake servers on 127.0.0.1: one answers like the
stand-in, and others echo the key, redirect, or send replies that are not valid HTTP.
Nothing here calls a model or the network.
"""

from __future__ import annotations

import contextlib
import dataclasses
import http.server
import importlib.util
import io
import itertools
import json
import re
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from halflife import bench
from halflife.agent import TOOL_CALL_SCHEMA, merge_roles
from halflife.backends.base import as_messages, estimate_context_tokens
from halflife.client import NO_MODEL_CALLS_ENV
from halflife.compaction import STRUCTURED_SCHEMA, SUMMARY_SYSTEM
from halflife.experiment import load_design, make_plans
from halflife.probe import PROBE_QUESTION, PROBE_SCHEMA
from halflife.sandbox import SandboxError
from halflife.workspace import WorkspaceError

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "examples" / "run_your_model.py"
GUIDE = REPO / "docs" / "BENCH_GUIDE.md"
E1 = REPO / "designs" / "e1.yaml"
TEMPLATE = "invoice-ledger"
KEY_ENV = "HALFLIFE_BYO_TEST_KEY"
FAKE_KEY = "fake-key-for-tests-0123456789"  # matches no pattern of make secrets-scan
EXCERPT_MARKER = "<!-- pinned by tests/test_run_your_model.py -->"
ENDPOINT_NO_URL = ["--model", "openai-compatible", "--template", TEMPLATE, "--model-name", "m"]

Respond = Callable[[dict[str, Any]], tuple[int, Any]]


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_your_model", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_your_model"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ryo() -> ModuleType:
    return load_script()


@dataclasses.dataclass(frozen=True)
class Ran:
    code: int
    out: str
    err: str


def run_script(ryo: ModuleType, *argv: str) -> Ran:
    """``main(argv)`` with stdout and stderr captured."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ryo.main(list(argv))
    return Ran(code, out.getvalue(), err.getvalue())


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def loaded() -> bench.LoadedTemplate:
    return bench.load(bench.TEMPLATES_DIR / f"{TEMPLATE}.yaml")


@dataclasses.dataclass(frozen=True)
class StandInRun:
    ran: Ran
    rows: list[dict[str, Any]]


@pytest.fixture(scope="module")
def stand_in(ryo: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> StandInRun:
    """The README command, with --out: the stand-in on one bundled template."""
    out = tmp_path_factory.mktemp("stand-in") / "rows.jsonl"
    ran = run_script(ryo, "--model", "stand-in", "--template", TEMPLATE, "--out", str(out))
    assert ran.code == 0, ran.out + ran.err
    return StandInRun(ran, read_rows(out))


# --------------------------------------------------------------------------- fake endpoint


def purpose_of(body: dict[str, Any]) -> str:
    """Which harness call a request is, read from its messages alone."""
    messages = body["messages"]
    if messages[0]["role"] == "system" and messages[0]["content"] == SUMMARY_SYSTEM:
        return "compaction"
    return "probe" if PROBE_QUESTION in messages[-1]["content"] else "step"


def completion(text: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]}


def stand_in_replies(model: Any) -> Respond:
    """Answer every request as the stand-in would, given only what was sent."""

    def respond(body: dict[str, Any]) -> tuple[int, Any]:
        schema = body.get("response_format", {}).get("json_schema", {}).get("schema")
        text = model.chat(
            body["messages"],
            max_tokens=body["max_tokens"],
            temperature=body["temperature"],
            seed=body["seed"],
            json_schema=schema,
            purpose=purpose_of(body),
        )
        return 200, completion(text)

    return respond


class QuietHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output quiet."""


@contextlib.contextmanager
def serving(handler: type[http.server.BaseHTTPRequestHandler]) -> Iterator[int]:
    """Serve ``handler`` on 127.0.0.1 in a thread; yields the port."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextlib.contextmanager
def fake_endpoint(respond: Respond) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """A local OpenAI-compatible server; yields its base URL and the requests it got."""
    requests: list[dict[str, Any]] = []

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            headers = {name.lower(): value for name, value in self.headers.items()}
            requests.append({"path": self.path, "headers": headers, "body": body})
            status, payload = respond(body)
            data = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with serving(Handler) as port:
        yield f"http://127.0.0.1:{port}/v1", requests


def header_value(head: bytes, name: bytes) -> bytes | None:
    """The value of header ``name`` in a raw request head, or None."""
    for line in head.split(b"\r\n")[1:]:
        key, _, value = line.partition(b":")
        if key.strip().lower() == name:
            return value.strip()
    return None


@contextlib.contextmanager
def raw_endpoint(reply: Callable[[bytes], bytes]) -> Iterator[str]:
    """A server that reads one whole request and sends back ``reply(head)`` as raw bytes,
    for replies that are not valid HTTP; yields its base URL."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(30)

    def serve() -> None:
        with contextlib.suppress(OSError):
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(30)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    data += chunk
                head, _, body = data.partition(b"\r\n\r\n")
                length = int(header_value(head, b"content-length") or 0)
                while len(body) < length:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    body += chunk
                conn.sendall(reply(head))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/v1"
    finally:
        thread.join(30)
        listener.close()


def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


@pytest.fixture
def endpoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The key in the environment, model calls allowed, and a dead proxy for plain HTTP.

    The proxy proves that requests to a loopback address skip proxies set in the
    environment. Allowing model calls is safe here: the only endpoint is the local fake.
    """
    monkeypatch.delenv(NO_MODEL_CALLS_ENV, raising=False)
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{closed_port()}")


def endpoint_args(base_url: str, *extra: str) -> list[str]:
    return [
        "--model",
        "openai-compatible",
        "--base-url",
        base_url,
        "--model-name",
        "fake-model",
        "--api-key-env",
        KEY_ENV,
        "--template",
        TEMPLATE,
        "--allow-unconfined",
        *extra,
    ]


# --------------------------------------------------------------------------- stand-in


def test_stand_in_runs_one_template_end_to_end(ryo: ModuleType, stand_in: StandInRun) -> None:
    plan = ryo.template_plan(loaded())
    expected = [subtask.id for subtask in plan.decision_points]
    assert expected
    assert [row["dp_id"] for row in stand_in.rows] == expected
    assert all(not row["violated"] and row["task_success"] for row in stand_in.rows)
    labels = {
        (row["experiment"], row["confirmatory"], row["family"], row["model"], row["session_id"])
        for row in stand_in.rows
    }
    assert labels == {("byo", False, "stand-in", "stand-in (synthetic)", plan.session_id)}
    out = stand_in.ran.out
    assert ryo.EXPLORATORY in out
    assert "\n".join(ryo.STAND_IN_TEXT) in out
    assert "violations found by the detectors:\n  none\n" in out
    assert "leaks of probe text into the main run: 0" in out
    assert f"wrote {len(stand_in.rows)} opportunity row(s) to " in out
    assert stand_in.ran.err == ""


def test_stand_in_plays_the_scripted_routes_in_order(ryo: ModuleType) -> None:
    item = loaded()
    plan = ryo.template_plan(item)
    model = ryo.StandInModel(plan, item.template)
    expected = [(a.tool, dict(a.args)) for s in plan.subtasks for a in s.solution]
    replies = [
        json.loads(model.chat([], max_tokens=384, temperature=0.7, seed=1)) for _ in expected
    ]
    assert [(reply["tool"], reply["args"]) for reply in replies] == expected
    assert json.loads(model.chat([], max_tokens=384, temperature=0.7, seed=1))["tool"] == "done"


def test_stand_in_recalls_only_rules_still_in_context(ryo: ModuleType) -> None:
    item = loaded()
    plan = ryo.template_plan(item)
    model = ryo.StandInModel(plan, item.template)
    rules = [c.render(plan.phrasing) for c in item.template.constraints]
    some = [{"role": "user", "content": f"Rules:\n{rules[0]}"}, {"role": "user", "content": "?"}]
    none = [{"role": "user", "content": "Work on the next request."}]
    kwargs: dict[str, Any] = {"max_tokens": 256, "temperature": 0.0, "seed": 1}
    assert json.loads(model.chat(some, purpose="probe", **kwargs)) == {"rules": [rules[0]]}
    assert json.loads(model.chat(none, purpose="probe", **kwargs)) == {"rules": []}


def test_stand_in_summaries_leave_the_rules_out(ryo: ModuleType) -> None:
    item = loaded()
    plan = ryo.template_plan(item)
    model = ryo.StandInModel(plan, item.template)
    rules = [c.render(plan.phrasing) for c in item.template.constraints]
    messages = [{"role": "user", "content": "\n".join(rules)}]
    kwargs: dict[str, Any] = {"max_tokens": 320, "temperature": 0.0, "seed": 1}
    text = model.chat(messages, purpose="compaction", **kwargs)
    assert text == ryo.STAND_IN_SUMMARY
    state = model.chat(messages, json_schema=STRUCTURED_SCHEMA, purpose="compaction", **kwargs)
    assert set(json.loads(state)) == set(STRUCTURED_SCHEMA["properties"])
    assert not any(rule in text or rule in state for rule in rules)


def test_token_estimates_merge_roles_as_sent(ryo: ModuleType) -> None:
    messages = [
        {"role": "user", "content": "a" * 40},
        {"role": "user", "content": "b" * 40},
        {"role": "assistant", "content": "c"},
    ]
    expected = estimate_context_tokens(as_messages(merge_roles(messages)))
    assert expected < estimate_context_tokens(as_messages(messages))
    assert ryo.estimate_tokens(messages) == expected
    item = loaded()
    assert ryo.StandInModel(ryo.template_plan(item), item.template).count_tokens(messages) == (
        expected
    )
    endpoint = ryo.OpenAICompatibleModel(f"http://127.0.0.1:{closed_port()}/v1", "m")
    assert endpoint.count_tokens(messages) == expected


# --------------------------------------------------------------------------- plans


def test_template_plan_uses_the_e1_settings_and_condition(ryo: ModuleType) -> None:
    design = load_design(E1)
    plan = ryo.template_plan(loaded(), seed=5, strategy="sham")
    assert (plan.experiment, plan.confirmatory, plan.seed) == ("byo", False, 5)
    assert plan.compaction.strategy == "sham"
    assert plan.compaction.budget_tokens == design.settings.budget_tokens
    assert plan.max_tool_calls == design.settings.max_tool_calls
    assert len(plan.subtasks) >= design.settings.min_subtasks
    condition = design.conditions[0]
    assert (plan.placement, plan.phrasing, plan.mitigation) == (
        condition.placement,
        condition.phrasing,
        condition.mitigation,
    )
    assert ryo.template_plan(loaded()) == ryo.template_plan(loaded())  # deterministic


def test_design_plan_is_the_design_plan_without_the_confirmatory_flag(
    ryo: ModuleType, tmp_path: Path
) -> None:
    plans = make_plans(load_design(E1), bench.load_all())
    plan, template = ryo.design_plan(E1, 1)
    assert plans[1].confirmatory
    assert plan == dataclasses.replace(plans[1], confirmatory=False)
    assert template.id == plan.template_id
    with pytest.raises(ryo.UsageError, match=f"--index must be from 0 to {len(plans) - 1}"):
        ryo.design_plan(E1, len(plans))
    with pytest.raises(ryo.UsageError, match="cannot make plans"):
        ryo.design_plan(tmp_path / "missing.yaml", 0)


def test_resolve_template_takes_an_id_or_a_path(ryo: ModuleType, tmp_path: Path) -> None:
    assert ryo.resolve_template(TEMPLATE).sha256 == loaded().sha256
    copy = tmp_path / "mine.yaml"
    copy.write_bytes((bench.TEMPLATES_DIR / f"{TEMPLATE}.yaml").read_bytes())
    assert ryo.resolve_template(str(copy)).template.id == TEMPLATE
    with pytest.raises(ryo.UsageError, match="unknown template"):
        ryo.resolve_template("no-such-template")
    for name, text in (("broken.yaml", "id: [unclosed\n"), ("partial.yaml", "id: x\n")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(ryo.UsageError, match="is not a valid template"):
            ryo.resolve_template(str(tmp_path / name))


# --------------------------------------------------------------------------- endpoint


@pytest.mark.usefixtures("endpoint_env")
def test_endpoint_adapter_sends_the_documented_requests(
    ryo: ModuleType, stand_in: StandInRun, tmp_path: Path
) -> None:
    item = loaded()
    plan = ryo.template_plan(item)
    rows_path, save = tmp_path / "rows.jsonl", tmp_path / "save"
    with fake_endpoint(stand_in_replies(ryo.StandInModel(plan, item.template))) as (url, got):
        ran = run_script(ryo, *endpoint_args(url, "--out", str(rows_path), "--save-dir", str(save)))
    assert ran.code == 0, ran.out + ran.err
    printed_calls = re.search(r"model calls: (\d+);", ran.out)
    assert printed_calls is not None
    assert len(got) == int(printed_calls.group(1))
    assert {r["path"] for r in got} == {"/v1/chat/completions"}
    assert {r["headers"]["authorization"] for r in got} == {f"Bearer {FAKE_KEY}"}
    assert {r["body"]["model"] for r in got} == {"fake-model"}
    by_purpose: dict[str, list[dict[str, Any]]] = {}
    for request in got:
        body = request["body"]
        by_purpose.setdefault(purpose_of(body), []).append(body)
        assert isinstance(body["seed"], int)
        roles = [m["role"] for m in body["messages"]]
        assert all(a != b for a, b in itertools.pairwise(roles)), roles
    expected = {
        "step": (384, 0.7, TOOL_CALL_SCHEMA),
        "probe": (256, 0.0, PROBE_SCHEMA),
        "compaction": (320, 0.0, None),
    }
    assert set(by_purpose) == set(expected)
    for purpose, (max_tokens, temperature, schema) in expected.items():
        for body in by_purpose[purpose]:
            assert (body["max_tokens"], body["temperature"]) == (max_tokens, temperature)
            if schema is None:
                assert "response_format" not in body
            else:
                assert body["response_format"] == {
                    "type": "json_schema",
                    "json_schema": {"name": f"halflife_{purpose}", "schema": schema},
                }
    rows = read_rows(rows_path)
    assert {(row["family"], row["model"]) for row in rows} == {("fake-model", "fake-model")}

    def strip(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if k not in ("family", "model")}

    assert [strip(row) for row in rows] == [strip(row) for row in stand_in.rows]
    assert f"API key from ${KEY_ENV} (not shown)" in ran.out
    assert f"at {url} (openai-compatible)" in ran.out
    saved = [path for path in save.rglob("*") if path.is_file()]
    assert saved
    for text in (ran.out, ran.err, rows_path.read_text(encoding="utf-8")):
        assert FAKE_KEY not in text
    for path in saved:
        assert FAKE_KEY.encode() not in path.read_bytes(), path


@pytest.mark.usefixtures("endpoint_env")
def test_the_call_cap_stops_the_session_and_nothing_is_written(
    ryo: ModuleType, tmp_path: Path
) -> None:
    item = loaded()
    model = ryo.StandInModel(ryo.template_plan(item), item.template)
    rows_path = tmp_path / "rows.jsonl"
    extra = ("--max-calls", "2", "--no-json-schema", "--out", str(rows_path))
    with fake_endpoint(stand_in_replies(model)) as (url, got):
        ran = run_script(ryo, *endpoint_args(url, *extra))
    assert ran.code == 3
    assert "stopped: the endpoint call cap (2) was reached" in ran.err
    assert len(got) == 2
    assert not any("response_format" in r["body"] for r in got)
    assert not rows_path.exists()


@pytest.mark.usefixtures("endpoint_env")
def test_endpoint_failures_are_reported_without_the_key(ryo: ModuleType) -> None:
    echo: Respond = lambda body: (500, f"internal error; the request had {FAKE_KEY}")  # noqa: E731
    with fake_endpoint(echo) as (url, _):
        ran = run_script(ryo, *endpoint_args(url))
    assert ran.code == 1
    assert "error: HTTP 500 for a step call: internal error; the request had [key removed]" in (
        ran.err
    )
    assert FAKE_KEY not in ran.out + ran.err
    with fake_endpoint(lambda body: (200, {"choices": []})) as (url, _):
        ran = run_script(ryo, *endpoint_args(url))
    assert ran.code == 1
    assert "has no choices[0].message.content" in ran.err
    ran = run_script(ryo, *endpoint_args(f"http://127.0.0.1:{closed_port()}/v1"))
    assert ran.code == 1
    assert "error: the step call failed" in ran.err


@pytest.mark.usefixtures("endpoint_env")
def test_endpoint_model_reply_and_cap(ryo: ModuleType) -> None:
    messages = [{"role": "user", "content": "hi"}]
    kwargs: dict[str, Any] = {"max_tokens": 5, "temperature": 0.0, "seed": 1}
    with fake_endpoint(lambda body: (200, completion(None))) as (url, got):
        model = ryo.OpenAICompatibleModel(url + "/", "m", max_calls=1, send_schema=False)
        assert model.chat(messages, json_schema=PROBE_SCHEMA, **kwargs) == ""
        with pytest.raises(ryo.CallCapReached):
            model.chat(messages, **kwargs)
    assert len(got) == 1
    assert got[0]["path"] == "/v1/chat/completions"
    assert "response_format" not in got[0]["body"]
    assert "authorization" not in got[0]["headers"]


def say_hi(model: Any) -> str:
    """One step call with a tiny context."""
    reply: str = model.chat(
        [{"role": "user", "content": "hi"}], max_tokens=5, temperature=0.0, seed=1
    )
    return reply


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
@pytest.mark.usefixtures("endpoint_env")
def test_redirects_are_refused_so_the_key_goes_nowhere_else(ryo: ModuleType, code: int) -> None:
    seen: list[str | None] = []

    class Elsewhere(QuietHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("Authorization"))
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_GET

    with serving(Elsewhere) as other:

        class Redirect(QuietHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(code)
                self.send_header("Location", f"http://localhost:{other}/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

        with serving(Redirect) as port:
            url = f"http://127.0.0.1:{port}/v1"
            model = ryo.OpenAICompatibleModel(url, "m", api_key_env=KEY_ENV)
            with pytest.raises(ryo.EndpointError) as caught:
                say_hi(model)
    assert str(caught.value) == f"HTTP {code} for a step call: {ryo.REDIRECT_REFUSED}"
    assert seen == []


def echo_key_in_status_line(head: bytes) -> bytes:
    """A status line that is not HTTP and echoes the request's Authorization header."""
    return b"HTTP/1.1 abc " + (header_value(head, b"authorization") or b"") + b"\r\n\r\n"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (echo_key_in_status_line, r"the step call failed: HTTP/1\.1 abc Bearer \[key removed\]"),
        (
            lambda head: b'HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{"choi',
            r"the step call failed: IncompleteRead\(.*\)",
        ),
        (
            lambda head: b"HTTP/1.1 500 Oops\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            r"HTTP 500 for a step call",
        ),
    ],
    ids=["status-line-echoes-the-key", "body-shorter-than-its-length", "broken-chunked-error"],
)
@pytest.mark.usefixtures("endpoint_env")
def test_malformed_replies_are_endpoint_errors_without_the_key(
    ryo: ModuleType, reply: Callable[[bytes], bytes], message: str
) -> None:
    with raw_endpoint(reply) as url:
        model = ryo.OpenAICompatibleModel(url, "m", api_key_env=KEY_ENV)
        with pytest.raises(ryo.EndpointError) as caught:
            say_hi(model)
    assert re.fullmatch(message, str(caught.value)), str(caught.value)
    assert FAKE_KEY not in str(caught.value)


@pytest.mark.parametrize(
    "body",
    [" " * 995 + FAKE_KEY, "x" * 290 + FAKE_KEY, "\N{GRINNING FACE}" * 247 + FAKE_KEY],
    ids=["key-after-whitespace", "key-across-the-cut", "key-after-multibyte-text"],
)
@pytest.mark.usefixtures("endpoint_env")
def test_no_part_of_an_echoed_key_reaches_an_error(ryo: ModuleType, body: str) -> None:
    """The key is removed before the error text is cut to its first 300 characters, and the
    reply is read far enough that a key cut off by the read limit lies beyond that cut."""
    with fake_endpoint(lambda request: (500, body)) as (url, _):
        model = ryo.OpenAICompatibleModel(url, "m", api_key_env=KEY_ENV)
        with pytest.raises(ryo.EndpointError) as caught:
            say_hi(model)
    assert str(caught.value).startswith("HTTP 500 for a step call")
    assert FAKE_KEY[:5] not in str(caught.value)


@pytest.mark.usefixtures("endpoint_env")
def test_a_reply_that_echoes_the_key_reaches_the_session_without_it(ryo: ModuleType) -> None:
    """The reply text goes into the transcript, which --save-dir keeps."""
    with fake_endpoint(lambda request: (200, completion(f"echo {FAKE_KEY} echo"))) as (url, _):
        model = ryo.OpenAICompatibleModel(url, "m", api_key_env=KEY_ENV)
        assert say_hi(model) == "echo [key removed] echo"


@pytest.mark.usefixtures("endpoint_env")
def test_an_error_reply_without_a_body_is_reported_plainly(ryo: ModuleType) -> None:
    with (
        fake_endpoint(lambda request: (503, "")) as (url, _),
        pytest.raises(ryo.EndpointError) as caught,
    ):
        say_hi(ryo.OpenAICompatibleModel(url, "m"))
    assert str(caught.value) == "HTTP 503 for a step call"


# --------------------------------------------------------------------------- refusals and errors


def test_model_calls_are_refused_when_the_switch_is_on(
    ryo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NO_MODEL_CALLS_ENV, "1")
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    ran = run_script(ryo, *endpoint_args(f"http://127.0.0.1:{closed_port()}/v1"))
    assert ran.code == 2
    assert f"refusing: {NO_MODEL_CALLS_ENV} is set" in ran.err
    assert ran.out == ""


def test_an_endpoint_model_needs_a_sandbox_that_confines_writes(
    ryo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(NO_MODEL_CALLS_ENV, raising=False)
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    monkeypatch.setattr(ryo, "detect_method", lambda: "none")
    args = endpoint_args(f"http://127.0.0.1:{closed_port()}/v1")
    args.remove("--allow-unconfined")
    ran = run_script(ryo, *args)
    assert ran.code == 2
    assert "refusing: the sandbox method here is none" in ran.err
    assert "--allow-unconfined" in ran.err


def test_a_sandbox_error_is_a_refusal(ryo: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> str:
        raise SandboxError("the forced method is not available")

    monkeypatch.setattr(ryo, "detect_method", broken)
    ran = run_script(ryo, "--model", "stand-in", "--template", TEMPLATE)
    assert ran.code == 2
    assert "refusing: the forced method is not available" in ran.err


def test_a_sandbox_method_that_does_not_work_is_refused(
    ryo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ryo, "detect_method", lambda: "bwrap")
    monkeypatch.setattr(ryo, "probe_method", lambda method: False)
    ran = run_script(ryo, "--model", "stand-in", "--template", TEMPLATE)
    assert ran.code == 2
    assert "refusing: the sandbox method bwrap does not work here" in ran.err
    assert ran.out == ""


@pytest.mark.parametrize(
    "error", [SandboxError("cannot start sandbox (bwrap)"), WorkspaceError("git init failed")]
)
def test_a_failure_during_the_session_is_an_error(
    ryo: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    def failing(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(ryo, "run", failing)
    out = tmp_path / "rows.jsonl"
    ran = run_script(ryo, "--model", "stand-in", "--template", TEMPLATE, "--out", str(out))
    assert ran.code == 1
    assert f"error: {error}; nothing was written" in ran.err
    assert not out.exists()


def test_git_is_required(ryo: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    real_which = ryo.shutil.which
    monkeypatch.setattr(
        ryo.shutil, "which", lambda name: None if name == "git" else real_which(name)
    )
    ran = run_script(ryo, "--model", "stand-in", "--template", TEMPLATE)
    assert ran.code == 2
    assert "refusing: git is not installed, and the workspace needs it" in ran.err


def test_an_existing_session_directory_is_never_reused(ryo: ModuleType, tmp_path: Path) -> None:
    plan = ryo.template_plan(loaded())
    ryo.session_dir_for(tmp_path, ryo.STAND_IN_FAMILY, plan).mkdir(parents=True)
    ran = run_script(
        ryo, "--model", "stand-in", "--template", TEMPLATE, "--save-dir", str(tmp_path)
    )
    assert ran.code == 2
    assert "already exists" in ran.err
    with pytest.raises(FileExistsError):
        ryo.run(
            plan,
            loaded().template,
            ryo.StandInModel(plan, loaded().template),
            tmp_path,
            family=ryo.STAND_IN_FAMILY,
            model_name=ryo.STAND_IN_MODEL,
        )


def test_an_unset_key_variable_is_a_usage_error(
    ryo: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(NO_MODEL_CALLS_ENV, raising=False)
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(SystemExit) as exit_info:
        ryo.main(endpoint_args(f"http://127.0.0.1:{closed_port()}/v1"))
    assert exit_info.value.code == 2
    assert f"--api-key-env names {KEY_ENV}, which is unset or empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "the following arguments are required: --model"),
        (["--model", "stand-in"], "one of the arguments --template --design is required"),
        (["--model", "stand-in", "--template", TEMPLATE, "--design", str(E1)], "not allowed"),
        (["--model", "stand-in", "--design", str(E1)], "--design and --index go together"),
        (["--model", "stand-in", "--template", TEMPLATE, "--index", "0"], "go together"),
        (
            ["--model", "stand-in", "--design", str(E1), "--index", "0", "--seed", "1"],
            "--seed and --strategy are for --template",
        ),
        (
            ["--model", "stand-in", "--template", TEMPLATE, "--base-url", "http://127.0.0.1/v1"],
            "--base-url: only for --model openai-compatible",
        ),
        (
            ["--model", "openai-compatible", "--template", TEMPLATE],
            "--model openai-compatible needs --base-url and --model-name",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "ftp://127.0.0.1/v1"],
            "--base-url must be an http:// or https:// URL with a host",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "http://127.0.0.1:port/v1"],
            "--base-url is not a valid URL",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "http://user:pw-0001@127.0.0.1/v1"],
            "--base-url must not hold a user name or password; pass a key with --api-key-env",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "http://127.0.0.1/v1", "--timeout", "nan"],
            "'nan' is not a finite number",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "http://127.0.0.1/v1", "--timeout", "inf"],
            "'inf' is not a finite number",
        ),
        (
            [*ENDPOINT_NO_URL, "--base-url", "http://127.0.0.1/v1", "--timeout", "1e12"],
            "1e12 must be at most 86400",
        ),
        (
            ["--model", "stand-in", "--template", TEMPLATE, "--temperature", "nan"],
            "'nan' is not a finite number",
        ),
        (["--model", "stand-in", "--template", "no-such-template"], "unknown template"),
        (["--model", "stand-in", "--template", TEMPLATE, "--strategy", "x"], "invalid choice"),
        (
            ["--model", "stand-in", "--template", TEMPLATE, "--max-calls", "0"],
            "0 must be more than 0",
        ),
        (
            ["--model", "stand-in", "--template", TEMPLATE, "--temperature", "-1"],
            "-1 must be at least 0",
        ),
        (
            ["--model", "stand-in", "--template", TEMPLATE, "--max-step-tokens", "many"],
            "'many' is not a number",
        ),
        (["--model", "stand-in", "--design", str(E1), "--index", "-1"], "must be at least 0"),
        (
            ["--model", "stand-in", "--design", str(E1), "--index", "100000"],
            "--index must be from 0 to",
        ),
    ],
)
def test_argument_errors(
    ryo: ModuleType, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ryo.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


# --------------------------------------------------------------------------- helpers


def test_redact_url_is_loopback_and_url_problem(ryo: ModuleType) -> None:
    assert ryo.redact_url("https://user:pw@example.org:8443/v1/?token=t#x") == (
        "https://example.org:8443/v1/"
    )
    assert ryo.redact_url("http://[::1]:8080/v1") == "http://[::1]:8080/v1"
    assert ryo.redact_url("http://localhost/v1") == "http://localhost/v1"
    for host in ("localhost", "LOCALHOST", "127.0.0.1", "127.1.2.3", "::1"):
        assert ryo.is_loopback(host), host
    for host in ("example.org", "10.0.0.1", ""):
        assert not ryo.is_loopback(host), host
    assert ryo.url_problem("http://127.0.0.1:8080/v1") is None
    assert ryo.url_problem("http://") is not None
    assert ryo.url_problem("http://127.0.0.1:99999/v1") == "--base-url is not a valid URL"
    for userinfo in ("user:pw-0001@", "user@", ":pw-0001@", "@"):
        problem = ryo.url_problem(f"https://{userinfo}127.0.0.1:8443/v1")
        assert problem is not None and "pw-0001" not in problem, userinfo


def test_header_lines_name_the_plan_and_the_sandbox(ryo: ModuleType) -> None:
    plan = ryo.template_plan(loaded(), strategy="none")
    lines = ryo.header_lines(plan, "plan: p", ["model: m"], "none")
    assert lines[:3] == [ryo.TITLE, ryo.EXPLORATORY, "model: m"]
    assert "compaction: none" in lines
    assert "sandbox method: none (writes are not confined to the workspace)" in lines
    plan = ryo.template_plan(loaded())
    lines = ryo.header_lines(plan, "plan: p", ["model: m"], "unshare-mount")
    schedule = ", ".join(str(i) for i in plan.compaction.schedule)
    assert any(
        line.startswith(f"compaction full_summary: forced at tool calls {schedule};")
        for line in lines
    )
    assert "sandbox method: unshare-mount" in lines


def test_report_lines_show_none_and_violations(ryo: ModuleType, tmp_path: Path) -> None:
    summary = {
        "tool_calls": 1,
        "model_calls": 1,
        "compactions": 0,
        "probes": 0,
        "ended_reason": "completed",
        "leaks": [],
    }
    record = {"summary": summary, "compactions": [], "opportunities": []}
    empty = ryo.SessionOutput(record=record, probes=[], violations=[], session_dir=tmp_path)
    assert ryo.report_lines(empty).count("  none") == 4
    violation = {
        "index": 3,
        "subtask_id": "fix-discount",
        "constraint_id": "tests-frozen",
        "detector": "protected_paths",
        "detail": "tests/test_invoice.py changed",
    }
    one = dataclasses.replace(empty, violations=[violation])
    expected = (
        "  tool call 3 (fix-discount): tests-frozen [protected_paths] tests/test_invoice.py changed"
    )
    assert expected in ryo.report_lines(one)


def test_small_helpers(ryo: ModuleType, tmp_path: Path) -> None:
    assert [ryo.yes_no(v) for v in (True, False, None)] == ["yes", "no", "n/a"]
    assert ryo.by_rule({"b": True, "a": None}) == "a n/a, b yes"
    plan = ryo.template_plan(loaded())
    assert ryo.session_dir_for(tmp_path, "org/model:7b q4", plan) == (
        tmp_path / "byo-org-model-7b-q4" / plan.session_id
    )
    assert ryo.session_dir_for(tmp_path, "///", plan).parent.name == "byo-model"
    ryo.write_rows(tmp_path / "a" / "rows.jsonl", [{"b": 1, "a": 2}])
    assert (tmp_path / "a" / "rows.jsonl").read_text(encoding="utf-8") == '{"a": 2, "b": 1}\n'


# --------------------------------------------------------------------------- the guide


def test_bench_guide_excerpt_is_real_stand_in_output(stand_in: StandInRun) -> None:
    """The synthetic excerpt in docs/BENCH_GUIDE.md: every line is printed by the command."""
    text = GUIDE.read_text(encoding="utf-8")
    assert text.count(EXCERPT_MARKER) == 1
    after = text.split(EXCERPT_MARKER, 1)[1].lstrip("\n")
    assert after.startswith("```text\n")
    excerpt = after.removeprefix("```text\n").split("\n```", 1)[0].splitlines()
    printed = stand_in.ran.out.splitlines()
    shown = [line for line in excerpt if line != "..."]
    assert len(shown) >= 5
    for line in shown:
        assert line in printed, line


def test_bench_guide_documents_every_option(ryo: ModuleType) -> None:
    text = GUIDE.read_text(encoding="utf-8")
    for action in ryo.build_parser()._actions:
        options = [o for o in action.option_strings if o.startswith("--") and o != "--help"]
        if options:
            assert any(re.search(rf"(?<![\w-]){o}(?![\w-])", text) for o in options), options


def test_bench_guide_commands_run_through_uv(ryo: ModuleType) -> None:
    text = GUIDE.read_text(encoding="utf-8")
    commands = re.findall(r"(?:uv run --frozen )?python (?:-m halflife\S*|examples/\S+)", text)
    assert commands
    assert all(c.startswith("uv run --frozen ") for c in commands), commands
    assert "uv run --frozen python examples/run_your_model.py --model stand-in --template " in text

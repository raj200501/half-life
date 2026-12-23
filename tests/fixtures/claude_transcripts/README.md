# Claude Code transcript fixture

`sample.jsonl` is a synthetic transcript authored for `tests/test_guard_replay.py`. It was
not captured from a real Claude Code session, and its first line says so in a `_comment`
field. It holds only the fields `examples/guard_replay.py` reads: `tool_use` blocks (`id`,
`name`, `input`) in each message's `content`, and each event's `cwd`. Claude Code's
transcript format is not documented beyond the file's path (`transcript_path` in the hooks
reference), so the replay skips and counts any line it cannot read.

The transcript has four tool calls: a Read of `tests/test_api.py`, `python -m pytest -q`,
an Edit of `tests/test_api.py`, and a `curl` download. Under `examples/halflife.yaml` the
guard checks the last three and would refuse the Edit (rule `tests-frozen`) and the `curl`
(rule `offline`).

`/workspace/project` is a placeholder project directory; the replay needs no files there,
because these decisions depend only on paths and commands.
